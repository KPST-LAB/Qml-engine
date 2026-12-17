// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_decide.cu — RIG decision selection on the qml kernels (qml_decide.h).
// The forward pass is the one checked against transformers (853 / 854 same answer, bit-identical
// repeats and batches): Qwen3.5 text model, 24 gated delta net + 8 full attention layers, last-token option logits.

#include "qml/qml_platform.h"
#include "rig/qml_decide.h"
#include "attention/qml_attention.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "common/qml_common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace
{
constexpr int H = 2560, I = 9216, HQ = 16, HKV = 4, DA = 256, NROT = 64, HK = 16, HV = 32, SD = 128, CH = 8192, KC = 4;
constexpr int NQKV = HQ * 2 * DA + 2 * HKV * DA;     // 10240
constexpr int NLIN = CH + HV * SD + 2 * HV;          // 12352
constexpr float EPS = 1e-6f, BASE = 1e7f;

//------------------------------------------------------------
//Func : embed_k
//  in: ids; emb — bf16 [vocab][H]; x (out) — fp32 [n][H]; n
// out: none
//------------------------------------------------------------
__global__ void embed_k(const int * ids, const __nv_bfloat16 * emb, float * x, int n)
{
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < H; j += blockDim.x)
        x[QML_CAST(size_t, t) * H + j] = __bfloat162float(emb[QML_CAST(size_t, ids[t]) * H + j]);
}

//------------------------------------------------------------
//Func : rms_bf16_k
//one block per row: bf16(x * rsqrt(mean(x^2) + eps) * w), w with the +1 already in
//  in: x; w; out; d
// out: none
//------------------------------------------------------------
__global__ void rms_bf16_k(const float * x, const float * w, __nv_bfloat16 * out, int d)
{
    __shared__ float part[8];
    const float * r = x + QML_CAST(size_t, blockIdx.x) * d;
    float s = 0.f;
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        s += r[j] * r[j];
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0)
        part[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc = rsqrtf(tot / d + EPS);
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        out[QML_CAST(size_t, blockIdx.x) * d + j] = __float2bfloat16_rn(r[j] * sc * w[j]);
}

//------------------------------------------------------------
//Func : add_k
//  in: x (in/out); y; n — elements
// out: none
//------------------------------------------------------------
__global__ void add_k(float * x, const float * y, size_t n)
{
    const size_t i = QML_CAST(size_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] += y[i];
}

//------------------------------------------------------------
//Func : swiglu_k
//  in: gu — fp32 [n][2 I] (gate | up); out — bf16 [n][I]; n
// out: none
//------------------------------------------------------------
__global__ void swiglu_k(const float * gu, __nv_bfloat16 * out, size_t n)
{
    const size_t i = QML_CAST(size_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * I)
        return;
    const size_t t = i / I, j = i % I;
    const float g = gu[t * 2 * I + j], u = gu[t * 2 * I + I + j];
    out[i] = __float2bfloat16_rn(g / (1.f + expf(-g)) * u);
}

//------------------------------------------------------------
//Func : gb_k
//decay and write strength of the gated delta net: g = A softplus(a + dt_bias), beta = sigmoid(b)
//  in: lin — fp32 [n][NLIN]; A, dtb; g, beta (out) — [n][HV]; n
// out: none
//------------------------------------------------------------
__global__ void gb_k(const float * lin, const float * A, const float * dtb, float * g, float * beta, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * HV)
        return;
    const int t = i / HV, h = i % HV;
    const float b = lin[QML_CAST(size_t, t) * NLIN + CH + HV * SD + h], a = lin[QML_CAST(size_t, t) * NLIN + CH + HV * SD + HV + h] + dtb[h];
    const float sp = a > 20.f ? a : log1pf(expf(a));
    g[i] = A[h] * sp;
    beta[i] = 1.f / (1.f + expf(-b));
}

//------------------------------------------------------------
//Func : gnorm_k
//one warp per (token, value head): bf16(w * rmsnorm(o) * silu(z))
//  in: o — fp32 [n][HV][SD]; lin — z at column CH (token stride NLIN); w; out — bf16 [n][HV * SD]; n
// out: none
//------------------------------------------------------------
__global__ void gnorm_k(const float * o, const float * lin, const float * w, __nv_bfloat16 * out, int n)
{
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n * HV)
        return;
    const int t = row / HV, h = row % HV;
    const float * r = o + QML_CAST(size_t, row) * SD;
    float s = 0.f;
    for (int j = lane; j < SD; j += 32)
        s += r[j] * r[j];
    for (int k = 16; k > 0; k >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, k);
    const float sc = rsqrtf(s / SD + EPS);
    for (int j = lane; j < SD; j += 32)
    {
        const float z = lin[QML_CAST(size_t, t) * NLIN + CH + h * SD + j];
        const float nv = __bfloat162float(__float2bfloat16_rn(r[j] * sc)) * w[j];
        out[QML_CAST(size_t, t) * HV * SD + h * SD + j] = __float2bfloat16_rn(nv * (z / (1.f + expf(-z))));
    }
}

//------------------------------------------------------------
//Func : gate_k
//  in: proj — fp32 [n][NQKV] (head h: query D, gate D); go — f16 [n][HQ][DA]; n
// out: none
//------------------------------------------------------------
__global__ void gate_k(const float * proj, __half * go, int n)
{
    const size_t i = QML_CAST(size_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= QML_CAST(size_t, n) * HQ * DA)
        return;
    const size_t t = i / (HQ * DA), h = (i / DA) % HQ, d = i % DA;
    go[i] = __float2half_rn(proj[t * NQKV + h * 2 * DA + DA + d]);
}

//------------------------------------------------------------
//Func : head_k
//the last token: final norm (rounded to bf16 as the model's hidden is), logits of the label ids against the tied
//embedding rows, fp32
//  in: x — fp32 residual row; w — final norm (+1); emb; labels[11]; out (out) — 11 logits
// out: none
//------------------------------------------------------------
__global__ void head_k(const float * x, const float * w, const __nv_bfloat16 * emb, const int * labels, float * out)
{
    __shared__ float hb[H];
    __shared__ float part[8];
    float s = 0.f;
    for (int j = threadIdx.x; j < H; j += blockDim.x)
        s += x[j] * x[j];
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0)
        part[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc = rsqrtf(tot / H + EPS);
    for (int j = threadIdx.x; j < H; j += blockDim.x)
        hb[j] = __bfloat162float(__float2bfloat16_rn(x[j] * sc * w[j]));
    __syncthreads();
    const int wi = threadIdx.x / 32, lane = threadIdx.x & 31;
    for (int l = wi; l < 11; l += blockDim.x / 32)
    {
        float d = 0.f;
        for (int j = lane; j < H; j += 32)
            d += hb[j] * __bfloat162float(emb[QML_CAST(size_t, labels[l]) * H + j]);
        for (int o = 16; o > 0; o >>= 1)
            d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0)
            out[l] = d;
    }
}



const char * const k_system = "You are a decision engine. You read a record and answer one question about it by choosing exactly one option. Reply with a single letter.";
const char * const k_instr = "Which of these stored conversation turns contains the answer to the question in the record? "
                             "Choose none if no turn contains the answer.";
constexpr int k_text_chars = 1500;     // characters of a candidate in the prompt
constexpr float k_temp = 0.75f;        // option temperature (the model's serve_config)

//------------------------------------------------------------
//Func : cut_chars
//  in: s — UTF-8 text; n — characters
// out: the first n characters (whole code points), newlines as spaces
//------------------------------------------------------------
std::string cut_chars(const char * s, int n)
{
    std::string o;
    int c = 0;
    for (const char * p = s; *p && c < n; c++)
    {
        int len = 1;
        const unsigned char b = QML_CAST(unsigned char, *p);
        if (b >= 0xF0)
            len = 4;
        else if (b >= 0xE0)
            len = 3;
        else if (b >= 0xC0)
            len = 2;
        for (int i = 0; i < len && p[i]; i++)
            o += p[i] == '\n' ? ' ' : p[i];
        p += len;
        if (QML_CAST(size_t, p - s) > strlen(s))
            break;
    }
    return o;
}
}   // namespace

//------------------------------------------------------------
//Type : qml_decide — weights on the GPU, buffers for max_tokens, GEMM plans, tokenizer
//------------------------------------------------------------
struct qml_decide
{
    std::mutex mu;                     // qml_decide_pick: one pick at a time (one stream, one set of buffers)
    char * w = nullptr;
    std::map<std::string, size_t> off;
    std::string types;
    qml_tokenizer_t * tok = nullptr;
    int labels[11] = {};
    uint32_t T = 0;
    float *x = nullptr, *proj = nullptr, *o2 = nullptr, *convo = nullptr, *qn = nullptr, *kn = nullptr, *gg = nullptr, *bb = nullptr, *gdo = nullptr,
          *sz = nullptr, *so = nullptr, *csz = nullptr, *cso = nullptr, *logits = nullptr;
    __nv_bfloat16 *hb = nullptr, *att = nullptr;
    __half *qo = nullptr, *go = nullptr;
    int * ids = nullptr;
    int * dlab = nullptr;
    void *pool = nullptr, *gws = nullptr, *aws = nullptr;
    size_t span = 0, bpt = 0, gwsb = 0, awsb = 0;
    qml_tensor_gemm_plan_t *p_qkv = nullptr, *p_o = nullptr, *p_in = nullptr, *p_gu = nullptr, *p_down = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    void * W(const std::string & n) const
    {
        auto it = off.find(n);
        return it == off.end() ? nullptr : w + it->second;
    }
};

namespace
{
//------------------------------------------------------------
//Func : tok_append
//  in: d; text; source; ids (in/out)
// out: QML_OK or an error
//------------------------------------------------------------
qml_status_t tok_append(const qml_decide * d, const std::string & text, qml_tok_source_t source, std::vector<int32_t> & ids)
{
    std::vector<int32_t> buf(text.size() + 16);
    int32_t c = qml_tokenize(d->tok, text.data(), text.size(), source, 0, buf.data(), QML_CAST(int32_t, buf.size()));
    if (c < 0)
        return QML_CAST(qml_status_t, c);
    if (QML_CAST(size_t, c) > buf.size())
    {
        buf.resize(QML_CAST(size_t, c));
        c = qml_tokenize(d->tok, text.data(), text.size(), source, 0, buf.data(), QML_CAST(int32_t, buf.size()));
    }
    ids.insert(ids.end(), buf.begin(), buf.begin() + c);
    return QML_OK;
}

//------------------------------------------------------------
//Func : build_ids
//the decision prompt: fixed parts as engine text, question and turns as retrieval text; each untrusted piece carries
//the space before it and the newline after it, so a whole-string tokenization groups them the same way (a turn that
//ends with a space gives " \n" as one token)
//  in: d; question; texts, n; ids (out)
// out: QML_OK or an error
//------------------------------------------------------------
qml_status_t build_ids(const qml_decide * d, const char * question, const char * const * texts, uint32_t n, std::vector<int32_t> & ids)
{
    static const char L[] = "ABCDEFGHIJK";
    ids.clear();
    std::string fixed = std::string("<|im_start|>system\n") + k_system + "<|im_end|>\n<|im_start|>user\nrecord: question:";
    qml_status_t r = tok_append(d, fixed, QML_SRC_ENGINE, ids);
    if (r == QML_OK)
        r = tok_append(d, " " + cut_chars(question, 4000) + "\n", QML_SRC_RETRIEVAL, ids);
    if (r == QML_OK)
        r = tok_append(d, std::string("question: ") + k_instr + "\noptions:\n", QML_SRC_ENGINE, ids);
    for (uint32_t i = 0; i < n && r == QML_OK; i++)
    {
        char h[32];
        snprintf(h, sizeof h, "%c) turn %u:", L[i], i + 1);
        r = tok_append(d, h, QML_SRC_ENGINE, ids);
        if (r == QML_OK)
            r = tok_append(d, " " + cut_chars(texts[i], k_text_chars) + "\n", QML_SRC_RETRIEVAL, ids);
    }
    if (r == QML_OK)
    {
        char h[96];
        snprintf(h, sizeof h, "%c) none: none of the turns above contains the answer", L[n]);
        r = tok_append(d, std::string(h) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:", QML_SRC_ENGINE, ids);
    }
    return r;
}
}   // namespace

//------------------------------------------------------------
//Func : qml_decide_open
//  in: dir; max_tokens; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_decide_open(const char * dir, uint32_t max_tokens, qml_decide_t ** out)
{
    if (!dir || !out || max_tokens == 0)
        return QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG);
    *out = nullptr;
    const std::string D = dir;
    qml_decide * d = new qml_decide;
    auto fail = [&](int code, const char * what) {
        qml_decide_close(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, code), "decision model %s: %s", dir, what);
    };
    std::ifstream ix(D + "/index.txt");
    if (!ix)
        return fail(QML_E_NOT_FOUND, "index.txt missing");
    std::string line;
    while (std::getline(ix, line))
    {
        std::istringstream ss(line);
        std::string name;
        ss >> name;
        if (name == "layer_types")
        {
            std::string t;
            while (ss >> t)
                d->types += t;
            continue;
        }
        size_t o;
        ss >> o;
        d->off[name] = o;
    }
    std::ifstream wf(D + "/weights.bin", std::ios::binary | std::ios::ate);
    if (!wf || d->types.size() != 32)
        return fail(QML_E_FORMAT, "weights.bin missing or not a 32-layer Qwen3.5 text model");
    const size_t wbytes = QML_CAST(size_t, wf.tellg());
    wf.seekg(0);
    if (cudaMalloc(&d->w, wbytes) != cudaSuccess)
        return fail(QML_E_NO_MEMORY, "GPU memory for the weights");
    {
        std::vector<char> chunk(64u << 20);
        size_t done = 0;
        while (done < wbytes)
        {
            const size_t n = std::min(chunk.size(), wbytes - done);
            wf.read(chunk.data(), QML_CAST(std::streamsize, n));
            cudaMemcpy(d->w + done, chunk.data(), n, cudaMemcpyHostToDevice);
            done += n;
        }
    }
    if (qml_tokenizer_open_file((D + "/tokenizer.qmlt").c_str(), &d->tok) != QML_OK)
        return fail(QML_E_FORMAT, "tokenizer.qmlt");
    // option labels: the token of " X" after "Answer:"
    {
        std::vector<int32_t> base, full;
        if (tok_append(d, "Answer:", QML_SRC_ENGINE, base) != QML_OK)
            return fail(QML_E_FORMAT, "tokenizer");
        for (int i = 0; i < 11; i++)
        {
            full.clear();
            std::string s = std::string("Answer: ") + QML_CAST(char, 'A' + i);
            tok_append(d, s, QML_SRC_ENGINE, full);
            if (full.size() != base.size() + 1)
                return fail(QML_E_FORMAT, "option label is not one token");
            d->labels[i] = full.back();
        }
    }
    d->T = max_tokens;
    const size_t T = max_tokens;
    d->bpt = 2 * HKV * DA * 2;
    d->span = d->bpt * T;
    d->gwsb = qml_tensor_gdn_ws_bytes(HV, 32);
    d->awsb = 64u << 20;
    bool ok = cudaMalloc(&d->x, T * H * 4) == cudaSuccess && cudaMalloc(&d->proj, T * 2 * I * 4) == cudaSuccess &&
              cudaMalloc(&d->o2, T * H * 4) == cudaSuccess && cudaMalloc(&d->convo, T * CH * 4) == cudaSuccess &&
              cudaMalloc(&d->qn, T * HK * SD * 4) == cudaSuccess && cudaMalloc(&d->kn, T * HK * SD * 4) == cudaSuccess &&
              cudaMalloc(&d->gg, T * HV * 4) == cudaSuccess && cudaMalloc(&d->bb, T * HV * 4) == cudaSuccess &&
              cudaMalloc(&d->gdo, T * HV * SD * 4) == cudaSuccess && cudaMalloc(&d->sz, QML_CAST(size_t, HV) * SD * SD * 4) == cudaSuccess &&
              cudaMalloc(&d->so, QML_CAST(size_t, HV) * SD * SD * 4) == cudaSuccess && cudaMalloc(&d->csz, QML_CAST(size_t, CH) * (KC - 1) * 4) == cudaSuccess &&
              cudaMalloc(&d->cso, QML_CAST(size_t, CH) * (KC - 1) * 4) == cudaSuccess && cudaMalloc(&d->logits, 11 * 4) == cudaSuccess &&
              cudaMalloc(&d->hb, T * I * 2) == cudaSuccess && cudaMalloc(&d->att, T * HQ * DA * 2) == cudaSuccess &&
              cudaMalloc(&d->qo, T * HQ * DA * 2) == cudaSuccess && cudaMalloc(&d->go, T * HQ * DA * 2) == cudaSuccess &&
              cudaMalloc(&d->ids, T * 4) == cudaSuccess && cudaMalloc(&d->dlab, 11 * 4) == cudaSuccess &&
              cudaMalloc(&d->pool, d->span) == cudaSuccess && cudaMalloc(&d->gws, d->gwsb) == cudaSuccess &&
              cudaMalloc(&d->aws, d->awsb) == cudaSuccess && cudaStreamCreateWithFlags(&d->st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&d->e0) == cudaSuccess && cudaEventCreate(&d->e1) == cudaSuccess;
    if (!ok)
        return fail(QML_E_NO_MEMORY, "GPU memory for the buffers");
    cudaMemset(d->sz, 0, QML_CAST(size_t, HV) * SD * SD * 4);
    cudaMemset(d->csz, 0, QML_CAST(size_t, CH) * (KC - 1) * 4);
    cudaMemcpy(d->dlab, d->labels, 44, cudaMemcpyHostToDevice);
    if (qml_tensor_gemm_plan_create(NQKV, H, max_tokens, 0, &d->p_qkv) != QML_TENSOR_OK || qml_tensor_gemm_plan_create(H, HQ * DA, max_tokens, 0, &d->p_o) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create(NLIN, H, max_tokens, 0, &d->p_in) != QML_TENSOR_OK || qml_tensor_gemm_plan_create(2 * I, H, max_tokens, 0, &d->p_gu) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create(H, I, max_tokens, 0, &d->p_down) != QML_TENSOR_OK)
        return fail(QML_E_UNSUPPORTED, "GEMM plans");
    for (int l = 0; l < 32; l++)
        if (!d->W(std::to_string(l) + ".wgu"))
            return fail(QML_E_FORMAT, "tensor missing");
    cudaDeviceSynchronize();
    *out = d;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_decide_tokens
//  in: d; question; texts, n; out (out), max_out
// out: count or a negative status
//------------------------------------------------------------
int32_t qml_decide_tokens(qml_decide_t * d, const char * question, const char * const * texts, uint32_t n, int32_t * out, int32_t max_out)
{
    if (!d || !question || !texts || n == 0 || n > 10)
        return QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG);
    std::vector<int32_t> ids;
    const qml_status_t r = build_ids(d, question, texts, n, ids);
    if (r != QML_OK)
        return r;
    for (int32_t i = 0; i < QML_CAST(int32_t, ids.size()) && i < max_out; i++)
        out[i] = ids[QML_CAST(size_t, i)];
    return QML_CAST(int32_t, ids.size());
}

//------------------------------------------------------------
//Func : qml_decide_pick
//  in: d; question; texts, n; probs, choice, ms (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_decide_pick(qml_decide_t * d, const char * question, const char * const * texts, uint32_t n, float * probs, int * choice,
                             float * ms)
{
    if (!d || !question || !texts || n == 0 || n > 10 || !probs || !choice)
        return QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG);
    std::lock_guard<std::mutex> lk(d->mu);
    std::vector<int32_t> ids;
    qml_status_t r = build_ids(d, question, texts, n, ids);
    if (r != QML_OK)
        return r;
    if (ids.size() > d->T)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_TOO_LARGE), "decision prompt %zu tokens > %u", ids.size(), d->T);
    const int nt = QML_CAST(int, ids.size());
    cudaStream_t st = d->st;
    cudaMemcpyAsync(d->ids, ids.data(), QML_CAST(size_t, nt) * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(d->e0, st);
    embed_k<<<QML_CAST(unsigned, nt), 256, 0, st>>>(d->ids, QML_PTR_CAST(const __nv_bfloat16 *, d->W("embed")), d->x, nt);
    const qml_tensor_seq_pos_t sp{0, QML_CAST(uint32_t, nt), 0, 0};
    const qml_tensor_seq_t s0{0, QML_CAST(uint32_t, nt), 0};
    bool ok = true;
    for (int l = 0; l < 32 && ok; l++)
    {
        const std::string L = std::to_string(l) + ".";
        rms_bf16_k<<<QML_CAST(unsigned, nt), 256, 0, st>>>(d->x, QML_PTR_CAST(const float *, d->W(L + "ln1")), d->hb, H);
        if (d->types[QML_CAST(size_t, l)] == 'F')
        {
            ok = ok && qml_tensor_gemm_run(d->p_qkv, d->hb, H, d->W(L + "wqkv"), d->proj, NQKV, QML_CAST(uint32_t, nt), st) == QML_TENSOR_OK;
            qml_tensor_qkv_t q{};
            q.HQ = HQ; q.HKV = HKV; q.D = DA; q.n_rot = NROT; q.q_gate = 1; q.n_all = QML_CAST(uint32_t, nt); q.n_slots = 1;
            q.eps = EPS; q.rope_base = BASE; q.rope_freq_scale = 1.0f; q.attn_scale = 1.0f;
            q.q = d->proj; q.q_ts = NQKV; q.k = d->proj + HQ * 2 * DA; q.k_ts = NQKV; q.v = d->proj + HQ * 2 * DA + HKV * DA; q.v_ts = NQKV;
            q.q_norm = QML_PTR_CAST(const float *, d->W(L + "q_norm")); q.k_norm = QML_PTR_CAST(const float *, d->W(L + "k_norm")); q.q_out = d->qo;
            q.pool = d->pool; q.pool_bytes = d->span; q.span = d->span; q.bpt = d->bpt; q.k_off = 0; q.v_off = HKV * DA * 2;
            ok = ok && qml_tensor_qkv_post(&q, &sp, 1, st) == QML_TENSOR_OK;
            gate_k<<<QML_CAST(unsigned, (QML_CAST(size_t, nt) * HQ * DA + 255) / 256), 256, 0, st>>>(d->proj, d->go, nt);
            qml_attention_t a{};
            a.HQ = HQ; a.HKV = HKV; a.D = DA; a.n_all = QML_CAST(uint32_t, nt); a.n_slots = 1; a.scale = 1.0f / 16.0f; a.q = d->qo; a.gate = d->go;
            a.pool = d->pool; a.pool_bytes = d->span; a.span = d->span; a.bpt = d->bpt; a.k_off = 0; a.v_off = HKV * DA * 2; a.out = d->att;
            ok = ok && qml_attention_run(&a, &sp, 1, d->aws, d->awsb, st) == QML_TENSOR_OK;
            ok = ok && qml_tensor_gemm_run(d->p_o, d->att, HQ * DA, d->W(L + "wo"), d->o2, H, QML_CAST(uint32_t, nt), st) == QML_TENSOR_OK;
        }
        else
        {
            ok = ok && qml_tensor_gemm_run(d->p_in, d->hb, H, d->W(L + "win"), d->proj, NLIN, QML_CAST(uint32_t, nt), st) == QML_TENSOR_OK;
            qml_tensor_conv_t cv{CH, KC, 1, QML_CAST(uint32_t, nt), 1, d->proj, NLIN, QML_PTR_CAST(const float *, d->W(L + "conv")), d->csz, d->cso, d->convo, CH, nullptr, 0};
            ok = ok && qml_tensor_conv(&cv, &s0, 1, st) == QML_TENSOR_OK;
            ok = ok && qml_tensor_l2norm(d->convo, CH, QML_CAST(uint32_t, nt), HK, SD, 1e-6f, d->qn, st) == QML_TENSOR_OK;
            ok = ok && qml_tensor_l2norm(d->convo + HK * SD, CH, QML_CAST(uint32_t, nt), HK, SD, 1e-6f, d->kn, st) == QML_TENSOR_OK;
            gb_k<<<QML_CAST(unsigned, (nt * HV + 255) / 256), 256, 0, st>>>(d->proj, QML_PTR_CAST(const float *, d->W(L + "A")), QML_PTR_CAST(const float *, d->W(L + "dt_bias")), d->gg, d->bb, nt);
            qml_tensor_gdn_t g{};
            g.Hk = HK; g.Hv = HV; g.Sk = g.Sv = SD; g.head_map = 1; g.n_slots = 1; g.n_all = QML_CAST(uint32_t, nt);
            g.q = d->qn; g.q_ts = HK * SD; g.k = d->kn; g.k_ts = HK * SD; g.v = d->convo + 2 * HK * SD; g.v_ts = CH;
            g.g = d->gg; g.beta = d->bb; g.state_in = d->sz; g.state_out = d->so; g.out = d->gdo;
            ok = ok && qml_tensor_gdn_aligned(&g, &sp, 1, d->gws, d->gwsb, st) == QML_TENSOR_OK;
            gnorm_k<<<QML_CAST(unsigned, (nt * HV + 7) / 8), 256, 0, st>>>(d->gdo, d->proj, QML_PTR_CAST(const float *, d->W(L + "gnorm")), d->hb, nt);
            ok = ok && qml_tensor_gemm_run(d->p_o, d->hb, HV * SD, d->W(L + "wout"), d->o2, H, QML_CAST(uint32_t, nt), st) == QML_TENSOR_OK;
        }
        add_k<<<QML_CAST(unsigned, (QML_CAST(size_t, nt) * H + 255) / 256), 256, 0, st>>>(d->x, d->o2, QML_CAST(size_t, nt) * H);
        rms_bf16_k<<<QML_CAST(unsigned, nt), 256, 0, st>>>(d->x, QML_PTR_CAST(const float *, d->W(L + "ln2")), d->hb, H);
        ok = ok && qml_tensor_gemm_run(d->p_gu, d->hb, H, d->W(L + "wgu"), d->proj, 2 * I, QML_CAST(uint32_t, nt), st) == QML_TENSOR_OK;
        swiglu_k<<<QML_CAST(unsigned, (QML_CAST(size_t, nt) * I + 255) / 256), 256, 0, st>>>(d->proj, d->hb, QML_CAST(size_t, nt));
        ok = ok && qml_tensor_gemm_run(d->p_down, d->hb, I, d->W(L + "wdown"), d->o2, H, QML_CAST(uint32_t, nt), st) == QML_TENSOR_OK;
        add_k<<<QML_CAST(unsigned, (QML_CAST(size_t, nt) * H + 255) / 256), 256, 0, st>>>(d->x, d->o2, QML_CAST(size_t, nt) * H);
    }
    head_k<<<1, 256, 0, st>>>(d->x + QML_CAST(size_t, nt - 1) * H, QML_PTR_CAST(const float *, d->W("final_norm")), QML_PTR_CAST(const __nv_bfloat16 *, d->W("embed")), d->dlab,
                              d->logits);
    cudaEventRecord(d->e1, st);
    float lg[11];
    cudaMemcpyAsync(lg, d->logits, 44, cudaMemcpyDeviceToHost, st);
    if (!ok || cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_GENERIC), "decision model forward failed");
    if (ms)
        cudaEventElapsedTime(ms, d->e0, d->e1);
    // probabilities over the n turns and none (none is option n)
    float mx = -INFINITY;
    for (uint32_t i = 0; i <= n; i++)
        mx = fmaxf(mx, lg[i] / k_temp);
    float s = 0.f;
    for (uint32_t i = 0; i <= n; i++)
        s += probs[i] = expf(lg[i] / k_temp - mx);
    int best = 0;
    for (uint32_t i = 0; i <= n; i++)
    {
        probs[i] /= s;
        if (probs[i] > probs[best])
            best = QML_CAST(int, i);
    }
    *choice = best;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_decide_close
//  in: d
// out: none
//------------------------------------------------------------
void qml_decide_close(qml_decide_t * d)
{
    if (!d)
        return;
    for (void * p : {QML_PTR_CAST(void *, d->w), QML_PTR_CAST(void *, d->x), QML_PTR_CAST(void *, d->proj), QML_PTR_CAST(void *, d->o2), QML_PTR_CAST(void *, d->convo), QML_PTR_CAST(void *, d->qn), QML_PTR_CAST(void *, d->kn), QML_PTR_CAST(void *, d->gg),
                     QML_PTR_CAST(void *, d->bb), QML_PTR_CAST(void *, d->gdo), QML_PTR_CAST(void *, d->sz), QML_PTR_CAST(void *, d->so), QML_PTR_CAST(void *, d->csz), QML_PTR_CAST(void *, d->cso), QML_PTR_CAST(void *, d->logits),
                     QML_PTR_CAST(void *, d->hb), QML_PTR_CAST(void *, d->att), QML_PTR_CAST(void *, d->qo), QML_PTR_CAST(void *, d->go), QML_PTR_CAST(void *, d->ids), QML_PTR_CAST(void *, d->dlab), d->pool, d->gws, d->aws})
        if (p)
            cudaFree(p);
    for (qml_tensor_gemm_plan_t * p : {d->p_qkv, d->p_o, d->p_in, d->p_gu, d->p_down})
        qml_tensor_gemm_plan_destroy(p);
    if (d->tok)
        qml_tokenizer_destroy(d->tok);
    if (d->st)
        cudaStreamDestroy(d->st);
    if (d->e0)
        cudaEventDestroy(d->e0);
    if (d->e1)
        cudaEventDestroy(d->e1);
    delete d;
}
