// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/exec/qml_exec.cpp — forward passes of decoder-only transformers on the runner (runner) over the
// span-layout KV pool.
//
// The executor opens a model on the runner (runner_open): the weights in one device arena with a handle per model tensor,
// the layers by role as the model spec (src/model/spec) and dec_kind_why take them; a model the runner does not take is
// refused (QML_ERR_UNSUPPORTED, with the reason). A pass is a decode step (every sequence one token with its logits) or a
// prefill pass of any length; sequences continue their slot's recurrent states and sliding-window ring only where their
// last pass left them (same owner, same position).
//
// Recurrent layers (Qwen3.5 / Qwen3-Next gated delta net): no KV rows; each slot keeps a conv state ((d_conv - 1) x
// channels) and a delta-net state (d_state^2 x value heads) per layer in an executor buffer (runner_rs).
//
// Span addressing: token t of slot s, layer l starts at
//   base + s * span + t * token_stride + k_offset(l)   (V: v_offset(l))
// (identity blocks of 256 rows when the pool's layout allows them: dec_model_fill).

#include "engine/exec/qml_exec.h"
#include "model/yarn/qml_rope_yarn.h"
#include "tensor/qml_gpu.h"
#include "device/qml_device.h"
#include "common/qml_env.h"
#include "model/qml_model_load.h"
#include "model/qml_model_spec.h"
#include "model/gguf/qml_gguf_model.h"
#include "model/common/qml_ffn_act.h"
#include "common/qml_common.h"
#include "runner/qml_runner.h"
#include "attention/qml_attention.h"
#include "tensor/qml_tensor.h"
#include "engine/deepseek41/qml_deepseek41.h"
#include "engine/dflash2/qml_dflash2.h"
#include "model/hf/qml_st_model.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <climits>
#include <string>
#include <thread>
#include <vector>

namespace
{
const uint32_t k_kv_pad = 256;          // attended length multiple (llama.cpp n_pad)
const int      k_rope_neox = 2;         // RoPE modes as the model hyper-parameters give them (GGUF / llama.cpp numbers)
const int      k_rope_imrope = 40;      // interleaved M-RoPE (Qwen3.5, Qwen3-VL)
const int      k_rope_mrope = 8;        // M-RoPE in sections (Qwen2-VL, Qwen2.5-VL)

//------------------------------------------------------------
//Type : layer_t — kind and geometry of one layer, and its state buffers
//------------------------------------------------------------
struct layer_t
{
    bool          swa = false;                     // sliding-window layer
    bool          writes_kv = true;                // a layer past n_layer_kv_from_start writes no KV (Gemma 4 shared KV)
    // attention geometry of the layer (shape_layer, shape_g4): head width, KV heads, rotated dims, frequency factors
    uint32_t      D = 0, HKV = 0;
    int           n_rot = 0;
    const float * freqs = nullptr;                 // device address of the frequency factors, or NULL
    // sliding-window layers with a ring: K and V of the last R rows per slot in x->runner_ring, one entry of runner_ring_nb bytes
    uint8_t *     runner_ring[2] = {};
    uint64_t      runner_ring_nb = 0;
    uint64_t      ring_stride = 0, ring_span = 0;  // its ring's entry pitch and slot pitch (--gpus: the pool of its GPU)
    uint32_t      kv_src = 0;                      // the layer whose KV this one reads (itself, or an earlier one)
    bool          rec = false;                     // recurrent layer (gated delta net)
    uint32_t      kvl = 0;                         // KV layer index (attention layers)
    uint8_t *     runner_rs[2] = {};               // conv and delta-net states in x->runner_rs, one row of runner_rs_nb bytes per slot
    uint64_t      runner_rs_nb[2] = {};
    bool          rs_f32 = false;                  // the delta-net state in fp32 on the device too (Mistral 5's gated delta product)
};

// what an architecture takes from the common blocks comes from its model spec (model/qml_model_spec.h,
// src/model/spec): layer function, activations, flags
using arch_spec_t = qml_spec_exec_t;

//------------------------------------------------------------
//Type : rope_t — RoPE arguments of one layer
//------------------------------------------------------------
struct rope_t
{
    float base, scale, ext_factor, attn_factor;
    int   n_ctx_orig;
};

//------------------------------------------------------------
//Func : rope_of
//RoPE arguments of a layer as llama.cpp get_rope_freq_base / _scale and the YaRN
//context parameters give them: sliding-window layers use their own base and scale
//  in: h — hyper-parameters
//  in: swa — sliding-window layer
// out: rope_t
//------------------------------------------------------------
rope_t rope_of(const qml_hparams_t & h, bool swa)
{
    rope_t r;
    r.base = swa && h.rope_freq_base_swa > 0.0f ? h.rope_freq_base_swa : h.rope_freq_base;
    r.scale = swa && h.rope_freq_scale_swa > 0.0f ? h.rope_freq_scale_swa : h.rope_freq_scale;
    if (h.rope_kind == QML_ROPE_NONE)
        r.scale = 0.0f;                                         // no rotation (Raon-1): every angle 0, the kernels' rotation is the identity
    r.ext_factor = h.yarn_ext_factor;
    r.attn_factor = h.yarn_attn_factor > 0.0f ? h.yarn_attn_factor : 1.0f;
    r.n_ctx_orig = QML_CAST(int, h.n_ctx_orig_yarn ? h.n_ctx_orig_yarn : h.n_ctx_train);
    const bool mrope = h.rope_sections[0] || h.rope_sections[1] || h.rope_sections[2] || h.rope_sections[3];
    if (QML_FLOAT_NOT_EQ(r.ext_factor, 0.0f) && h.yarn_exact && !mrope)
    {
        // YaRN with the correction range as computed: the per-dim mix is in the layer's frequency factors (yarn_freqs), so
        // ggml rotates without its own ramp (which rounds the range out to whole dims) and with the YaRN magnitude itself
        r.attn_factor *= 1.0f + 0.1f * logf(1.0f / r.scale);
        r.ext_factor = 0.0f;
    }
    return r;
}

//------------------------------------------------------------
//Type : load_ctx_t — destination resolver state of the M1 loader
//------------------------------------------------------------
struct load_ctx_t
{
    std::vector<void *> * dst;                  // per model tensor: its device address (host address: on_host)
    std::vector<char> *   on_host;              // per model tensor: 1 = in the host arena (qml_exec.harena); NULL: none
    int                   device;
    const std::vector<uint8_t> * tensor_dev;    // qml_serve --gpus: per model tensor its GPU; NULL: every tensor on device
};

//------------------------------------------------------------
//Func : load_dst
//M1 loader callback: device address of a tensor's weight
//  in: user — load_ctx_t
//  in: tensor_idx — index into the model's tensor table
//  in: out_device (out) — CUDA device of the destination (-1: host memory)
// out: destination address
//------------------------------------------------------------
void * load_dst(void * user, uint32_t tensor_idx, int * out_device)
{
    load_ctx_t * c = QML_PTR_CAST(load_ctx_t *, user);
    *out_device = c->on_host && (*c->on_host)[tensor_idx] ? -1 : c->tensor_dev ? QML_CAST(int, (*c->tensor_dev)[tensor_idx]) : c->device;
    return (*c->dst)[tensor_idx];
}

//------------------------------------------------------------
//Func : now_us
// out: monotonic microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

//------------------------------------------------------------
//Type : qml_exec — executor state
//------------------------------------------------------------
struct qml_exec
{
    const qml_model_base_t *   m = nullptr;
    // DeepSeek-V4.1 (qml_exec_create's expert_store): the model on its own executor (engine/deepseek41)
    // with its own weights, states and expert tiers; the pool only holds the engine's row bookkeeping. Per slot the
    // session whose history it holds and the history's length (-1: none). Its state block (window rings, compressed KV,
    // indexer keys, compressor partials, token history) goes to the session store where the slot stands, like a recurrent
    // model's states, and comes back with a restore
    bool                       ds41 = false;
    std::vector<uint64_t>      ds_owner;
    std::vector<int32_t>       ds_pos;
    qml_backend_t *            be = nullptr;
    qml_kv_pool_t *            pool = nullptr;
    bool                       pf_on = false;       // prefill passes on the runner (qml_runner_prefill)
    uint32_t *                 kv_blk = nullptr;    // identity blocks: device [n_slots][blk_per_slot]
                                                    // physical 256-row block of each slot's positions (stage 1: the slot's span)
    // sliding-window ring (hparams.swa_ring): ring_r entries per slot and layer, ring_row[slot][k] = the
    // KV row entry k holds (-1 empty)
    uint32_t                   ring_r = 0;
    std::vector<std::vector<int32_t>> ring_row;
    const arch_spec_t *        spec = nullptr;
    std::vector<layer_t>       L;
    std::vector<int32_t>       rs_pos;        // per slot: position the recurrent states (or the ring) stand at
    std::vector<uint64_t>      rs_owner;      // per slot: session whose states they are
    std::vector<double>        dft_row_us;            // with rs_rows: a check's time by its rows, us (0: not met; draft_keep)
    uint32_t                   dft_rest = 0, dft_rest_n = 0;   // checks left without the drafter, the length of the last such rest (draft_keep)
    double                     dft_gain = 1.1;        // tokens a time with the drafter against without it, a running mean
    bool                       dft_warm = false;      // the last pass was a check: this one's time counts (after a prompt the expert cache is another)
    uint32_t                   dft_checks = 0;        // checks since the last one without proposals (draft_keep)
    bool                       dft_probe = false;     // the next proposals are all sent
    double                     dft_draw_us = 0.0;     // the drafter's time for a check's proposals, us
    double                     dft_held[10][2] = {};  // per tenth of the drafter's share: proposals decided, those kept (fading counts)
    std::vector<std::vector<float>> dft_conf;         // per slot: the shares of the proposals sent
    uint32_t                   rs_rows = 0;           // --draft-model / --draft-lookup with recurrent states: rows of a sequence in a check (qml_runner_model_t.rs_rows)
    std::vector<uint32_t>      rs_back;               // with rs_rows, per slot: rows its states can go back (rs_rewind)
    std::vector<uint8_t>       rs_half;       // per slot: the part of the state pools its recurrent / n-gram states are in (pools of
                                              // 2 n_slots rows: MTP, step overlap; 3 n_slots: both; qml_runner_model_t.rs_half), or
                                              // empty: one row a slot
    uint32_t                   n_rec = 0;
    uint32_t                   n_rot = 0;
    bool                       mrope = false;
    int                        rope_mode = 0;
    uint32_t                   D = 0, HQ = 0, HKV = 0;
    uint32_t                   Dv = 0;        // V row width per head (deepseek2 MLA: 512 = latent)
    bool                       mla = false;   // deepseek2 MLA GGUF: V inside K (one K row per token, V = its latent part)
    float                      kq_scale = 0;  // attention scale
    uint64_t                   bpt = 0, span = 0;
    uint32_t                   max_tokens = 0;
    uint32_t                   n_slots = 0;
    qml_exec_stats_t           st {};         // cumulative forward phases
    cudaStream_t               sdpa_st = nullptr;  // the stream of qml_exec_shift_k's rotations
    qml_runner_t *             dec = nullptr;      // the runner
    bool                       batch_invariant = true;   // qml_exec_create's batch_invariant (the runner model's)
    uint32_t                   graph_cache = 0;          // qml_exec_create's graph_cache (the runner model's max_graphs)
    std::vector<int32_t>       ban_ids;                  // qml_exec_create's ban_ids (the runner model's, block_char_china)
    uint32_t                   weight_cache_mb = 0;      // qml_exec_create's weight_cache_mb (the runner model's)
    uint32_t                   kv_dtype = 0;             // qml_exec_create's kv_dtype (the runner model's)
    uint32_t                   mtp = 0;                  // MTP layers the decode step runs (qml_exec_create's mtp_tokens > 0 and the
                                                         //   model's mtp_layers; layers n_layer .. n_layer + mtp - 1 of x->L)
    bool                       dec_overlap = false;  // the runner queues the next decode step ahead: one more KV row backed
    void *                     warena = nullptr;   // the weights: one device arena, a handle per model tensor
    bool                       ple_host = false;   // qml_exec_create's ple_host (1 or 2)
    bool                       ple_file = false;   // qml_exec_create's ple_host 2: the tables stay in the model file's mapping
    bool                       expert_host = false;   // qml_exec_create's expert_host (a MoE model)
    bool                       expert_lend_pass = false;   // qml_exec_create's expert_host 2: the pass buffers in the cache's memory
    uint64_t                   expert_keep_bytes = 0;   // qml_exec_create's expert_keep_bytes
    uint32_t                   expert_cpu = 0;          // qml_exec_create's expert_cpu (with expert_host)
    uint32_t                   expert_peer = 0;         // qml_exec_create's expert_peer (with expert_host and n_gpus above 1)
    // --expert-host GPU / RAM tiers (expert_tiers: the experts do not fit in host memory): RAM slots of the host arena (0: none),
    // the pools' places in it and the bytes of one expert of each kind (gate, up, down; 0: none of the kind)
    uint32_t                   expert_ram_slots = 0;
    uint64_t                   xt_off[3] = {}, xt_nb2[3] = {};
    uint32_t                   expert_keep_rows = 0;    // qml_exec_create's expert_keep_rows
    uint64_t                   expert_lend_bytes = 0;   // qml_exec_create's expert_lend_bytes
    // qml_exec_create's expert_host 3 (--expert-host hybrid): the host memory budget (host_budget) the experts and the n-gram
    // tables are placed in; 0 = not hybrid
    uint64_t                   host_budget = 0;
    // --expert-host hybrid when the experts fit neither the host budget nor it and the GPU's free memory together: they stay in
    // the model file's mapping (no arena; their data are host addresses) and the device cache gets each one from the file as a
    // call needs it, through as many as the host budget holds in pinned memory (qml_runner_model_t.expert_file; 0: not used)
    uint32_t                   expert_file = 0;
    uint32_t                   n_ban_first = 0;         // qml_exec_create's n_ban_first
    uint32_t                   n_ban_simplified = 0;    // qml_exec_create's n_ban_simplified
    uint32_t                   n_ban_other = 0;         // qml_exec_create's n_ban_other (block_char_other: the last ids of ban_ids)
    void *                     harena = nullptr;   // ple_host: the n-gram tables (QML_ROLE_PLE_TABLE) in pinned host memory the
                                                   //   GPU reads (mapped; host_alloc), apart from warena
    uint64_t                   harena_bytes = 0;   // its size
    void *                     harena_dev = nullptr;   // its device address (the tensors' data)
    bool                       harena_mmap = false; // harena from mmap + cudaHostRegister (2 MB pages), not cudaHostAlloc
    std::vector<qml_runner_w_t> wh;                // per model tensor (data NULL: none)
    // --draft-model (qml_exec_set_draft): the DFlash-2 drafter, the prefill passes' layer inputs it reads ([dft_rows][n][E]),
    // proposals a step, per slot the position its context rows reach (-1: none) and their owner
    dflash2 *                  dft = nullptr;
    float *                    dft_tap = nullptr;
    uint32_t                   dft_rows = 0, dft_n = 0, dft_taps = 0;
    std::vector<int32_t>       dft_end;
    std::vector<uint64_t>      dft_owner;
    uint64_t                   dft_steps = 0, dft_proposed = 0, dft_accepted = 0;
    int64_t                    dft_us[4] = {};   // a step's pass, its ids, the context rows, the proposals (us)
    float *                    runner_yarn = nullptr; // YaRN frequency factors
    void *                     runner_ring = nullptr; // sliding-window ring of every ring layer and slot: ring_pool's slot 0
    qml_kv_pool_t *            ring_pool = nullptr;   // the ring's memory: a span-layout pool of ring_r entries a slot, an entry the
                                                      // K and V rows of every ring layer (ring_stride bytes); chunks are mapped as a
                                                      // slot's positions reach them (ring_back), so a short request holds few
    uint64_t                   ring_stride = 0;       // bytes between two entries of a slot (the row pitch of every ring layer)
    uint64_t                   ring_span = 0;         // bytes between two slots (ring_r x ring_stride)
    uint64_t                   ring_budget = 0;       // qml_exec_create's ring_bytes
    void *                     runner_rs = nullptr;   // recurrent states of every layer and slot
    std::vector<void *>        rs_gpu;                // --gpus: each recurrent layer's states on its own GPU instead
    void *                     mtp_tok = nullptr;     // --gpus with MTP: the token table's copy on the last GPU (runner_open)
    void *                     runner_kb = nullptr;   // k_b of an older deepseek2 GGUF (attn_kv_b split at load, split_kv_b)
    void *                     runner_ple = nullptr;  // per-layer embedding of kind QML_PLE_NGRAM: each such layer's multipliers, table
                                                      // sizes and first rows, id history and conv history of every slot (ple_alloc)
    std::vector<uint8_t *>     ple_hist_at, ple_conv_at;  // per such layer: its id history and conv history, state row 0
    uint64_t                   ple_h_nb = 0, ple_c_nb = 0;  // bytes of one state row of them (ple_io)
    bool                       ba_regrouped = false;  // Qwen3-Next: value heads grouped by key head (regroup_ba, head_map 1)
    // weights the runner reads in another type or joined (wconv_plan): their device copies, and per copy the model tensor (its
    // file bytes in the host arena), the kind and the second tensor of a join
    void *                     wconv_mem = nullptr;
    std::vector<void *>        wconv_gpu, ple_gpu;        // --gpus: per GPU its layers' converted copies, per n-gram layer its runner_ple part
    struct wconv_t
    {
        uint32_t i = 0, j = 0;                        // model tensor; join: the tensor whose rows follow
        int      kind = 0;                            // 1: block format -> bf16, 2: f16 / bf16 -> f32, 3: rows of i then rows of j, 4: rows packed,
                                                      // 5: Q8_0 -> QML_TENSOR_T_Q8_0R, 6: f16 / bf16 -> Q8_0
        void *   src = nullptr, * src2 = nullptr;     // their bytes in the host arena (device address of src for kinds 1 and 6)
    };
    std::vector<wconv_t>       wconv;
    // qml_serve --gpus (qml_exec_create's n_gpus above 1): the layers split over GPUs 0 .. n_gpus - 1, one runner a GPU. GPU g
    // runs layers [stage_first[g], stage_first[g + 1]) with its weights in its own arena (GPU 0: warena), its KV in the pool's
    // mirror on it and its ring entries in the ring pool's mirror on it; stages[0] is dec (the runner of GPU 0, which embeds
    // the tokens and whose expert cache lends), the last one gives the logits and the drawn tokens. With one GPU these stay
    // empty and nothing below reads them
    uint32_t                   n_gpus = 1;
    std::vector<uint32_t>      stage_first;           // [n_gpus + 1]: first layer of each GPU, then n_layer
    std::vector<uint8_t>       layer_dev;             // per layer (n_layer): its GPU
    std::vector<qml_runner_t *> stages;               // per GPU its runner (stages[0] = dec)
    std::vector<void *>        warenas;               // per GPU its weight arena (warenas[0] unused: warena)
    std::vector<uint32_t *>    kv_blks;               // per GPU its copy of the identity block table (kv_blks[0] unused: kv_blk)
    std::vector<cudaStream_t>  stage_st;              // per GPU the stream of qml_exec_shift_k's rotations (stage_st[0] unused: sdpa_st)
};

namespace
{
//------------------------------------------------------------
//Func : shape_layer
//a layer's kind and attention geometry, without its weights: recurrent, own KV, sliding window, span layer index, KV
//source, head width, KV heads, rotated dims (Gemma 4 sets its own afterwards)
//  in: x — executor (L sized); l — layer; kvl (in/out) — the next span layer index
// out: none
//------------------------------------------------------------
void shape_layer(qml_exec * x, uint32_t l, uint32_t & kvl)
{
    const qml_hparams_t & h = x->m->hparams;
    layer_t & y = x->L[l];
    y.rec = qml_hparams_layer_recurrent(&h, l) != 0;
    y.writes_kv = qml_hparams_layer_kv_src(&h, l) == l;
    y.swa = h.n_swa && h.swa_pattern && (l % h.swa_pattern) < h.swa_pattern - 1;
    // span layer index: with a sliding-window ring those layers have no span rows
    const bool in_span = !y.rec && !(h.swa_ring && y.swa);
    y.kvl = !in_span ? 0 : y.writes_kv ? kvl++ : x->L[qml_hparams_layer_kv_src(&h, l)].kvl;
    y.kv_src = qml_hparams_layer_kv_src(&h, l);
    y.D = x->D;
    y.HKV = x->HKV;
    y.n_rot = QML_CAST(int, x->n_rot);
}

//------------------------------------------------------------
//Func : shape_g4
//a Gemma 4 layer's geometry by its kind: head width, KV heads, rotated dims (after shape_layer)
//  in: x — executor; y (in/out) — the layer
// out: none
//------------------------------------------------------------
void shape_g4(const qml_exec * x, layer_t & y)
{
    const qml_hparams_t & h = x->m->hparams;
    y.D = y.swa ? h.head_dim_k_swa : h.head_dim_k;
    y.HKV = y.swa && h.n_head_kv_swa ? h.n_head_kv_swa : h.n_head_kv;
    y.n_rot = QML_CAST(int, y.swa ? (h.n_rot_swa ? h.n_rot_swa : y.D) : (h.n_rot ? h.n_rot : y.D));
}

//------------------------------------------------------------
//Func : meta_num
//  in: m — model; key — its native metadata key; def
// out: the key's number, or def
//------------------------------------------------------------
double meta_num(const qml_model_base_t * m, const char * key, double def)
{
    char sb[64];
    return m->ops->get_meta_str && m->ops->get_meta_str(QML_CONST_CAST(qml_model_base_t *, m), key, sb, sizeof sb) == QML_OK ? atof(sb) : def;
}

//------------------------------------------------------------
//Func : conv_size
//  in: h — hyper-parameters
// out: floats of one layer's conv state per slot ((d_conv - 1) x channels)
//------------------------------------------------------------
int64_t conv_size(const qml_hparams_t & h)
{
    return QML_CAST(int64_t, h.ssm_d_conv - 1) * (h.ssm_d_inner + 2 * h.ssm_n_group * h.ssm_d_state);
}

//------------------------------------------------------------
//Func : ssm_size
//  in: h — hyper-parameters
// out: floats of one layer's delta-net state per slot (d_state^2 x value heads)
//------------------------------------------------------------
int64_t ssm_size(const qml_hparams_t & h)
{
    return QML_CAST(int64_t, h.ssm_d_state) * h.ssm_d_state * h.ssm_dt_rank;
}

//------------------------------------------------------------
//Func : splitmix_of
//one SplitMix64 output
//  in: v
// out: the mixed value
//------------------------------------------------------------
uint64_t splitmix_of(uint64_t v)
{
    v += 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

//------------------------------------------------------------
//Func : prime_after
//the count-th prime after start (transformers qwen4_moe _find_nth_prime_after)
//  in: start, count
// out: the prime
//------------------------------------------------------------
int64_t prime_after(int64_t start, uint32_t count)
{
    auto is_prime = [](int64_t v) {
        if (v < 2)
            return false;
        if (v % 2 == 0)
            return v == 2;
        for (int64_t d = 3; d * d <= v; d += 2)
            if (v % d == 0)
                return false;
        return true;
    };
    int64_t p = start;
    for (uint32_t i = 0; i < count; i++)
    {
        p++;
        while (!is_prime(p))
            p++;
    }
    return p;
}

//------------------------------------------------------------
//Func : rs_bytes
//  in: y — recurrent layer; k — 0: conv state, 1: delta-net state
// out: bytes of one slot's row
//------------------------------------------------------------
uint64_t rs_bytes(const layer_t & y, int k)
{
    return k == 1 && !y.rs_f32 ? 2 * y.runner_rs_nb[k] : y.runner_rs_nb[k];   // the delta-net state: bf16 on the device, fp32 outside
}

// the thread that runs the passes (qml_exec_forward): io_wait
std::atomic<std::thread::id> k_pass_thread {};

//------------------------------------------------------------
//Func : io_stream
//the stream of the state copies (rs_io, ring_io): a stream of their own, waited for alone. The copies come from the pass
//thread and from others (the commit thread capturing a finished turn's states, a restore). The default stream and a
//device-wide wait may not be used while another thread captures a CUDA graph: the pass thread's capture of a decode step
//then failed ("operation failed due to a previous error during capture") and every request of that step ended with an
//error (Gemma 4 31B, tool chats of 10 users: 10 of 192 checks; the rule of qml_kv_pool's stream zs)
//  in: none
// out: the stream (made at the first call), NULL when it cannot be made (the copies then use the default stream)
//------------------------------------------------------------
cudaStream_t io_stream()
{
    static cudaStream_t s = [] {
        cudaStream_t t = nullptr;
        return cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking) == cudaSuccess ? t : QML_CAST(cudaStream_t, nullptr);
    }();
    return s;
}

//------------------------------------------------------------
//Func : io_wait
//before a state copy on the pass thread: the device's work so far (the copy must see the last pass's rows; that thread is
//not capturing then). Another thread does not wait: its slot has no pass running (the turn ended before its capture, a
//restore comes before the slot's first pass), and its wait would break a capture of the pass thread (io_stream)
//  in: none
// out: none
//------------------------------------------------------------
void io_wait()
{
    if (k_pass_thread.load(std::memory_order_relaxed) == std::this_thread::get_id() || !io_stream())
        cudaDeviceSynchronize();
}

//------------------------------------------------------------
//Func : io_copy
//  in: dst, src, n — bytes; kind — cudaMemcpyDeviceToHost / cudaMemcpyHostToDevice; src NULL = zero dst (device)
// out: none (done when it returns)
//------------------------------------------------------------
void io_copy(void * dst, const void * src, uint64_t n, cudaMemcpyKind kind)
{
    cudaStream_t s = io_stream();
    if (!s)
    {
        if (src)
            cudaMemcpy(dst, src, n, kind);
        else
            cudaMemset(dst, 0, n);
        return;
    }
    if (src)
        cudaMemcpyAsync(dst, src, n, kind, s);
    else
        cudaMemsetAsync(dst, 0, n, s);
    cudaStreamSynchronize(s);
}

//------------------------------------------------------------
//Func : ple_io
//one slot's row of every n-gram per-layer embedding layer's id history, then conv history, to or from host memory (after the
//device's work so far); the slot's row in the half its state is in (rs_half), as rs_io
//  in: x; slot; get (out) — host bytes to fill (ple_bytes of them), or NULL; set — host bytes to write
// out: none
//------------------------------------------------------------
void ple_io(const qml_exec * x, uint32_t slot, uint8_t * get, const uint8_t * set)
{
    const uint64_t row = slot + (x->rs_half.empty() ? 0u : x->rs_half[slot] * x->n_slots);
    io_wait();
    for (size_t p = 0; p < x->ple_hist_at.size(); p++)
    {
        uint8_t * h = x->ple_hist_at[p] + row * x->ple_h_nb, * c = x->ple_conv_at[p] + row * x->ple_c_nb;
        if (get)
        {
            io_copy(get, h, x->ple_h_nb, cudaMemcpyDeviceToHost);
            io_copy(get + x->ple_h_nb, c, x->ple_c_nb, cudaMemcpyDeviceToHost);
            get += x->ple_h_nb + x->ple_c_nb;
        }
        else
        {
            io_copy(h, set, x->ple_h_nb, cudaMemcpyHostToDevice);
            io_copy(c, set + x->ple_h_nb, x->ple_c_nb, cudaMemcpyHostToDevice);
            set += x->ple_h_nb + x->ple_c_nb;
        }
    }
}

//------------------------------------------------------------
//Func : rs_io
//one slot's row of a recurrent layer's state to or from host memory, or zeroed (after the device's work so far, which
//runs on the runner's stream)
//  in: x; y; k — 0: conv, 1: delta net; slot (its row in the half its state is in: rs_half); get (out) — host bytes to fill,
//      or NULL; set — host bytes to write, or NULL; neither: zero
// out: none
//------------------------------------------------------------
void rs_io(const qml_exec * x, const layer_t & y, int k, uint32_t slot, void * get, const void * set)
{
    const uint32_t row = slot + (x->rs_half.empty() ? 0u : x->rs_half[slot] * x->n_slots);
    const uint64_t n = y.runner_rs_nb[k], at = QML_CAST(uint64_t, row) * n;
    io_wait();
    if (k == 1 && !y.rs_f32 && (get || set))
    {
        // the delta-net state: bf16 values on the device, fp32 in the stored row (widened as they are; rounded to nearest even)
        if (get)
        {
            // the bf16 values copied into the second half of the row's fp32 place, then widened in place from the front (value i
            // is read before o[i] is written, and o[i] ends before value i + 1 starts: 4 i + 4 <= n + 2 (i + 1) for i < n / 2 - 1).
            // A separate buffer of n bytes per call (zeroed, new pages) and its copy took about 15 ms a new session's prefix
            // state on RTX 4090 Qwen3.5-35B-A3B
            uint8_t * g8 = QML_PTR_CAST(uint8_t *, get);
            io_copy(g8 + n, y.runner_rs[k] + at, n, cudaMemcpyDeviceToHost);   // (io_copy waits for its copy)
            uint32_t * o = QML_PTR_CAST(uint32_t *, get);
            const uint16_t * t = QML_PTR_CAST(const uint16_t *, g8 + n);
            for (size_t i = 0; i < n / 2; i++)
                o[i] = QML_CAST(uint32_t, t[i]) << 16;
            return;
        }
        std::vector<uint16_t> t(n / 2);
        {
            const uint32_t * v = QML_PTR_CAST(const uint32_t *, set);
            for (size_t i = 0; i < t.size(); i++)
            {
                const uint32_t u = v[i];
                t[i] = (u & 0x7fffffffu) > 0x7f800000u ? QML_CAST(uint16_t, (u >> 16) | 64u)
                                                        : QML_CAST(uint16_t, (u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            }
            io_copy(y.runner_rs[k] + at, t.data(), n, cudaMemcpyHostToDevice);
        }
        return;
    }
    if (get)
        io_copy(get, y.runner_rs[k] + at, n, cudaMemcpyDeviceToHost);
    else if (set)
        io_copy(y.runner_rs[k] + at, set, n, cudaMemcpyHostToDevice);
    else
        io_copy(y.runner_rs[k] + at, nullptr, n, cudaMemcpyHostToDevice);
}

//------------------------------------------------------------
//Func : ring_nb
//  in: y — ring layer
// out: bytes of one ring entry
//------------------------------------------------------------
uint64_t ring_nb(const layer_t & y)
{
    return y.runner_ring_nb;
}

//------------------------------------------------------------
//Func : ring_io
//rows of a ring layer's K or V to or from host memory (after the device's work so far); on the host the rows follow each
//other (ring_nb bytes each), in the ring one entry every y.ring_stride bytes
//  in: x; y; k — 0: K, 1: V; slot; e — first entry; m — entries; get (out) — host rows to fill, or NULL; set — host rows to write
// out: none
//------------------------------------------------------------
void ring_io(const qml_exec * x, const layer_t & y, int k, uint32_t slot, uint32_t e, uint32_t m, void * get, const void * set)
{
    io_wait();
    (void)x;
    uint8_t * d = y.runner_ring[k] + QML_CAST(uint64_t, slot) * y.ring_span + QML_CAST(uint64_t, e) * y.ring_stride;
    const uint64_t rb = y.runner_ring_nb, rs = y.ring_stride;
    cudaStream_t s = io_stream();
    if (get)
        s ? cudaMemcpy2DAsync(get, rb, d, rs, rb, m, cudaMemcpyDeviceToHost, s) : cudaMemcpy2D(get, rb, d, rs, rb, m, cudaMemcpyDeviceToHost);
    else
        s ? cudaMemcpy2DAsync(d, rs, set, rb, rb, m, cudaMemcpyHostToDevice, s) : cudaMemcpy2D(d, rs, set, rb, rb, m, cudaMemcpyHostToDevice);
    if (s)
        cudaStreamSynchronize(s);
}

//------------------------------------------------------------
//Func : ring_mapped
//  in: x; slot
// out: entries of the slot's ring backed by memory (the first ones: chunks are mapped from entry 0 on); --gpus: on every GPU's
//      pool (pools of their own widths map chunks of different entry counts)
//------------------------------------------------------------
uint32_t ring_mapped(const qml_exec * x, uint32_t slot)
{
    qml_kv_slot_info_t si;
    qml_kv_pool_slot_info(x->ring_pool, slot, &si);
    uint32_t n = std::min(si.mapped_tokens, x->ring_r);
    for (uint32_t g = 1; g < x->n_gpus; g++)
        if (const qml_kv_pool_t * pg = qml_kv_pool_on_device(x->ring_pool, QML_CAST(int32_t, g)))
        {
            qml_kv_pool_slot_info(pg, slot, &si);
            n = std::min(n, si.mapped_tokens);
        }
    return n;
}

//------------------------------------------------------------
//Func : ring_back
//backs the first n entries of a slot's ring with memory (chunks of the ring pool). When the pool has no chunk left, the
//rings of slots the KV pool no longer gives to a session are taken back first (their positions are gone with their KV)
//  in: x; slot; n — entries (at most ring_r)
// out: QML_OK, QML_ERR_NO_MEMORY (the ring pool holds no more), QML_ERR_IO
//------------------------------------------------------------
qml_status_t ring_back(qml_exec * x, uint32_t slot, uint32_t n)
{
    n = std::min(n, x->ring_r);
    qml_status_t st = qml_kv_pool_reserve(x->ring_pool, slot, n);
    if (st == QML_OK || !QML_IS(st, QML_E_NO_MEMORY))
        return st;
    bool freed = false;
    for (uint32_t s = 0; s < x->n_slots; s++)
    {
        qml_kv_slot_info_t a, b;
        qml_kv_pool_slot_info(x->pool, s, &a);
        qml_kv_pool_slot_info(x->ring_pool, s, &b);
        if (s == slot || a.owner_hash || !b.n_chunks)
            continue;
        qml_kv_pool_set_used(x->ring_pool, s, 0);
        std::fill(x->ring_row[s].begin(), x->ring_row[s].end(), -1);
        x->rs_pos[s] = -1;
        freed = true;
    }
    if (!freed)
        return st;
    qml_exec_step_wait(x);
    return qml_kv_pool_reserve(x->ring_pool, slot, n);
}
} // namespace

namespace
{
bool runner_open(qml_exec * x, char * reason, size_t reason_len);
uint64_t host_budget();
}

//------------------------------------------------------------
//Func : qml_exec_create
//opens the model on the runner over the span-layout pool (runner_open)
//  in: m — opened model
//  in: be — backend
//  in: pool — span-layout KV pool
//  in: out (out) — executor
//  in: n_gpus — above 1: the layers split over GPUs 0 .. n_gpus - 1 (the other arguments as the header says)
// out: QML_OK, QML_ERR_UNSUPPORTED (architecture, or a model the runner does not take: the reason in the error)
//------------------------------------------------------------
qml_status_t qml_exec_create(const qml_model_base_t * m, qml_backend_t * be, qml_kv_pool_t * pool, qml_exec_t ** out, int batch_invariant,
                             uint32_t graph_cache, uint32_t weight_cache_mb, uint32_t kv_dtype, uint32_t mtp_tokens, const int32_t * ban_ids,
                             uint32_t n_ban, int ple_host, int expert_host, uint64_t expert_keep_bytes, uint32_t expert_keep_rows,
                             uint64_t expert_lend_bytes, uint32_t n_ban_first, uint64_t ring_bytes, uint32_t n_ban_simplified,
                             uint32_t n_ban_other, uint32_t expert_cpu, const char * expert_store, const char * engram_path, uint32_t n_gpus,
                             uint32_t expert_peer, uint32_t n_lookup)
{
    *out = nullptr;
    if (n_gpus > 2 && (m->arch == QML_ARCH_DEEPSEEK41 || (expert_store && *expert_store)))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "--gpus: the DeepSeek-V4.1 executor (--expert-store) runs on one or two GPUs");
    if (m->arch == QML_ARCH_DEEPSEEK41 || (expert_store && *expert_store))
    {
        if (m->arch != QML_ARCH_DEEPSEEK41)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "--expert-store: DeepSeek-V4.1 models only");
        qml_kv_pool_stats_t ps;
        qml_kv_pool_stats(pool, &ps);
        deepseek41_opts_t o;
        const qml_st_model_t * st = qml_st_cast(const_cast<qml_model_base_t *>(m));
        if (!st)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "DeepSeek-V4.1: its dense safetensors folder as --model");
        o.dir = st->dir;
        o.store = expert_store ? expert_store : "";
        o.engram = engram_path ? engram_path : "";
        o.slots = QML_CAST(int, ps.n_slots);
        o.ctx = QML_CAST(int, ps.span_bytes / ps.token_stride);
        o.expert_cpu = QML_CAST(int, expert_cpu);
        o.gpus = QML_CAST(int, n_gpus);
        o.mtp_tokens = QML_CAST(int, mtp_tokens);
        std::string err;
        if (deepseek41_open(o, err) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "%s", err.c_str());
        qml_exec_t * x = new qml_exec_t;
        x->m = m, x->be = be, x->pool = pool, x->ds41 = true;
        x->n_slots = ps.n_slots;
        x->max_tokens = QML_CAST(uint32_t, o.ctx);
        x->ds_owner.assign(ps.n_slots, 0);
        x->ds_pos.assign(ps.n_slots, -1);
        *out = x;
        return QML_OK;
    }
    const arch_spec_t * sp = m->spec && m->spec->has_exec ? &m->spec->exec : nullptr;
    if (!sp)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "architecture %s: no model spec with an exec part (src/model/spec)",
                             m->spec ? m->spec->id.c_str() : "without a spec");
    const qml_hparams_t & h = m->hparams;
    // gemma4: sliding-window layers of their own width (and KV heads)
    if (sp->layer == QML_SPEC_LAYER_G4 && (!h.n_swa || !h.swa_pattern || h.head_dim_k_swa != h.head_dim_v_swa ||
                                 (h.n_layer_kv_from_start && h.n_layer_kv_from_start < 2)))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "gemma4: attention geometry not supported");
    const bool ds2 = sp->layer == QML_SPEC_LAYER_MLA, mla = ds2 && h.attn_kind == QML_ATTN_MLA;
    const bool moe = sp->moe == 1 || (sp->moe == 2 && h.n_expert);
    // deepseek2: K / V widths differ (older GGUF 192 / 128 per head; MLA 576 = latent 512 | rope 64, one KV head)
    if (ds2 && (!h.n_rot || !h.n_lora_kv || !h.head_dim_k_mla || h.head_dim_k_mla <= h.n_rot ||
                (mla ? (h.n_head_kv != 1 || h.head_dim_k != h.n_lora_kv + h.n_rot || h.head_dim_v != h.n_lora_kv || !h.head_dim_v_mla)
                     : (h.n_head_kv != h.n_head || h.head_dim_k != h.head_dim_k_mla)) ||
                (h.n_expert_groups > 1 && (h.n_expert % h.n_expert_groups || !h.n_group_used || h.n_group_used > h.n_expert_groups))))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "deepseek2 attention geometry (K %u, V %u, %u KV heads, rope %u, latent %u)",
                             h.head_dim_k, h.head_dim_v, h.n_head_kv, h.n_rot, h.n_lora_kv);
    if ((h.head_dim_k != h.head_dim_v && !ds2) || (h.n_expert != 0) != moe || (moe && (!h.n_expert_used || h.n_expert_used > h.n_expert)) ||
        (h.n_swa && !sp->swa) || ((h.full_attn_interval != 0) != (sp->recurrent != 0)) ||
        (h.full_attn_interval && (!h.ssm_d_conv || !h.ssm_d_state || !h.ssm_dt_rank || !h.ssm_n_group ||
                                  (h.ssm_d_inner != h.ssm_d_state * h.ssm_dt_rank && sp->layer != QML_SPEC_LAYER_WIDE && sp->layer != QML_SPEC_LAYER_NEMOTRON) ||   // Mistral 5: values 64 wide; Nemotron-H: Mamba2 heads
                                  h.ssm_dt_rank % h.ssm_n_group)))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "MLA / MoE / sliding window / recurrent layers of this architecture");
    qml_exec * x = new qml_exec;
    x->batch_invariant = batch_invariant != 0;
    x->graph_cache = graph_cache;
    if (ban_ids && n_ban)
        x->ban_ids.assign(ban_ids, ban_ids + n_ban);
    x->weight_cache_mb = weight_cache_mb;
    x->kv_dtype = kv_dtype;
    x->ple_host = ple_host != 0;
    x->ple_file = ple_host == 2;
    x->expert_host = expert_host != 0 && moe;
    x->expert_lend_pass = expert_host == 2 && moe;
    x->expert_keep_bytes = expert_keep_bytes;
    x->expert_cpu = x->expert_host ? expert_cpu : 0;
    x->expert_peer = x->expert_host && n_gpus > 1 ? expert_peer : 0;
    x->expert_keep_rows = expert_keep_rows;
    x->expert_lend_bytes = expert_lend_bytes;
    x->host_budget = expert_host == 3 && moe ? host_budget() : 0;
    x->n_ban_other = std::min<uint32_t>(n_ban_other, QML_CAST(uint32_t, x->ban_ids.size()));
    const uint32_t n_china = QML_CAST(uint32_t, x->ban_ids.size()) - x->n_ban_other;   // the ids of block_char_china first
    x->n_ban_first = std::min<uint32_t>(n_ban_first, n_china);
    x->n_ban_simplified = std::min<uint32_t>(n_ban_simplified, n_china - x->n_ban_first);
    x->ring_budget = ring_bytes;
    x->mtp = mtp_tokens == 1 && h.mtp_layers && !h.n_layer_kv_from_start ? 1u : 0u;   // one MTP layer: one token per step (more: --draft-model)
    x->dft_n = n_lookup ? n_lookup : !x->mtp && mtp_tokens > 1 ? mtp_tokens : 0u;   // --draft-lookup's or --draft-model's proposals (their decode step rows: runner_open)
    x->m = m;
    x->be = be;
    x->pool = pool;
    x->D = h.head_dim_k;
    x->Dv = h.head_dim_v;
    x->spec = sp;
    x->mla = mla;
    // Gemma 3 scales Q before attention (1 / sqrt(head_dim)) and attends with 1.0; deepseek2 gives its own (YaRN mscale)
    x->kq_scale = h.kq_scale > 0.0f ? h.kq_scale : h.attn_scale > 0.0f ? 1.0f : 1.0f / sqrtf(QML_CAST(float, h.head_dim_k));
    x->HQ = h.n_head;
    x->HKV = h.n_head_kv;
    // RoPE THW (SenseNova U1): text rows (h = w = 0) turn only the first half of each head, NEOX pairs (n_rot = head_dim / 2)
    x->rope_mode = h.rope_kind == QML_ROPE_NEOX || h.rope_kind == QML_ROPE_THW ? k_rope_neox : 0;
    x->mrope = h.rope_sections[0] || h.rope_sections[1] || h.rope_sections[2] || h.rope_sections[3];
    if (x->mrope)                               // llama.cpp qwen35 / qwen3vl: interleaved M-RoPE; qwen2vl: in sections
        x->rope_mode = h.rope_kind == QML_ROPE_MROPE ? k_rope_mrope : k_rope_imrope;
    x->n_rot = h.n_rot ? h.n_rot : h.head_dim_k;
    qml_kv_pool_stats_t ps;
    qml_kv_pool_stats(pool, &ps);
    x->bpt = ps.token_stride;                       // row stride (padded in TOKEN_ALIGNED pools)
    x->span = ps.span_bytes;
    x->max_tokens = QML_CAST(uint32_t, ps.span_bytes / ps.token_stride);
    x->n_slots = ps.n_slots;
    // MLA flash attention (576 / 512) runs on CUDA only over a multiple of 256 rows: the attended length
    // n_kv_pad is clamped to max_tokens, so a slot holds a multiple of 256 tokens
    if (mla)
        x->max_tokens = x->max_tokens / k_kv_pad * k_kv_pad;
    if (!x->max_tokens)
    {
        delete x;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "MLA: slot below %u tokens", k_kv_pad);
    }
    // qml_serve --gpus: the layer split takes plain layers only (each layer's weights, KV and states on one GPU, only the hidden
    // rows handed on); what it does not take is refused before anything is allocated
    x->n_gpus = std::max<uint32_t>(n_gpus, 1);
    if (x->n_gpus > 1)
    {
        const char * no = be->kind != QML_BACKEND_CUDA || be->device_index != 0 ? "a CUDA backend on device 0"
                          // Mistral 5 and the gated multi-stream residual (Qwen4): states per GPU, streams handed on
                          : (h.full_attn_interval || h.ssm_d_state) && sp->layer != QML_SPEC_LAYER_WIDE && sp->mhc != QML_SPEC_MHC_GATED ? "recurrent layers"
                          : mla || ds2 ? "latent attention (MLA)"
                          : sp->mhc && sp->mhc != QML_SPEC_MHC_GATED ? "the multi-stream residual without gates"
                          : h.n_embd_per_layer || ((h.ple_kind == QML_PLE_NGRAM || ple_host) && sp->mhc != QML_SPEC_MHC_GATED) ? "per-layer embeddings"
                          : x->mtp && sp->layer != QML_SPEC_LAYER_WIDE && sp->mhc != QML_SPEC_MHC_GATED ? "MTP layers (--mtp-tokens)"
                          : kv_dtype == QML_DTYPE_I8 ? "int8 KV (--kv-dtype int8)"
                          : n_gpus > h.n_layer ? "more GPUs than layers" : nullptr;
        if (no)
        {
            delete x;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "--gpus %u: the layer split does not take %s", n_gpus, no);
        }
    }
    char why[160] = "";
    if (!runner_open(x, why, sizeof why))
    {
        delete x;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "the runner does not take the model: %s", why);
    }
    *out = x;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_exec_expert_lend
//  in: x; lend
// out: status
//------------------------------------------------------------
qml_status_t qml_exec_expert_lend(qml_exec_t * x, int lend)
{
    return qml_runner_expert_lend(x ? x->dec : nullptr, lend);
}

//------------------------------------------------------------
//Func : qml_exec_destroy
//frees the runner, the weights and the state buffers
//  in: x — executor (NULL is a no-op)
// out: none
//------------------------------------------------------------
//Func : gpu_numa_node
//the NUMA node of a GPU's PCIe device (sysfs), -1 when unknown (one node, no sysfs entry, an integrated GPU)
//  in: gpu — CUDA device index
// out: the node or -1
static int gpu_numa_node(int gpu)
{
    char bus[64] = {};
    int node = -1;
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, gpu) != cudaSuccess)
    {
        cudaGetLastError();
        return -1;
    }
    for (char * p = bus; *p; p++)
        *p = QML_CAST(char, tolower(*p));
    FILE * f = fopen((std::string("/sys/bus/pci/devices/") + bus + "/numa_node").c_str(), "r");
    if (f)
    {
        if (fscanf(f, "%d", &node) != 1)
            node = -1;
        fclose(f);
    }
    return node;
}

static void * host_alloc_pinned(uint64_t bytes, bool huge, bool & by_mmap, bool portable);

//Func : host_alloc
//The host arena: pinned and mapped for the GPU (cudaHostAlloc); with huge (--expert-host-cpu: the CPU reads it) anonymous memory
//with MADV_HUGEPAGE (2 MB pages where the kernel has them) registered by cudaHostRegister instead, cudaHostAlloc when that
//fails. On 2 MB pages a CPU reads the arena faster (H200: 139 -> 212 GB/s); the GPU copies from it at the
//same speed (H200). Without --expert-host-cpu the arena stays as before on every device (2 MB pages measured on the H200 only)
//  in: bytes — size
//  in: huge — try 2 MB pages
//  in: by_mmap (out) — 1: mmap + cudaHostRegister (free with host_free and the same size)
//  in: portable — qml_serve --gpus: pinned for every GPU, not only the current one (cudaHostAllocPortable; the registered
//      memory is portable already)
//  in: node — the NUMA node to fill first (the GPU's), -1: the thread's policy. While the pages are pinned the thread's
//      policy is "preferred node" (the kernel takes the nearest nodes next when it is full), then the policy before; a
//      policy set already (numactl --membind / --preferred) is kept. 2 x B200 (GPUs on node 2 of 6): Amazon Ergo's 460 GB
//      arena landed on the far socket on some starts (nodes 3 - 5), 1 user 25.85 against 24.90 - 24.96 ms/token on nodes 1 - 2
// out: the memory (its device address by cudaHostGetDevicePointer), NULL when neither way gives it
static void * host_alloc(uint64_t bytes, bool huge, bool & by_mmap, bool portable = false, int node = -1)
{
    by_mmap = false;
    // the thread's memory policy: MPOL_DEFAULT 0, MPOL_PREFERRED 1 (linux/mempolicy.h), a mask of 1,024 nodes
    constexpr int k_mpol_default = 0, k_mpol_preferred = 1;
    constexpr unsigned long k_max_node = 1024;
    unsigned long mask[k_max_node / (8 * sizeof(unsigned long))] = {};
    int mode = -1;
    bool placed = false;
    if (node >= 0 && QML_CAST(unsigned long, node) < k_max_node &&
        syscall(SYS_get_mempolicy, &mode, nullptr, 0UL, nullptr, 0UL) == 0 && mode == k_mpol_default)
    {
        mask[QML_CAST(unsigned long, node) / (8 * sizeof(unsigned long))] = 1UL << (QML_CAST(unsigned long, node) % (8 * sizeof(unsigned long)));
        placed = syscall(SYS_set_mempolicy, k_mpol_preferred, mask, k_max_node + 1) == 0;
    }
    void * r = host_alloc_pinned(bytes, huge, by_mmap, portable);
    if (placed)
        syscall(SYS_set_mempolicy, k_mpol_default, nullptr, 0UL);
    return r;
}
//Func : host_alloc_pinned
//host_alloc's memory on the thread's policy
//  in: bytes, huge, by_mmap (out), portable — as host_alloc
// out: the memory or NULL
static void * host_alloc_pinned(uint64_t bytes, bool huge, bool & by_mmap, bool portable)
{
    by_mmap = false;
    void * p = huge ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : MAP_FAILED;
    if (p != MAP_FAILED)
    {
        madvise(p, bytes, MADV_HUGEPAGE);
        if (cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess)
        {
            by_mmap = true;
            return p;
        }
        cudaGetLastError();
        munmap(p, bytes);
    }
    p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | (portable ? cudaHostAllocPortable : 0u)) != cudaSuccess)
    {
        cudaGetLastError();
        p = nullptr;
    }
    return p;
}
//Func : host_free
//Frees host_alloc's memory
//  in: p — the memory (NULL: nothing)
//  in: bytes — its size
//  in: by_mmap — host_alloc's by_mmap
// out: none
static void host_free(void * p, uint64_t bytes, bool by_mmap)
{
    if (!p)
        return;
    if (by_mmap)
        cudaHostUnregister(p), munmap(p, bytes);
    else
        cudaFreeHost(p);
}

//------------------------------------------------------------
//Func : free_stages
//qml_serve --gpus: the runners, weight arenas, identity block tables and streams of the GPUs past 0, each freed with its GPU
//current (device 0 current again after); nothing with one GPU
//  in: x
// out: none (the vectors emptied)
//------------------------------------------------------------
static void free_stages(qml_exec * x)
{
    for (size_t g = 1; g < x->stages.size() || g < x->warenas.size() || g < x->kv_blks.size() || g < x->stage_st.size(); g++)
    {
        cudaSetDevice(QML_CAST(int, g));
        if (g < x->stages.size())
            qml_runner_destroy(x->stages[g]);
        if (g < x->warenas.size())
            cudaFree(x->warenas[g]);
        if (g < x->kv_blks.size())
            cudaFree(x->kv_blks[g]);
        if (g < x->stage_st.size() && x->stage_st[g])
            cudaStreamDestroy(x->stage_st[g]);
    }
    if (x->n_gpus > 1)
        cudaSetDevice(0);
    x->stages.clear(), x->warenas.clear(), x->kv_blks.clear(), x->stage_st.clear();
}

void qml_exec_destroy(qml_exec_t * x)
{
    if (!x)
        return;
    if (x->ds41)
    {
        deepseek41_close();
        delete x;
        return;
    }
    free_stages(x);
    if (x->dft || x->dft_steps)
        qml_log(QML_LOG_INFO, "exec", "proposals checked: %llu steps, %llu proposals, %llu accepted (%.2f tokens a step)", QML_CAST(unsigned long long, x->dft_steps),
                QML_CAST(unsigned long long, x->dft_proposed), QML_CAST(unsigned long long, x->dft_accepted),
                x->dft_steps ? 1.0 + QML_CAST(double, x->dft_accepted) / QML_CAST(double, x->dft_steps) : 0.0);
    if (x->dft_steps)
        qml_log(QML_LOG_INFO, "exec", "--draft-model: a step %.2f ms pass, %.2f ms ids, %.2f ms context, %.2f ms proposals",
                x->dft_us[0] / 1e3 / x->dft_steps, x->dft_us[1] / 1e3 / x->dft_steps, x->dft_us[2] / 1e3 / x->dft_steps, x->dft_us[3] / 1e3 / x->dft_steps);
    dflash2_close(x->dft);
    cudaFree(x->dft_tap);
    qml_runner_destroy(x->dec);
    cudaFree(x->kv_blk);
    cudaFree(x->warena);
    host_free(x->harena, x->harena_bytes, x->harena_mmap);
    cudaFree(x->wconv_mem);
    for (std::vector<void *> * v : { &x->wconv_gpu, &x->ple_gpu })
        for (void * p : *v)
            cudaFree(p);
    cudaFree(x->runner_yarn);
    cudaFree(x->runner_rs);
    for (void * p : x->rs_gpu)
        cudaFree(p);
    qml_kv_pool_destroy(x->ring_pool);
    cudaFree(x->runner_kb);
    cudaFree(x->runner_ple);
    if (x->sdpa_st)
        cudaStreamDestroy(x->sdpa_st);
    delete x;
}

namespace
{
//------------------------------------------------------------
//Func : dec_kind_why
//the model-wide conditions of the runner (runner_open)
//  in: x — executor (spec, hyper-parameters, RoPE mode)
// out: NULL, or why the path does not take the model
//------------------------------------------------------------
const char * dec_kind_why(const qml_exec * x)
{
    const qml_hparams_t & h = x->m->hparams;
    const rope_t r = rope_of(h, false);
    const rope_t rs = rope_of(h, true);
    // gated delta net layers and the attention output gate (Qwen3.5) are on the path; interleaved M-RoPE (Qwen3.5, Qwen3-VL) is
    // NEOX RoPE for text tokens (every section at the same position; image rows bring their h / w positions), and decode steps
    // are text tokens
    // Gemma 3: GELU-gated dense FFN, embedding scale, post norms, Q scale, the sliding-window layers' own RoPE
    // Gemma 4 dense: each layer kind's head width, KV heads and RoPE, V = K without a V projection, the V norm, the
    // layer output scale, the logit softcap (also on standard layers: Muse Glimmer); per-layer embeddings and shared KV layers (E2B / E4B); the dense FFN
    // beside GELU-gated experts (26B-A4B)
    const bool g4 = x->spec->layer == QML_SPEC_LAYER_G4;
    // deepseek2 latent attention from an MLA GGUF: k_b / v_b per head, V = the latent of the K row; ggml's YaRN ramp
    // as frequency factors (runner_open); the older GGUF's attn_kv_b split at load (split_kv_b)
    const bool mla = x->spec->layer == QML_SPEC_LAYER_MLA && x->mla && !x->mrope;
    // Raon-1 mini: SiTU-GLU in the dense FFN, the shared expert and the experts
    const bool situ = x->spec->mhc && x->spec->act == QML_SPEC_ACT_SITU && x->spec->moe_act == QML_SPEC_ACT_SITU;
    // Amazon Ergo: ReLU^2 without a gate in every FFN, the residual blend, the experts' output norms
    const bool ergo = x->spec->layer == QML_SPEC_LAYER_ERGO && x->spec->act == QML_SPEC_ACT_RELU2 && x->spec->moe_act == QML_SPEC_ACT_RELU2;
    // Mistral 5: wide blocks with clamped ReLU^2 FFNs (runner wide_block_step)
    const bool wide = x->spec->layer == QML_SPEC_LAYER_WIDE && x->spec->act == QML_SPEC_ACT_RELU2 && x->spec->moe_act == QML_SPEC_ACT_RELU2;
    // Nemotron-H: Mamba2 or attention without RoPE, ReLU^2 experts without a gate and a gate-less shared expert (runner attn kind
    // mamba2, FFN kind relu2_moe)
    const bool nemo = x->spec->layer == QML_SPEC_LAYER_NEMOTRON && x->spec->act == QML_SPEC_ACT_RELU2 && x->spec->moe_act == QML_SPEC_ACT_RELU2;
    const bool relu2 = ergo || wide || nemo;
    if ((x->spec->layer != QML_SPEC_LAYER_STD && !g4 && !mla && !relu2) || (x->spec->act != QML_SPEC_ACT_SILU && x->spec->act != QML_SPEC_ACT_GELU && !situ && !relu2) ||
        (h.n_expert && x->spec->moe_act != QML_SPEC_ACT_SILU && x->spec->moe_act != QML_SPEC_ACT_OAI && !g4 && !situ && !relu2) ||
        (x->spec->act == QML_SPEC_ACT_GELU && h.n_expert && !g4) ||
        (x->spec->v_norm && !g4) || (x->mla && !mla) || (x->mrope && x->rope_mode != k_rope_imrope && x->rope_mode != k_rope_mrope) || (h.final_logit_softcap > 0.0f && !g4 && x->spec->layer != QML_SPEC_LAYER_STD))
        return "layer kind";
    const bool mrope_text = x->mrope && (x->rope_mode == k_rope_imrope || x->rope_mode == k_rope_mrope);
    if ((x->rope_mode != 0 && x->rope_mode != k_rope_neox && !mrope_text) || (r.ext_factor > 0.0f && !mla) || (rs.ext_factor > 0.0f && !mla) ||
        (h.n_swa && QML_FLOAT_NOT_EQ(rs.attn_factor, r.attn_factor)))
        return "RoPE or score scale";
    return nullptr;
}

qml_runner_w_t runner_w(const qml_exec * x, qml_tensor_role_t role, int32_t layer);

//------------------------------------------------------------
//Func : is_mhc_bf16
//  in: x — executor (device, hyper-parameters set); L — its layers, weights set
// out: true for gated hyper-connections with BF16 experts (Qwen4) on compute capability 10.x: the decode path's switches then differ from
//      the GPU table's (dec_bf16_mma, dec_overlap)
//------------------------------------------------------------
bool is_mhc_bf16(const qml_exec * x, const std::vector<qml_runner_layer_t> & L)
{
    int cc = 0;
    cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, QML_CAST(int, x->be->device_index));
    return cc == 10 && x->m->hparams.mhc_rank && x->spec->mhc == QML_SPEC_MHC_GATED && !L.empty() && L.back().gate_exps.type == QML_TENSOR_T_BF16;
}

//------------------------------------------------------------
//Func : dec_model_fill
//the decode path's model description from its layers and the executor (geometry, RoPE, experts, KV pool and its identity
//block table, expert activation), checked by qml_runner_supported
//  in: x — executor; L — layers; tok, out_norm, output — model weights; m (out); reason, reason_len (out)
// out: true when the path takes the model (x->kv_blk set when identity blocks apply)
//------------------------------------------------------------
bool dec_model_fill(qml_exec * x, std::vector<qml_runner_layer_t> & L, const qml_runner_w_t & tok, const qml_runner_w_t & out_norm,
                    const qml_runner_w_t & output, qml_runner_model_t & m, char * reason, size_t reason_len)
{
    const qml_hparams_t & h = x->m->hparams;
    const rope_t r = rope_of(h, false);
    const bool situ = x->spec->mhc && x->spec->act == QML_SPEC_ACT_SITU;   // Raon-1 mini: SiTU-GLU (dec_kind_why)
    m = qml_runner_model_t{};
    m.n_layer = QML_CAST(uint32_t, L.size()) - x->mtp, m.n_embd = h.n_embd, m.n_vocab = h.n_vocab;
    if (x->mtp)
    {
        // the MTP layer (L[n_layer]): its input from the next token's embedding and the stack's last streams, its final read
        const int32_t ml = QML_CAST(int32_t, h.n_layer);
        m.mtp_layers = x->mtp;
        m.mtp.fc_embd = runner_w(x, QML_ROLE_MTP_FC_EMBD, ml), m.mtp.fc_hidden = runner_w(x, QML_ROLE_MTP_FC_HIDDEN, ml);
        m.mtp.norm_embd = runner_w(x, QML_ROLE_MTP_NORM_EMBD, ml), m.mtp.norm_hidden = runner_w(x, QML_ROLE_MTP_NORM_HIDDEN, ml);
        m.mtp.out.norm = runner_w(x, QML_ROLE_MHC_OUT_NORM, ml), m.mtp.out.down = runner_w(x, QML_ROLE_MHC_OUT_DOWN, ml);
        m.mtp.out.up = runner_w(x, QML_ROLE_MHC_OUT_UP, ml);
        m.mtp_norm_out = runner_w(x, QML_ROLE_MTP_NORM_OUT, ml);   // a model without the gated multi-stream residual (Qwen3.5 MoE)
        const bool gated = x->spec->mhc == QML_SPEC_MHC_GATED;
        // (Mistral 5: one matrix over both parts, fc_hidden)
        if ((!m.mtp.fc_embd.data && x->spec->layer != QML_SPEC_LAYER_WIDE) || !m.mtp.fc_hidden.data || !m.mtp.norm_embd.data || !m.mtp.norm_hidden.data ||
            (gated ? !m.mtp.out.norm.data || !m.mtp.out.down.data || !m.mtp.out.up.data : x->spec->mhc != 0 || !m.mtp_norm_out.data))
        {
            snprintf(reason, reason_len, "MTP layer weights (its final read: the gated multi-stream residual's, or mtp_norm without one)");
            return false;
        }
    }
    m.HQ = x->HQ, m.HKV = x->HKV, m.D = x->D, m.n_rot = x->n_rot, m.eps = h.norm_eps;
    m.neox = x->rope_mode == k_rope_neox || x->mrope ? 1 : 0;
    m.q_gate = x->spec->q_gate ? 1 : 0;
    m.shared_expert = x->spec->shared_expert;
    if (x->mrope)                                     // image rows' h / w positions (qml_batch_rows_t.pos_hw)
        std::copy(h.rope_sections, h.rope_sections + 4, m.sections), m.mrope = x->rope_mode == k_rope_mrope ? 1 : 0;
    if (x->n_rec)
        m.rec.K = h.ssm_d_conv, m.rec.Hk = h.ssm_n_group, m.rec.Hv = h.ssm_dt_rank, m.rec.S = h.ssm_d_state, m.rec.head_map = x->ba_regrouped ? 1 : 0,
        m.rec.decay_rank = h.ssm_decay_rank, m.rec.floor = h.ssm_gate_floor, m.rec.gate_sigmoid = h.ssm_gate_sigmoid ? 1u : 0u;
    if (x->spec->mhc)                                 // multi-stream residual (Raon-mHC, or gated: Qwen4)
        m.mhc_n = h.mhc_n_stream, m.mhc_post_factor = h.mhc_post_factor, m.mhc_eps = h.mhc_eps;
    if (x->spec->mhc == QML_SPEC_MHC_GATED)
    {
        m.mhc_rank = h.mhc_rank, m.mhc_eps = h.norm_eps;
        m.mhc_out.norm = runner_w(x, QML_ROLE_MHC_OUT_NORM, -1), m.mhc_out.down = runner_w(x, QML_ROLE_MHC_OUT_DOWN, -1);
        m.mhc_out.up = runner_w(x, QML_ROLE_MHC_OUT_UP, -1);
    }
    if (h.ple_kind == QML_PLE_NGRAM)
        m.ple_kind = QML_TENSOR_PLE_NGRAM, m.ple_ngram = h.ple_ngram, m.ple_heads = h.ple_heads, m.ple_eos = QML_CAST(int32_t, h.ple_eos);
    m.theta_scale = powf(r.base, -2.0f / QML_CAST(float, x->n_rot)), m.freq_scale = r.scale, m.kq_scale = x->kq_scale;
    if (h.rope_kind == QML_ROPE_THW && h.rope_freq_base_hw > 0.0f && x->D > x->n_rot)   // RoPE THW: each h / w quarter's pairs
        m.theta_scale_hw = powf(h.rope_freq_base_hw, -2.0f / QML_CAST(float, (x->D - x->n_rot) / 2));
    {
        // Gemma 3: the sliding-window layers' RoPE (base 10,000 unscaled), Q scaled before attention (its scale as the
        // score scale), embedding rows times sqrt(n_embd), the GELU gate
        const rope_t rs = rope_of(h, true);
        if (h.n_swa && (QML_FLOAT_NOT_EQ(rs.base, r.base) || QML_FLOAT_NOT_EQ(rs.scale, r.scale)))
            m.theta_scale_swa = powf(rs.base, -2.0f / QML_CAST(float, x->n_rot)), m.freq_scale_swa = rs.scale;
        if (h.attn_scale > 0.0f && h.kq_scale <= 0.0f)
            m.kq_scale = h.attn_scale;
        m.embd_scale = x->spec->embd_scale ? sqrtf(QML_CAST(float, h.n_embd)) : 0.0f;
        m.ffn_act = x->spec->act == QML_SPEC_ACT_GELU ? 1u : situ ? 2u : 0u;
        if (situ)
            m.act_beta = h.act_beta, m.act_value_beta = h.act_value_beta, m.steer_alpha = h.steer_alpha, m.steer_alpha_off = h.steer_alpha_off;
        m.v_norm = x->spec->v_norm ? 1u : 0u;                 // Gemma 4
        m.logit_softcap = h.final_logit_softcap > 0.0f ? h.final_logit_softcap : 0.0f;
        if ((x->spec->layer == QML_SPEC_LAYER_G4 || x->spec->mhc) && h.n_embd_per_layer)   // Gemma 4 E2B / E4B, Raon-1 nano: per-layer embeddings
        {
            m.n_embd_per_layer = h.n_embd_per_layer;
            m.ple_tok_embd = runner_w(x, QML_ROLE_PLE_TOKEN_EMBD, -1), m.ple_model_proj = runner_w(x, QML_ROLE_PLE_MODEL_PROJ, -1);
            m.ple_proj_norm = runner_w(x, QML_ROLE_PLE_PROJ_NORM, -1);
        }
    }
    m.n_expert = h.n_expert, m.top_k = h.n_expert_used, m.gating = h.expert_gating, m.norm_topk = h.expert_weights_norm;
    m.w_scale = h.expert_weights_scale;
    m.tok_embd = tok, m.out_norm = out_norm, m.output = output.data ? output : tok;
    m.layers = L.data();
    m.pool = QML_PTR_CAST(void *, qml_kv_pool_base(x->pool)), m.span = x->span, m.bpt = x->bpt, m.n_slots = x->n_slots, m.max_rows = x->max_tokens;
    m.pool_bytes = x->span * x->n_slots;
    m.moe_em_min_s = QML_CAST(uint32_t, std::max<int64_t>(0, qml_env_int(QML_ENV_DEC_EXPERT_MAJOR,
                                                                 qml_gpu_tune(QML_CAST(int, x->be->device_index))->moe_em_min_s)));
    m.mv_mma_min_s = QML_CAST(uint32_t, std::max<int64_t>(0, qml_env_int(QML_ENV_DEC_INT8_MMA,
                                                                 qml_gpu_tune(QML_CAST(int, x->be->device_index))->mv_mma_min_s)));
    m.mv_mma_order = qml_env_int(QML_ENV_DEC_INT8_MMA_ORDER, qml_gpu_tune(QML_CAST(int, x->be->device_index))->mv_mma_order) ? 1u : 0u;
    // gated hyper-connections with BF16 experts (Qwen4) on compute capability 10.x: on without the environment variable (B200, 32 / 64
    // users, batch_invariant 1: 1,115 / 1,170 tok/s off, 3,551 / 4,844 on; TENSOR-CORE-PLAN 6.225)
    m.dec_bf16_mma = qml_env_int(QML_ENV_DEC_BF16_MMA, qml_gpu_tune(QML_CAST(int, x->be->device_index))->dec_bf16_mma || is_mhc_bf16(x, L)) ? 1u : 0u;
    m.dec_overlap = x->dec_overlap && (x->n_gpus == 1 || x->mtp) ? 1u : 0u;                   // runner_open
    m.rs_half = x->rs_half.empty() ? nullptr : x->rs_half.data();
    m.rs_rows = x->rs_half.empty() ? 0u : x->rs_rows;
    m.batch_invariant = x->batch_invariant ? 1u : 0u;
    m.max_graphs = x->graph_cache;
    m.eog_ids = x->m->vocab.eog_ids, m.n_eog = x->m->vocab.n_eog;   // ignore_eos rows drawn on the GPU (qml_runner_seq_t.ignore_eog)
    m.ban_ids = x->ban_ids.empty() ? nullptr : x->ban_ids.data(), m.n_ban = QML_CAST(uint32_t, x->ban_ids.size());   // block_char_china rows
    m.n_ban_first = x->n_ban_first;
    m.n_ban_simplified = x->n_ban_simplified;
    m.n_ban_other = x->n_ban_other;                             // block_char_other rows
    m.weight_cache_mb = x->weight_cache_mb;
    m.expert_keep_bytes = x->expert_host ? x->expert_keep_bytes : 0;   // --expert-host: the device cache of experts beside it
    m.expert_keep_rows = x->expert_host ? x->expert_keep_rows : 0;
    m.expert_lend_bytes = x->expert_host ? x->expert_lend_bytes : 0;
    // --expert-host hybrid: 2, the runner lends the pass buffers to the cache only when the cache would hold too few slots
    m.expert_lend_pass = x->expert_lend_pass && x->expert_keep_rows ? 1 : x->host_budget && x->expert_keep_rows && !x->expert_ram_slots ? 2 : 0;
    m.expert_cpu = x->expert_host ? x->expert_cpu : 0;   // --expert-host-cpu: the arena's host address for the CPU workers
    m.host_arena = QML_PTR_CAST(const uint8_t *, x->harena), m.host_arena_dev = QML_PTR_CAST(const uint8_t *, x->harena_dev);
    m.host_arena_bytes = x->harena_bytes;
    m.expert_ram_slots = x->expert_ram_slots;   // --expert-host GPU / RAM tiers
    m.expert_file = x->expert_file;   // --expert-host hybrid: the experts in the model file
    m.kv_dtype = x->kv_dtype;
    m.window = h.n_swa, m.ring = x->ring_r, m.mscale = r.attn_factor;
    if (x->mla)
    {
        // latent attention: K row latent | rope part (x->D), one KV head; ggml's YaRN ramp is in the layers' frequency factors
        // (runner_open), its magnitude here (attn_factor times 1 + 0.1 ln(1 / scale): 1 for deepseek2, whose attn_factor cancels it)
        m.mla_lat = h.n_lora_kv, m.mla_nope = h.head_dim_k_mla - h.n_rot, m.mla_dv = h.head_dim_v_mla;
        if (QML_FLOAT_NOT_EQ(r.ext_factor, 0.0f))
            m.mscale = r.attn_factor * (1.0f + 0.1f * logf(1.0f / r.scale));
    }
    const uint64_t rps = x->bpt ? x->span / x->bpt : 0;
    const uint32_t bps = (x->max_tokens + 255) / 256;
    if (!qml_env_flag(QML_ENV_EXEC_SLOT_SPANS, 0) && x->bpt && x->span % x->bpt == 0 && 256ull * bps <= rps && rps * x->n_slots < (1ull << 32))
    {
        std::vector<uint32_t> t(QML_CAST(size_t, x->n_slots) * bps);
        for (uint32_t s = 0; s < x->n_slots; s++)
            for (uint32_t z = 0; z < bps; z++)
                t[QML_CAST(size_t, s) * bps + z] = QML_CAST(uint32_t, s * rps + 256ull * z);
        if (!x->kv_blk && cudaMalloc(&x->kv_blk, t.size() * 4) != cudaSuccess)
            x->kv_blk = nullptr;
        if (x->kv_blk && cudaMemcpy(x->kv_blk, t.data(), t.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess)
            m.blk = x->kv_blk, m.blk_per_slot = bps;
        else
        {
            cudaFree(x->kv_blk);
            x->kv_blk = nullptr;
        }
    }
    if (x->spec->moe_act == QML_SPEC_ACT_OAI)
        m.moe_act = 1, m.act_alpha = QML_SWIGLU_OAI_ALPHA, m.act_limit = QML_SWIGLU_OAI_LIMIT;
    if (x->spec->layer == QML_SPEC_LAYER_G4 && h.n_expert)
        m.moe_act = 2;                                         // Gemma 4: GELU-gated experts
    if (situ && h.n_expert)
        m.moe_act = 3;                                         // Raon-1 mini: SiTU-GLU experts (act_beta / act_value_beta set above)
    if (x->spec->layer == QML_SPEC_LAYER_ERGO)
        m.ergo = 1, m.ffn_act = 3, m.moe_act = 4;              // Amazon Ergo: ReLU^2 without a gate, ergo_ffn and the blend
    if (x->spec->layer == QML_SPEC_LAYER_NEMOTRON)
        m.ffn_act = 3, m.moe_act = 4, m.mamba_p = h.ssm_dt_rank ? h.ssm_d_inner / h.ssm_dt_rank : 0;   // Nemotron-H: Mamba2 heads, ReLU^2
    if (x->spec->layer == QML_SPEC_LAYER_WIDE)
    {
        // Mistral 5: the wide residual's streams and final read, the delta product's steps, the clamp, the decay's bound
        m.wide_n = QML_CAST(uint32_t, meta_num(x->m, "mistral5_streams", 0)), m.wide_out = runner_w(x, QML_ROLE_WIDE_READ, -1);
        m.gdp_steps = QML_CAST(uint32_t, meta_num(x->m, "mistral5_gdp_steps", 1)), m.act_clamp = QML_CAST(float, meta_num(x->m, "mistral5_clamp", 0));
        m.gdp_floor = QML_CAST(float, meta_num(x->m, "mistral5_gdp_decay_floor", 0)), m.moe_act = 4, m.ffn_act = 3;
        m.bias_score = meta_num(x->m, "mistral5_bias_score", 0) > 0;
        m.idx_topk = h.idx_n_head ? h.idx_budget : 0;                              // the sparse attention's rows
    }
    if (h.n_expert_groups > 1)
        m.n_expert_groups = h.n_expert_groups, m.n_group_used = h.n_group_used;
    return qml_runner_supported(&m, reason, reason_len) != 0;
}

//------------------------------------------------------------
//Func : dec_prefill_on
//the runner's prefill path for every pass length when the model takes it; decode then follows its attention definition
//  in: x — executor (runner open); reason, reason_len (out) — why not
// out: true when on (pf_on)
//------------------------------------------------------------
bool dec_prefill_on(qml_exec * x, char * reason, size_t reason_len)
{
    if (x->n_gpus > 1)
    {
        // --gpus: every GPU's runner takes the prefill path, each asked with its GPU current
        bool ok = true;
        for (uint32_t g = 0; g < x->n_gpus && ok; g++)
            ok = cudaSetDevice(QML_CAST(int, g)) == cudaSuccess && qml_runner_prefill_supported(x->stages[g], reason, reason_len);
        for (uint32_t g = 0; g < x->n_gpus && ok; g++)
            cudaSetDevice(QML_CAST(int, g)), qml_runner_set_split_wide(x->stages[g], 1);
        cudaSetDevice(0);
        if (!ok)
            return false;
    }
    else if (!qml_runner_prefill_supported(x->dec, reason, reason_len))
        return false;
    x->pf_on = true;
    if (x->n_gpus <= 1)
        qml_runner_set_split_wide(x->dec, 1);              // decode follows the prefill path's attention definition
    qml_log(QML_LOG_INFO, "exec", "prefill passes of every length on the runner (runner qml_runner_prefill: cuDNN attention "
            "from %s), decode attention in the same split-wide definition", x->batch_invariant ? "requests of 1,024 rows" : "1,024 rows");
    return true;
}

//------------------------------------------------------------
//Func : runner_w
//  in: x — executor (runner_open: handles made); role; layer (-1: model-wide)
// out: the model tensor's handle (data NULL: the model has none)
//------------------------------------------------------------
qml_runner_w_t runner_w(const qml_exec * x, qml_tensor_role_t role, int32_t layer)
{
    const int32_t i = qml_model_find(x->m, role, layer);
    return i >= 0 ? x->wh[QML_CAST(size_t, i)] : qml_runner_w_t{};
}

//------------------------------------------------------------
//Func : runner_close
//undoes runner_open after a failure: the arena, the factors, the identity block table, the decode path, the layers
//  in: x
// out: none
//------------------------------------------------------------
void runner_close(qml_exec * x)
{
    free_stages(x);
    qml_runner_destroy(x->dec);
    x->dec = nullptr;
    x->pf_on = false;
    cudaFree(x->warena), x->warena = nullptr;
    host_free(x->harena, x->harena_bytes, x->harena_mmap), x->harena = nullptr;
    cudaFree(x->wconv_mem), x->wconv_mem = nullptr;
    for (std::vector<void *> * v : { &x->wconv_gpu, &x->ple_gpu })
    {
        for (void * p : *v)
            cudaFree(p);
        v->clear();
    }
    x->wconv.clear();
    cudaFree(x->runner_yarn), x->runner_yarn = nullptr;
    cudaFree(x->kv_blk), x->kv_blk = nullptr;
    cudaFree(x->runner_rs), x->runner_rs = nullptr;
    for (void * p : x->rs_gpu)
        cudaFree(p);
    x->rs_gpu.clear();
    cudaFree(x->mtp_tok), x->mtp_tok = nullptr;
    qml_kv_pool_destroy(x->ring_pool), x->ring_pool = nullptr, x->runner_ring = nullptr;
    cudaFree(x->runner_kb), x->runner_kb = nullptr;
    cudaFree(x->runner_ple), x->runner_ple = nullptr;
    x->ple_hist_at.clear(), x->ple_conv_at.clear(), x->ple_h_nb = x->ple_c_nb = 0;
    x->ring_r = 0;
    x->ring_row.clear();
    x->rs_half.clear();
    x->n_rec = 0;
    x->ba_regrouped = false;
    x->wh.clear();
    x->L.clear();
}

//------------------------------------------------------------
//Func : regroup_ba
//Qwen3-Next's [beta | alpha] matrix of each recurrent layer (per key head: the beta rows of its value heads, then their
//alpha rows) regrouped in place in the arena into every alpha row then every beta row, the order of the separate alpha
//and beta matrices that the decode and prefill paths read (layer handles set by runner_open)
//  in: x — executor (runner_open, weights loaded); L — the decode layers
// out: true when every such matrix is regrouped
//------------------------------------------------------------
bool regroup_ba(qml_exec * x, const std::vector<qml_runner_layer_t> & L)
{
    const qml_hparams_t & h = x->m->hparams;
    const size_t Hk = h.ssm_n_group, vpk = h.ssm_dt_rank / Hk;
    void * tmp = nullptr;
    size_t cap = 0;
    bool ok = true;
    for (size_t l = 0; l < L.size() && ok; l++)
    {
        const qml_runner_layer_t & d = L[l];
        if (!d.rec)
            continue;
        const size_t nb1 = d.ssm_alpha.nb1, run = vpk * nb1, all = 2 * Hk * run;
        if (all > cap)
        {
            cudaFree(tmp);
            cap = cudaMalloc(&tmp, all) == cudaSuccess ? all : 0;
        }
        char * w = QML_CAST(char *, QML_CONST_CAST(void *, d.ssm_alpha.data));
        ok = cap && cudaMemcpy(tmp, w, all, cudaMemcpyDeviceToDevice) == cudaSuccess &&
             cudaMemcpy2D(w, run, QML_PTR_CAST(char *, tmp) + run, 2 * run, run, Hk, cudaMemcpyDeviceToDevice) == cudaSuccess &&
             cudaMemcpy2D(w + Hk * run, run, tmp, 2 * run, run, Hk, cudaMemcpyDeviceToDevice) == cudaSuccess;
    }
    cudaFree(tmp);
    if (!ok)
        cudaGetLastError();
    return ok;
}

//------------------------------------------------------------
//Func : regroup_gate_up
//Gemma 4's experts' gate | up matrix of each layer ([n_expert][2 F] rows: an expert's F gate rows, then its F up rows)
//regrouped in place in the arena into every gate row then every up row, the separate gate and up expert matrices the expert
//paths read (layer handles set by runner_open)
//  in: x — executor (weights loaded); layers — the layers with such a matrix
// out: true when every matrix is regrouped
//------------------------------------------------------------
bool regroup_gate_up(qml_exec * x, const std::vector<uint32_t> & layers)
{
    void * tmp = nullptr;
    size_t cap = 0;
    bool ok = true;
    for (size_t i = 0; i < layers.size() && ok; i++)
    {
        const qml_runner_w_t gu = runner_w(x, QML_ROLE_FFN_GATE_UP_EXPS, QML_CAST(int32_t, layers[i]));
        const size_t run = QML_CAST(size_t, gu.ne1) / 2 * gu.nb1, all = 2 * run * gu.ne2;
        if (all > cap)
        {
            cudaFree(tmp);
            cap = cudaMalloc(&tmp, all) == cudaSuccess ? all : 0;
        }
        char * w = QML_CAST(char *, QML_CONST_CAST(void *, gu.data));
        ok = cap && cudaMemcpy(tmp, w, all, cudaMemcpyDeviceToDevice) == cudaSuccess &&
             cudaMemcpy2D(w, run, tmp, 2 * run, run, gu.ne2, cudaMemcpyDeviceToDevice) == cudaSuccess &&
             cudaMemcpy2D(w + run * gu.ne2, run, QML_PTR_CAST(char *, tmp) + run, 2 * run, run, gu.ne2, cudaMemcpyDeviceToDevice) == cudaSuccess;
    }
    cudaFree(tmp);
    if (!ok)
        cudaGetLastError();
    return ok;
}

//------------------------------------------------------------
//Func : kv_b_takes
//  in: type — attn_kv_b's tensor type
// out: true when the split reads it (the types head_mv reads, so v_b stays a view of its rows)
//------------------------------------------------------------
bool kv_b_takes(int type)
{
    return type == QML_TENSOR_T_F32 || type == QML_TENSOR_T_F16 || type == QML_TENSOR_T_BF16 || type == QML_TENSOR_T_Q8_0;
}

//------------------------------------------------------------
//Func : kv_b_row
//one row of attn_kv_b decoded to floats
//  in: type (kv_b_takes); row — its bytes; n — values; out (out)
// out: none
//------------------------------------------------------------
void kv_b_row(int type, const uint8_t * row, uint32_t n, float * out)
{
    for (uint32_t c = 0; c < n; c++)
    {
        if (type == QML_TENSOR_T_F32)
            memcpy(&out[c], row + 4 * c, 4);
        else if (type == QML_TENSOR_T_F16)
            out[c] = __half2float((QML_CAST(const __half *, QML_CAST(const void *, row)))[c]);
        else if (type == QML_TENSOR_T_BF16)
        {
            const uint32_t u = QML_CAST(uint32_t, (QML_CAST(const uint16_t *, QML_CAST(const void *, row)))[c]) << 16;
            memcpy(&out[c], &u, 4);
        }
        else                                                   // Q8_0: blocks of an F16 scale and 32 int8 values
        {
            const uint8_t * b = row + (c / 32) * 34;
            out[c] = __half2float(*QML_CAST(const __half *, QML_CAST(const void *, b))) * QML_CAST(float, QML_CAST(int8_t, b[2 + c % 32]));
        }
    }
}

//------------------------------------------------------------
//Func : split_kv_b
//k_b of the layers whose GGUF has attn_kv_b ([H][nope + dv][lat]): each head's K rows transposed into [H][lat][nope] of
//runner_kb, as llama.cpp's convert writes attn_k_b (F32 and BF16 kept, other types as F16); v_b reads the V rows in place
//  in: x — executor (weights loaded); L — the decode layers (wk_b set by runner_open); layers — the layers to fill
// out: true when every k_b is written
//------------------------------------------------------------
bool split_kv_b(qml_exec * x, const std::vector<qml_runner_layer_t> & L, const std::vector<uint32_t> & layers)
{
    std::vector<uint8_t> src, dst;
    std::vector<float> row;
    for (uint32_t l : layers)
    {
        const qml_runner_w_t kvb = runner_w(x, QML_ROLE_ATTN_KV_B, QML_CAST(int32_t, l)), & kb = L[l].wk_b;
        const uint32_t H = kb.ne2, lat = kb.ne1, nope = kb.ne0, rows = kvb.ne1 / H;   // rows per head: nope + dv
        src.resize(QML_CAST(size_t, kvb.nb1) * kvb.ne1);
        dst.resize(QML_CAST(size_t, kb.nb2) * H);
        row.resize(lat);
        if (cudaMemcpy(src.data(), kvb.data, src.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            return cudaGetLastError(), false;
        for (uint32_t hd = 0; hd < H; hd++)
            for (uint32_t j = 0; j < nope; j++)
            {
                kv_b_row(kvb.type, src.data() + QML_CAST(size_t, hd * rows + j) * kvb.nb1, lat, row.data());
                for (uint32_t c = 0; c < lat; c++)
                {
                    uint8_t * o = dst.data() + QML_CAST(size_t, hd) * kb.nb2 + QML_CAST(size_t, c) * kb.nb1;
                    if (kb.type == QML_TENSOR_T_F32)
                        memcpy(o + 4 * j, &row[c], 4);
                    else if (kb.type == QML_TENSOR_T_BF16)
                    {
                        uint32_t u;
                        memcpy(&u, &row[c], 4);
                        (QML_CAST(uint16_t *, QML_CAST(void *, o)))[j] = QML_CAST(uint16_t, u >> 16);   // exact: the value came from BF16
                    }
                    else
                        (QML_CAST(__half *, QML_CAST(void *, o)))[j] = __float2half(row[c]);
                }
            }
        if (cudaMemcpy(QML_CONST_CAST(void *, kb.data), dst.data(), dst.size(), cudaMemcpyHostToDevice) != cudaSuccess)
            return cudaGetLastError(), false;
    }
    return true;
}

//------------------------------------------------------------
//Func : expert_role
//  in: r — a tensor role
// out: true for the expert tensors of a MoE layer (gate, up, down, gate | up), the ones --expert-host keeps in host memory
//------------------------------------------------------------
bool expert_role(int r)
{
    return r == QML_ROLE_FFN_GATE_EXPS || r == QML_ROLE_FFN_UP_EXPS || r == QML_ROLE_FFN_DOWN_EXPS || r == QML_ROLE_FFN_GATE_UP_EXPS;
}

//------------------------------------------------------------
//Func : f16_value
//  in: h — IEEE half bits
// out: its value
//------------------------------------------------------------
float f16_value(uint16_t h)
{
    const uint32_t sg = QML_CAST(uint32_t, h & 0x8000u) << 16, ex = (h >> 10) & 31u, mt = h & 1023u;
    uint32_t b;
    if (ex == 31)
        b = sg | 0x7F800000u | (mt << 13);
    else if (ex)
        b = sg | ((ex + 112u) << 23) | (mt << 13);
    else if (!mt)
        b = sg;
    else
    {
        int e = 113;
        uint32_t m = mt;
        while (!(m & 1024u))
            m <<= 1, e--;
        b = sg | (QML_CAST(uint32_t, e) << 23) | ((m & 1023u) << 13);
    }
    float f;
    memcpy(&f, &b, 4);
    return f;
}

//------------------------------------------------------------
//Func : row_bytes_of
//  in: type — QML_TENSOR_T_* of a block format qml_tensor_dequant_block takes; n — values of a row
// out: bytes of the row (0: another type, or not whole blocks)
//------------------------------------------------------------
uint64_t row_bytes_of(int type, int64_t n)
{
    uint32_t bb = 0, bv = 0;
    if (!qml_tensor_dequant_block(type, &bb, &bv) || !bv || n % bv)
        return 0;
    return QML_CAST(uint64_t, n) / bv * bb;
}

//------------------------------------------------------------
//Func : wconv_plan
//the weights of a gated multi-stream residual model the runner reads in other types than the file's (GGUF qwen4exp): the
//sites' down / up / inject weights, the final read's and the n-gram embedding's key / value in a block format go to bf16
//(the runner's checks: bf16 or f32; on compute capability 8.x and 11.x the hyper-connections' Q8_0 weights to QML_TENSOR_T_Q8_0R rows), the n-gram conv in f16 to f32, and an indexer's K rows kept apart (QML_ROLE_IDX_K)
//join its Q rows (QML_ROLE_IDX_QK). An MTP layer's F16 / BF16 experts beside quantized ones in the stack (Qwen4-35B-A3B-NVFP4) go
//to Q8_0: the runner takes float experts only when every layer has them (float_exps), and this layer only proposes tokens, so
//the answers stay the stack's. Their file bytes go to the host arena (wconv_run converts them after the load)
//  in: x; mb — model; per (out) — per model tensor: 0, or 1 + its index in x->wconv
// out: none (x->wconv)
//------------------------------------------------------------
void wconv_plan(qml_exec * x, const qml_model_base_t * mb, std::vector<uint32_t> & per)
{
    per.assign(mb->n_tensors, 0);
    x->wconv.clear();
    if (!x->spec || x->spec->mhc != QML_SPEC_MHC_GATED)
        return;
    // devices whose set says mhc_q8r (sm89 kind, Jetson AGX Thor): the hyper-connections' Q8_0 weights as QML_TENSOR_T_Q8_0R rows, which the
    // route reads as the bf16 values the conversion would give (half the bytes: RTX 4090 Qwen4 Q8_0 site 6.85 + 6.55 -> 5.20 +
    // 5.14 us; 328 MB less device memory)
    const qml_device_ops_t * ops = qml_device_ops(QML_CAST(int, x->be->device_index));
    const bool q8r = ops && ops->mhc_q8r;                    // the device's value (RTX 4090, RTX A6000, Jetson AGX Orin and Thor)
    // a site's down, up and inject weights are read as one type (qml_tensor_mhc_t.w_type): Q8_0R only when all of them are Q8_0,
    // else bf16 for the whole site (unsloth Qwen4 UD-IQ4_XS: up in Q6_K beside down | inject in Q8_0)
    auto hc_site = [](qml_tensor_role_t r) -> int
    {
        switch (r)
        {
        case QML_ROLE_MHC_ATTN_DOWN: case QML_ROLE_MHC_ATTN_UP: case QML_ROLE_MHC_ATTN_INJ: return 1;
        case QML_ROLE_MHC_FFN_DOWN: case QML_ROLE_MHC_FFN_UP: case QML_ROLE_MHC_FFN_INJ: return 2;
        case QML_ROLE_MHC_OUT_DOWN: case QML_ROLE_MHC_OUT_UP: return 3;
        default: return 0;
        }
    };
    auto site_q8 = [&](const qml_tensor_desc_t & d, int site)
    {
        for (uint32_t j = 0; j < mb->n_tensors; j++)
        {
            const qml_tensor_desc_t & o = mb->tensors[j];
            if (o.layer == d.layer && hc_site(QML_CAST(qml_tensor_role_t, o.role)) == site &&
                (qml_gguf_dtype_to_ggml(QML_CAST(qml_dtype_t, o.dtype)) != QML_TENSOR_T_Q8_0 || o.ne[0] % 256))
                return false;
        }
        return true;
    };
    const auto float_type = [](const qml_tensor_desc_t & d) { return d.dtype == QML_DTYPE_F16 || d.dtype == QML_DTYPE_BF16; };
    bool quant_exps = false;                                 // the stack has quantized experts
    for (uint32_t i = 0; i < mb->n_tensors && x->mtp && !quant_exps; i++)
        quant_exps = expert_role(mb->tensors[i].role) && mb->tensors[i].layer >= 0 &&
                     QML_CAST(uint32_t, mb->tensors[i].layer) < mb->hparams.n_layer && !float_type(mb->tensors[i]);
    for (uint32_t i = 0; i < mb->n_tensors; i++)
    {
        const qml_tensor_desc_t & d = mb->tensors[i];
        const int gt = qml_gguf_dtype_to_ggml(QML_CAST(qml_dtype_t, d.dtype));
        const qml_tensor_role_t r = QML_CAST(qml_tensor_role_t, d.role);
        qml_exec::wconv_t c;
        c.i = i;
        const int hc = hc_site(r);
        if (hc && q8r && site_q8(d, hc))
            c.kind = 5;
        else if ((hc || r == QML_ROLE_PLE_KEY || r == QML_ROLE_PLE_VALUE) && gt >= 0 && qml_tensor_dequant_block(gt, nullptr, nullptr))
            c.kind = 1;
        else if (r == QML_ROLE_PLE_CONV && (d.dtype == QML_DTYPE_F16 || d.dtype == QML_DTYPE_BF16))
            c.kind = 2;
        else if ((r == QML_ROLE_MTP_FC_EMBD || r == QML_ROLE_MTP_FC_HIDDEN) && gt >= 0 && d.n_dims == 2 && d.ne[1] > 0 && row_bytes_of(gt, d.ne[0]) &&
                 d.n_bytes / QML_CAST(uint64_t, d.ne[1]) > row_bytes_of(gt, d.ne[0]))
            c.kind = 4;                                       // a column view of a wider matrix (GGUF qwen4exp eh_proj): its rows packed
        else if (quant_exps && expert_role(d.role) && d.layer >= 0 && QML_CAST(uint32_t, d.layer) >= mb->hparams.n_layer && float_type(d) &&
                 d.ne[0] % 256 == 0)
            c.kind = 6;
        else if (r == QML_ROLE_IDX_QK)
            for (uint32_t j = 0; j < mb->n_tensors && !c.kind; j++)
                if (mb->tensors[j].role == QML_ROLE_IDX_K && mb->tensors[j].layer == d.layer && mb->tensors[j].dtype == d.dtype &&
                    mb->tensors[j].ne[0] == d.ne[0])
                    c.kind = 3, c.j = j;
        if (c.kind)
        {
            x->wconv.push_back(c);
            per[i] = QML_CAST(uint32_t, x->wconv.size());
        }
    }
    for (const qml_exec::wconv_t & c : x->wconv)
        if (c.kind == 3)
            per[c.j] = per[c.i];                              // the K rows' bytes to the host arena too
}

//------------------------------------------------------------
//Func : wconv_run
//the copies wconv_plan planned, from the loaded file bytes in the host arena into their device copies (x->wh)
//  in: x — executor (weights loaded); tdev — per model tensor its GPU (--gpus)
// out: true when every copy is made (device 0 current again with --gpus)
//------------------------------------------------------------
bool wconv_run(qml_exec * x, const std::vector<uint8_t> & tdev)
{
    const qml_model_base_t * mb = x->m;
    for (const qml_exec::wconv_t & c : x->wconv)
    {
        const qml_tensor_desc_t & d = mb->tensors[c.i];
        const qml_runner_w_t & w = x->wh[c.i];
        const uint64_t rows = QML_CAST(uint64_t, d.ne[1]) * QML_CAST(uint64_t, std::max<int64_t>(d.ne[2], 1));
        bool ok = x->n_gpus <= 1 || cudaSetDevice(QML_CAST(int, tdev[c.i])) == cudaSuccess;
        if (!ok)
            return false;
        if (c.kind == 1)
            ok = qml_tensor_dequant_bf16(qml_gguf_dtype_to_ggml(QML_CAST(qml_dtype_t, d.dtype)), c.src, d.n_bytes / rows, rows, w.ne0,
                                         QML_CONST_CAST(void *, w.data), nullptr) == QML_TENSOR_OK;
        else if (c.kind == 2)
        {
            const uint64_t n = QML_CAST(uint64_t, w.ne0) * rows;
            std::vector<float> f(n);
            for (uint64_t k = 0; k < n; k++)
            {
                const uint16_t h = QML_PTR_CAST(const uint16_t *, c.src)[k];
                const uint32_t b = QML_CAST(uint32_t, h) << 16;    // a bf16 value is the upper half of its fp32
                if (d.dtype == QML_DTYPE_BF16)
                    memcpy(&f[k], &b, 4);
                else
                    f[k] = f16_value(h);
            }
            ok = cudaMemcpy(QML_CONST_CAST(void *, w.data), f.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        else if (c.kind == 5)
        {
            // each row's 34-byte blocks: the 32 int8 values to the row's front, the f16 scale after the row's K values
            const uint64_t K = QML_CAST(uint64_t, w.ne0), rb = K / 32 * 34, sb = d.n_bytes / rows;
            std::vector<uint8_t> o(rb * rows);
            const uint8_t * s = QML_PTR_CAST(const uint8_t *, c.src);
            for (uint64_t r = 0; r < rows; r++)
                for (uint64_t b = 0; b < K / 32; b++)
                {
                    memcpy(&o[r * rb + b * 32], s + r * sb + b * 34 + 2, 32);
                    memcpy(&o[r * rb + K + b * 2], s + r * sb + b * 34, 2);
                }
            ok = cudaMemcpy(QML_CONST_CAST(void *, w.data), o.data(), o.size(), cudaMemcpyHostToDevice) == cudaSuccess;
        }
        else if (c.kind == 6)
        {
            // Q8_0R rows made on the GPU in the copy's own memory (the same bytes a row), then each row as 34-byte blocks
            const uint64_t K = QML_CAST(uint64_t, w.ne0), rb = K / 32 * 34;
            std::vector<uint8_t> s(rb * rows), o(rb * rows);
            ok = qml_tensor_quant_weight(d.dtype == QML_DTYPE_F16 ? QML_TENSOR_T_F16 : QML_TENSOR_T_BF16, c.src, d.n_bytes / rows, rows, w.ne0,
                                         QML_TENSOR_T_Q8_0R, QML_CONST_CAST(void *, w.data), rb, nullptr) == QML_TENSOR_OK &&
                 cudaMemcpy(s.data(), w.data, s.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
            for (uint64_t r = 0; r < rows && ok; r++)
                for (uint64_t b = 0; b < K / 32; b++)
                {
                    memcpy(&o[r * rb + b * 34 + 2], &s[r * rb + b * 32], 32);
                    memcpy(&o[r * rb + b * 34], &s[r * rb + K + b * 2], 2);
                }
            ok = ok && cudaMemcpy(QML_CONST_CAST(void *, w.data), o.data(), o.size(), cudaMemcpyHostToDevice) == cudaSuccess;
        }
        else if (c.kind == 4)
        {
            const uint64_t sb = d.n_bytes / rows;            // the view's row stride in the file
            ok = cudaMemcpy2D(QML_CONST_CAST(void *, w.data), w.nb1, c.src, sb, w.nb1, rows, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        else if (c.kind == 3)
            ok = cudaMemcpy(QML_CONST_CAST(void *, w.data), c.src, d.n_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(QML_PTR_CAST(char *, QML_CONST_CAST(void *, w.data)) + d.n_bytes, c.src2, mb->tensors[c.j].n_bytes,
                            cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok)
            return false;
    }
    for (uint32_t g = 1; g < x->n_gpus; g++)
        if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
            return false;
    return (x->n_gpus <= 1 || cudaSetDevice(0) == cudaSuccess) && cudaDeviceSynchronize() == cudaSuccess;
}

//------------------------------------------------------------
//Func : host_limit
//the host memory this process may use: the container's limit (cgroup v2 memory.max, v1 memory.limit_in_bytes), else the
//machine's memory (MemTotal)
//  in: none
// out: bytes (0: unknown)
//------------------------------------------------------------
uint64_t host_limit()
{
    uint64_t lim = 0;
    for (const char * f : { "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes" })
        if (FILE * fp = fopen(f, "r"))
        {
            unsigned long long v = 0;
            if (fscanf(fp, "%llu", &v) == 1 && v > 0 && v < (1ull << 60))
                lim = QML_CAST(uint64_t, v);
            fclose(fp);
            if (lim)
                return lim;
        }
    if (FILE * fp = fopen("/proc/meminfo", "r"))
    {
        unsigned long long kb = 0;
        if (fscanf(fp, "MemTotal: %llu kB", &kb) == 1)
            lim = QML_CAST(uint64_t, kb) * 1024;
        fclose(fp);
    }
    return lim;
}

//------------------------------------------------------------
//Func : host_budget
//--expert-host hybrid: the host memory this process takes for experts and n-gram tables: the smaller of host_limit and the
//memory available now (MemAvailable: what the other processes of the machine leave), less min(48 GiB, a quarter of the
//machine's memory) for them to grow and for this process's other memory
//  in: none
// out: bytes (0: unknown)
//------------------------------------------------------------
uint64_t host_budget()
{
    uint64_t lim = host_limit(), total = 0, avail = 0;
    if (FILE * fp = fopen("/proc/meminfo", "r"))
    {
        char line[256];
        unsigned long long kb = 0;
        while (fgets(line, sizeof line, fp))
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1)
                total = QML_CAST(uint64_t, kb) * 1024;
            else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
                avail = QML_CAST(uint64_t, kb) * 1024;
        fclose(fp);
    }
    if (avail && (!lim || avail < lim))
        lim = avail;
    const uint64_t keep = std::min<uint64_t>(48ull << 30, total / 4);
    const uint64_t b = lim > keep ? lim - keep : 0;
    qml_log(QML_LOG_INFO, "exec", "--expert-host hybrid: host memory budget %.2f GB (limit %.2f GB, available %.2f GB, %.2f GB kept for the rest)",
            QML_CAST(double, b) / 1e9, QML_CAST(double, host_limit()) / 1e9, QML_CAST(double, avail) / 1e9, QML_CAST(double, keep) / 1e9);
    return b;
}

//------------------------------------------------------------
//Func : expert_tiers
//--expert-host when the experts do not all fit in host memory (as expert_resident), one GPU, no CPU workers or lendable
//slots, and every MoE layer's experts of one size per kind (gate, up, down; no joined gate | up, no conversion): GPU / RAM
//tiers instead of layers kept on the GPU — the host arena holds RAM slots for the experts (what host memory takes; the
//runner's device cache takes the rest, each expert in one of the two: qml_runner_model_t.expert_ram_slots). Otherwise
//nothing (expert_resident decides)
//  in: x; mb — model; conv — wconv_plan's marks; host_other — host arena bytes of the other tensors (ple_host)
// out: none (x->expert_ram_slots, xt_nb2; 0 slots: not used)
//------------------------------------------------------------
void expert_tiers(qml_exec * x, const qml_model_base_t * mb, const std::vector<uint32_t> & conv, uint64_t host_other)
{
    constexpr uint64_t k_host_margin = 48ull << 30;         // as expert_resident
    x->expert_ram_slots = 0;
    if (!x->expert_host || x->n_gpus > 1 || x->expert_cpu || x->expert_peer || x->expert_lend_bytes || x->expert_lend_pass)
        return;
    uint64_t all = 0, nb2[3] = {}, n_exp = 0;
    for (uint32_t i = 0; i < mb->n_tensors; i++)
    {
        const qml_tensor_desc_t & d = mb->tensors[i];
        if (!expert_role(d.role) || d.layer < 0)
            continue;
        const int k = d.role == QML_ROLE_FFN_GATE_EXPS ? 0 : d.role == QML_ROLE_FFN_UP_EXPS ? 1 : d.role == QML_ROLE_FFN_DOWN_EXPS ? 2 : -1;
        const uint64_t ne2 = d.n_dims > 2 ? QML_CAST(uint64_t, d.ne[2]) : 1;
        if (k < 0 || conv[i] || d.xform || !ne2 || d.n_bytes % ne2 || (nb2[k] && nb2[k] != d.n_bytes / ne2))
            return;                                        // joined gate | up, a conversion, a transform or another size
        nb2[k] = d.n_bytes / ne2, n_exp = std::max(n_exp, ne2);
        all += (d.n_bytes + 255) / 256 * 256;
    }
    // --expert-host hybrid: the budget (host_budget, its margin taken)
    const uint64_t lim = x->host_budget ? x->host_budget : host_limit();
    const uint64_t margin = x->host_budget ? 0 : std::min<uint64_t>(k_host_margin, lim / 4), room = lim > margin ? lim - margin : 0;
    const uint64_t per = nb2[0] + nb2[1] + nb2[2];
    if (!lim || all <= room || !per || nb2[1] % 16 || nb2[2] % 16 || nb2[0] % 16 || room <= host_other + 3 * 256)
        return;
    x->expert_ram_slots = QML_CAST(uint32_t, (room - host_other - 3 * 256) / per);
    for (int k = 0; k < 3; k++)
        x->xt_nb2[k] = nb2[k];
    qml_log(QML_LOG_INFO, "exec", "--expert-host: %.2f GB of experts, host memory limit %.2f GB: GPU / RAM tiers, %u RAM slots (%.2f GB, %.2f MB an expert)",
            all / 1e9, lim / 1e9, x->expert_ram_slots, QML_CAST(double, x->expert_ram_slots) * per / 1e9, per / 1e6);
}

//------------------------------------------------------------
//Func : expert_put_all
//GPU / RAM tiers: every expert of the MoE layers from the model file's mapping into the runner (qml_runner_expert_put),
//expert by expert across the layers (the device slots, filled first, take about as many of each layer)
//  in: x; mb
// out: NULL, or why not
//------------------------------------------------------------
const char * expert_put_all(qml_exec * x, const qml_model_base_t * mb)
{
    const uint32_t nl = QML_CAST(uint32_t, x->L.size());
    std::vector<const uint8_t *> src(QML_CAST(size_t, nl) * 3, nullptr);
    uint32_t n_exp = 0;
    for (uint32_t i = 0; i < mb->n_tensors; i++)
    {
        const qml_tensor_desc_t & d = mb->tensors[i];
        const int k = d.role == QML_ROLE_FFN_GATE_EXPS ? 0 : d.role == QML_ROLE_FFN_UP_EXPS ? 1 : d.role == QML_ROLE_FFN_DOWN_EXPS ? 2 : -1;
        if (k < 0 || d.layer < 0 || QML_CAST(uint32_t, d.layer) >= nl)
            continue;
        uint64_t b = 0;
        const void * p = mb->ops->map_tensor ? mb->ops->map_tensor(QML_CONST_CAST(qml_model_base_t *, mb), i, &b) : nullptr;
        if (!p)
            return "--expert-host GPU / RAM tiers: the model file's experts are not mapped";
        src[QML_CAST(size_t, d.layer) * 3 + k] = QML_PTR_CAST(const uint8_t *, p);
        n_exp = std::max<uint32_t>(n_exp, d.n_dims > 2 ? QML_CAST(uint32_t, d.ne[2]) : 1);
    }
    const int64_t t0 = now_us();
    uint64_t n = 0;
    for (uint32_t e = 0; e < n_exp; e++)
        for (uint32_t l = 0; l < nl; l++)
        {
            const uint8_t * const * s = src.data() + QML_CAST(size_t, l) * 3;
            if (!s[1] || !s[2])
                continue;
            if (qml_runner_expert_put(x->dec, l, e, s[0] ? s[0] + e * x->xt_nb2[0] : nullptr, s[1] + e * x->xt_nb2[1], s[2] + e * x->xt_nb2[2]) != QML_OK)
                return "--expert-host GPU / RAM tiers: the experts do not fit the device slots and the RAM slots";
            n++;
        }
    qml_log(QML_LOG_INFO, "exec", "--expert-host GPU / RAM tiers: %llu experts placed in %.1f s", QML_CAST(unsigned long long, n), (now_us() - t0) / 1e6);
    // --expert-host hybrid: the mapping's pages of the placed experts let go (they were read once; without it 16 GB of them
    // stayed in this process's memory, RTX 4090 Qwen4 Q8_0 with a 28.6 GB budget)
    if (x->host_budget)
    {
        const uintptr_t pg = QML_CAST(uintptr_t, sysconf(_SC_PAGESIZE));
        for (uint32_t i = 0; i < mb->n_tensors; i++)
        {
            const qml_tensor_desc_t & d = mb->tensors[i];
            if (!expert_role(d.role) || d.layer < 0 || QML_CAST(uint32_t, d.layer) >= nl)
                continue;
            uint64_t b = 0;
            const uintptr_t a = QML_PTR_CAST(uintptr_t, mb->ops->map_tensor(QML_CONST_CAST(qml_model_base_t *, mb), i, &b));
            const uintptr_t a0 = (a + pg - 1) & ~(pg - 1), a1 = (a + d.n_bytes) & ~(pg - 1);
            if (a && a1 > a0)
                madvise(QML_PTR_CAST(void *, a0), a1 - a0, MADV_DONTNEED);
        }
    }
    return nullptr;
}

//------------------------------------------------------------
//Func : dense_q8_plan
//QML_IMAGE_DTYPE=q8_0 (qml_serve --image-dtype q8_0) on a weight image whose matrices are BF16 (a converted model directory,
//or an image made without it): the dense matrices the Amazon Ergo runner reads by qml_tensor_matvec with fp32 rows (Q, K, V,
//attention output, the MLPs' up and down, the output layer; K 4,096 or 8,192), and Mistral 5's (those, the gated delta product's
//output gate and projection, the latent MoE's projections; K a multiple of 32 up to 24,576) as QML_TENSOR_T_Q8_0R with the values of
//Q8_0 (qml_tensor_quant_weight, after the load from a BF16 copy on their GPU): half the bytes read a token and half the
//device memory, which the expert cache takes. Only where every GPU has compute capability 10 or 9 (matvec_q8r_k). Not the
//answers of the BF16 weights
//  in: x; mb — model; q8 (out) — per model tensor, 1: converted
// out: none
//------------------------------------------------------------
void dense_q8_plan(qml_exec * x, const qml_model_base_t * mb, std::vector<uint8_t> & q8)
{
    q8.assign(mb->n_tensors, 0);
    const char * dt = qml_env_get(QML_ENV_IMAGE_DTYPE);
    const bool wide = x->spec && x->spec->layer == QML_SPEC_LAYER_WIDE;
    if (!dt || strcmp(dt, "q8_0"))
        return;
    if (!x->spec || (x->spec->layer != QML_SPEC_LAYER_ERGO && !wide))
    {
        qml_log(QML_LOG_WARN, "exec", "--image-dtype q8_0: the dense matrices stay BF16 (Amazon Ergo and Mistral 5 only)");
        return;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    for (uint32_t g = 0; g < std::max<uint32_t>(x->n_gpus, 1); g++)
    {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, QML_CAST(int, g) + (x->n_gpus > 1 ? 0 : dev)) != cudaSuccess || (major != 10 && major != 9))
        {
            cudaGetLastError();
            qml_log(QML_LOG_WARN, "exec", "--image-dtype q8_0: the dense matrices stay BF16 (the Q8_0 rows' kernel runs on compute capability 10 and 9 only)");
            return;
        }
    }
    uint32_t n = 0;
    uint64_t from = 0, to = 0;
    for (uint32_t i = 0; i < mb->n_tensors; i++)
    {
        const qml_tensor_desc_t & d = mb->tensors[i];
        const int r = d.role;
        const bool dense = r == QML_ROLE_ATTN_Q || r == QML_ROLE_ATTN_K || r == QML_ROLE_ATTN_V || r == QML_ROLE_ATTN_OUT || r == QML_ROLE_FFN_UP ||
                           r == QML_ROLE_FFN_DOWN || r == QML_ROLE_FFN_UP_SHEXP || r == QML_ROLE_FFN_DOWN_SHEXP || r == QML_ROLE_OUTPUT ||
                           (wide && (r == QML_ROLE_ATTN_GATE || r == QML_ROLE_SSM_OUT || r == QML_ROLE_LATENT_DOWN || r == QML_ROLE_LATENT_UP ||
                                     r == QML_ROLE_SSM_ALPHA || r == QML_ROLE_SSM_BETA || r == QML_ROLE_MTP_FC_HIDDEN));
        const bool k_ok = wide ? d.ne[0] > 0 && d.ne[0] % 32 == 0 && d.ne[0] <= 24576 : d.ne[0] == 4096 || d.ne[0] == 8192;
        // Mistral 5 also from Q8_0 blocks (the image the safetensors loader makes with QML_IMAGE_DTYPE=q8_0): moved, the same values
        const bool q8_src = wide && d.dtype == QML_DTYPE_Q8_0;
        if (!dense || (d.dtype != QML_DTYPE_BF16 && !q8_src) || d.n_dims != 2 || !k_ok || d.ne[1] <= 0 ||
            d.n_bytes != (q8_src ? QML_CAST(uint64_t, d.ne[0]) / 32 * 34 : QML_CAST(uint64_t, d.ne[0]) * 2) * QML_CAST(uint64_t, d.ne[1]))
            continue;
        q8[i] = 1, n++, from += d.n_bytes, to += QML_CAST(uint64_t, d.ne[0]) / 32 * 34 * QML_CAST(uint64_t, d.ne[1]);
    }
    if (n)
        qml_log(QML_LOG_INFO, "exec", "--image-dtype q8_0: %u dense matrices to Q8_0 rows at load (%.2f -> %.2f GB)", n, from / 1e9, to / 1e9);
    else
        qml_log(QML_LOG_WARN, "exec", "--image-dtype q8_0: no dense matrix taken (BF16 2-D matrices of the listed roles only, Mistral 5 Q8_0 too)");
}

//------------------------------------------------------------
//Func : dense_q8_bytes
//the device bytes of a model tensor as the arena holds it (dense_q8_plan's Q8_0 rows, else the file's)
//  in: d — tensor; q8 — dense_q8_plan's mark of it
// out: bytes
//------------------------------------------------------------
uint64_t dense_q8_bytes(const qml_tensor_desc_t & d, uint8_t q8)
{
    return q8 ? QML_CAST(uint64_t, d.ne[0]) / 32 * 34 * QML_CAST(uint64_t, d.ne[1]) : d.n_bytes;
}

//------------------------------------------------------------
//Func : dense_q8_run
//dense_q8_plan's matrices: the loaded BF16 rows (in their GPU's stage) to the arena's Q8_0 rows (x->wh)
//  in: x — executor (weights loaded); q8 — dense_q8_plan's marks; src — per tensor its BF16 rows; tdev — per tensor its GPU
// out: true when every matrix is made
//------------------------------------------------------------
bool dense_q8_run(qml_exec * x, const std::vector<uint8_t> & q8, const std::vector<void *> & src, const std::vector<uint8_t> & tdev)
{
    bool ok = true;
    for (size_t i = 0; i < q8.size() && ok; i++)
        if (q8[i])
        {
            const qml_runner_w_t & w = x->wh[i];
            const bool q8_src = x->m->tensors[i].dtype == QML_DTYPE_Q8_0;    // (dense_q8_plan: Mistral 5's Q8_0 image)
            ok = (x->n_gpus <= 1 || cudaSetDevice(QML_CAST(int, tdev[i])) == cudaSuccess) &&
                 qml_tensor_quant_weight(q8_src ? QML_TENSOR_T_Q8_0 : QML_TENSOR_T_BF16, src[i], q8_src ? QML_CAST(size_t, w.ne0) / 32 * 34 : QML_CAST(size_t, w.ne0) * 2,
                                         w.ne1, w.ne0, QML_TENSOR_T_Q8_0R, QML_CONST_CAST(void *, w.data), w.nb1, nullptr) == QML_TENSOR_OK;
        }
    for (uint32_t g = 0; g < std::max<uint32_t>(x->n_gpus, 1); g++)
        ok = (x->n_gpus <= 1 || cudaSetDevice(QML_CAST(int, g)) == cudaSuccess) && cudaDeviceSynchronize() == cudaSuccess && ok;
    if (x->n_gpus > 1)
        cudaSetDevice(0);
    return ok;
}

//------------------------------------------------------------
//Func : expert_resident
//--expert-host when the experts do not all fit in host memory (host_limit less k_host_margin, at most a quarter of it): the experts of some layers stay
//on their GPU (no host copy, no cache entries), the rest in the host arena as before. Each GPU's from its first expert layer,
//until the host part fits; with --gpus the next one on the GPU with the most memory left for its cache per cached layer
//(one GPU: in order). Experts that fit: nothing changes
//  in: x; mb — model; resident (out) — per layer, 1: its experts on the GPU; host_other — with --expert-host hybrid, the
//      n-gram tables' host bytes; q8 — dense_q8_plan's marks
// out: NULL, or why not
//------------------------------------------------------------
const char * expert_resident(qml_exec * x, const qml_model_base_t * mb, std::vector<uint8_t> & resident, uint64_t host_other, const std::vector<uint8_t> & q8)
{
    constexpr uint64_t k_host_margin = 48ull << 30;         // the process, the loader's buffers, the page cache it reads through
    const uint32_t n_layer = QML_CAST(uint32_t, resident.size());
    std::vector<uint64_t> bytes(n_layer, 0);
    uint64_t all = 0;
    for (uint32_t i = 0; i < mb->n_tensors; i++)
    {
        const qml_tensor_desc_t & d = mb->tensors[i];
        if (expert_role(d.role) && d.layer >= 0 && QML_CAST(uint32_t, d.layer) < n_layer)
            bytes[QML_CAST(size_t, d.layer)] += (d.n_bytes + 255) / 256 * 256, all += (d.n_bytes + 255) / 256 * 256;
    }
    // the margin: k_host_margin, at most a quarter of the limit (a 32 GB laptop: 8 GB; with the fixed 48 GiB its 21 GB of
    // experts all stayed on its 8 GB GPU and the expert cache was never made)
    // --expert-host hybrid: the budget (host_budget, its margin taken) less the n-gram tables' host bytes (host_other)
    const uint64_t lim = x->host_budget ? (x->host_budget > host_other ? x->host_budget - host_other : 1) : host_limit();
    const uint64_t margin = x->host_budget ? 0 : std::min<uint64_t>(k_host_margin, lim / 4), room = lim > margin ? lim - margin : 0;
    if (!lim || all <= room)
        return nullptr;
    const uint32_t ng = std::max<uint32_t>(x->n_gpus, 1);
    std::vector<std::vector<uint32_t>> order(ng);            // each GPU's expert layers, first first
    for (uint32_t l = 0; l < n_layer; l++)
        if (bytes[l])
            order[ng > 1 && l < x->layer_dev.size() ? x->layer_dev[l] : 0].push_back(l);
    // --gpus: each next layer goes to the GPU with the most device memory left for its expert cache per layer it still
    // caches (its free memory less its other weights and the layers kept so far): a GPU's cache is shared by its layers, and
    // equal shares cut the copies of the GPU that has the fewer slots a layer (Amazon Ergo, 2 x B200, routing trace: the
    // layers taken in turn left GPU 0 131.7 and GPU 1 100.3 slots a layer, 1.108 GB over PCIe a token; by the share all 9
    // on GPU 0, 104.1 / 117.6, 1.014 GB). One GPU: its layers in order, as before
    std::vector<double> share(ng, 0.0);
    if (ng > 1)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        for (uint32_t g = 0; g < ng; g++)
        {
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(QML_CAST(int, g)) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess)
                share[g] = QML_CAST(double, fr);
            cudaGetLastError();
        }
        cudaSetDevice(dev);
        for (uint32_t i = 0; i < mb->n_tensors; i++)
        {
            const qml_tensor_desc_t & d = mb->tensors[i];
            if (expert_role(d.role))
                continue;
            const uint32_t g = d.layer >= 0 && QML_CAST(uint32_t, d.layer) < n_layer && QML_CAST(uint32_t, d.layer) < x->layer_dev.size()
                                   ? x->layer_dev[QML_CAST(size_t, d.layer)]
                                   : (d.role == QML_ROLE_OUTPUT || d.role == QML_ROLE_OUTPUT_NORM ? ng - 1 : 0);
            share[g] -= QML_CAST(double, (dense_q8_bytes(d, q8[i]) + 255) / 256 * 256);
        }
    }
    std::vector<size_t> next(ng, 0);
    uint64_t kept = 0;
    uint32_t n_kept = 0;
    while (all - kept > room)
    {
        int pick = -1;
        for (uint32_t g = 0; g < ng; g++)
            if (next[g] < order[g].size() &&
                (pick < 0 || share[g] / QML_CAST(double, order[g].size() - next[g]) > share[pick] / QML_CAST(double, order[pick].size() - next[pick])))
                pick = QML_CAST(int, g);
        if (pick < 0)
            return "--expert-host: the experts do not fit in host memory even with every layer's on the GPU";
        const uint32_t l = order[pick][next[pick]++];
        resident[l] = 1, kept += bytes[l], n_kept++, share[pick] -= QML_CAST(double, bytes[l]);
    }
    qml_log(QML_LOG_INFO, "exec", "--expert-host: %.2f GB of experts, host memory limit %.2f GB: the experts of %u layers (%.2f GB) stay on the GPU%s",
            all / 1e9, lim / 1e9, n_kept, kept / 1e9, ng > 1 ? "s" : "");
    return nullptr;
}

//------------------------------------------------------------
//Func : last_role
//  in: role — a model-level tensor's
// out: true — qml_serve --gpus keeps it on the last GPU: the final norm, the output layer, the streams' final read (Mistral 5,
//      the gated multi-stream residual)
//------------------------------------------------------------
bool last_role(int role)
{
    return role == QML_ROLE_OUTPUT || role == QML_ROLE_OUTPUT_NORM || role == QML_ROLE_WIDE_READ || role == QML_ROLE_MHC_OUT_NORM ||
           role == QML_ROLE_MHC_OUT_DOWN || role == QML_ROLE_MHC_OUT_UP;
}

//------------------------------------------------------------
//Func : split_layers
//qml_serve --gpus: the layers split over x->n_gpus GPUs in order so that each GPU holds about the same bytes of weights:
//its layers' tensors (the experts only when they stay on the device: not with --expert-host), the token table on GPU 0, the
//final norm and the output layer on the last. A cut never parts a layer from the layer whose KV it reads (shared KV), and
//each GPU gets one layer at least
//  in: x — executor (model, n_gpus, expert_host)
// out: NULL with x->stage_first and x->layer_dev set, or why the layers cannot be split
//------------------------------------------------------------
const char * split_layers(qml_exec * x)
{
    const qml_model_base_t * mb = x->m;
    const qml_hparams_t & h = mb->hparams;
    const uint32_t N = x->n_gpus, nl = h.n_layer;
    std::vector<uint64_t> lb(nl, 0);
    uint64_t first = 0, last = 0;                         // model-level bytes of GPU 0 and of the last GPU
    for (uint32_t i = 0; i < mb->n_tensors; i++)
    {
        const qml_tensor_desc_t & d = mb->tensors[i];
        if ((x->expert_host && expert_role(d.role)) || ((x->ple_host || x->host_budget) && d.role == QML_ROLE_PLE_TABLE))
            continue;                                     // in host memory (the arena, or the n-gram tables in the model file)
        const uint64_t b = (d.n_bytes + 255) / 256 * 256;
        if (d.layer >= 0 && QML_CAST(uint32_t, d.layer) < nl)
            lb[QML_CAST(size_t, d.layer)] += b;
        else if (d.layer < 0 && !last_role(d.role))
            first += b;
        else
            last += b;
    }
    // a cut before layer b: no layer from b on reads the KV of a layer before b
    std::vector<char> cut(nl + 1, 1);
    uint32_t lo = nl;
    for (uint32_t l = nl; l-- > 0;)
    {
        lo = std::min(lo, qml_hparams_layer_kv_src(&h, l));
        cut[l] = lo >= l ? 1 : 0;
    }
    std::vector<uint64_t> c(nl + 1, first);               // c[l]: the bytes before layer l (with the token table)
    for (uint32_t l = 0; l < nl; l++)
        c[l + 1] = c[l] + lb[l];
    const double total = QML_CAST(double, c[nl] + last);
    x->stage_first.assign(N + 1, nl);
    x->stage_first[0] = 0;
    for (uint32_t g = 1; g < N; g++)
    {
        // the first cut after the previous one where the bytes before it (and half of the next layer) reach g / N of all;
        // without one, the last cut that leaves a layer for each GPU after it
        const double goal = total * g / N;
        uint32_t pick = 0;
        for (uint32_t b = x->stage_first[g - 1] + 1; b + (N - g) <= nl; b++)
            if (cut[b])
            {
                pick = b;
                if (QML_CAST(double, c[b]) + QML_CAST(double, lb[b]) / 2.0 >= goal)
                    break;
            }
        if (!pick)
            return "layers whose KV comes from a layer of another GPU at every cut";
        x->stage_first[g] = pick;
    }
    x->layer_dev.assign(nl, 0);
    for (uint32_t g = 0; g < N; g++)
    {
        for (uint32_t l = x->stage_first[g]; l < x->stage_first[g + 1]; l++)
            x->layer_dev[l] = QML_CAST(uint8_t, g);
        const uint64_t b = c[x->stage_first[g + 1]] - c[x->stage_first[g]] + (g == 0 ? first : 0) + (g == N - 1 ? last : 0);
        qml_log(QML_LOG_INFO, "exec", "--gpus: GPU %u runs layers %u .. %u (%.2f GB of weights on it)", g, x->stage_first[g],
                x->stage_first[g + 1] - 1, QML_CAST(double, b) / 1e9);
    }
    return nullptr;
}

//------------------------------------------------------------
//Func : runner_open
//the model on the runner (decode and prefill of every length: CUDA, dec_kind_why's layers, no sliding window or
//shared KV in the span; recurrent layers with their states in a device buffer of the
//executor): the weights go into one device arena (256-byte aligned, the loader writes there; with x->ple_host the
//n-gram tables go into a pinned host arena the GPU reads), each model tensor
//gets a handle (GGUF type, shape, row strides), the runner is built from them by role. Any failure undoes it
//  in: x — executor (geometry, RoPE mode, KV pool set); reason, reason_len (out) — why not
// out: true when open
//------------------------------------------------------------
bool runner_open(qml_exec * x, char * reason, size_t reason_len)
{
    const qml_model_base_t * mb = x->m;
    const qml_hparams_t & h = mb->hparams;
    if (x->be->kind != QML_BACKEND_CUDA)
    {
        snprintf(reason, reason_len, "a CUDA backend");
        return false;
    }
    for (uint32_t l = 0; l < h.n_layer; l++)              // dec_kind_why reads it (Qwen3.5's M-RoPE)
        x->n_rec += qml_hparams_layer_recurrent(&h, l) != 0;
    const char * why = dec_kind_why(x);
    if (!why && h.n_swa && (!h.swa_ring || x->n_rec))
        why = "sliding window in the span";
    // handles: GGUF type, shape, row strides from the stored bytes; offsets in the arena
    std::vector<uint64_t> off(mb->n_tensors);
    std::vector<char> on_host(mb->n_tensors, 0);
    std::vector<uint32_t> conv;                           // wconv_plan: 1 + the copy of a tensor read in another type or joined
    wconv_plan(x, mb, conv);
    std::vector<uint8_t> q8;                              // dense_q8_plan: 1 for a BF16 matrix held as Q8_0 rows
    dense_q8_plan(x, mb, q8);
    uint64_t total = 0, htotal = 0;                       // device arena, host arena (ple_host)
    // qml_serve --gpus: each tensor's GPU (its layer's; the token table and other model-level tensors GPU 0, the final norm,
    // the output layer and tensors past the stack the last) and the arena bytes of each GPU past 0 (GPU 0: total). One GPU: all 0
    std::vector<uint8_t> tdev(mb->n_tensors, 0);
    std::vector<uint64_t> gtotal(x->n_gpus, 0);
    // dense_q8_plan: per tensor its place in its GPU's stage of BF16 rows, per GPU the stage's bytes and memory
    std::vector<uint64_t> stage_off(mb->n_tensors, 0), stage_total(std::max<uint32_t>(x->n_gpus, 1), 0);
    std::vector<void *> stage(stage_total.size(), nullptr);
    if (!why && x->n_gpus > 1)
    {
        if (qml_model_find(mb, QML_ROLE_OUTPUT, -1) < 0)
            why = "--gpus: an output layer tied to the token table (the table is on GPU 0, the logits on the last)";
        else
            why = split_layers(x);
        for (uint32_t i = 0; i < mb->n_tensors && !why; i++)
        {
            const qml_tensor_desc_t & d = mb->tensors[i];
            if (d.layer >= 0)
                tdev[i] = QML_CAST(uint32_t, d.layer) < h.n_layer ? x->layer_dev[QML_CAST(size_t, d.layer)] : QML_CAST(uint8_t, x->n_gpus - 1);
            else if (last_role(d.role))
                tdev[i] = QML_CAST(uint8_t, x->n_gpus - 1);
            else if (d.role != QML_ROLE_TOKEN_EMBD)
                why = "--gpus: a model-level tensor other than token_embd, output_norm, output and the streams' final read (RoPE factors, "
                      "per-layer embedding)";
        }
    }
    std::vector<uint8_t> resident(h.n_layer, 0);           // --expert-host: layers whose experts stay on their GPU
    // the experts of an MTP layer that does not run (--mtp-tokens 0): not loaded, not counted. RTX 3080, Qwen4-35B-A3B
    // UD-Q2_K_XL: 0.45 GB of pinned host memory, and at --ctx 16384 the 0.2 GB that sent every expert to the model file
    const auto unused = [&](const qml_tensor_desc_t & d) {
        return x->expert_host && expert_role(d.role) && d.layer >= 0 && QML_CAST(uint32_t, d.layer) >= h.n_layer + x->mtp;
    };
    if (!why && x->expert_host && x->host_budget)
    {
        // --expert-host hybrid: the n-gram tables pinned when they and every expert fit the budget, else read from the model
        // file (a 1 GiB row cache, the runner's k_ple_cache_bytes); the experts then as --expert-host in what is left
        uint64_t tab = 0, exp = 0;
        for (uint32_t i = 0; i < mb->n_tensors; i++)
            if (mb->tensors[i].role == QML_ROLE_PLE_TABLE)
                tab += (mb->tensors[i].n_bytes + 255) / 256 * 256;
            else if (expert_role(mb->tensors[i].role) && mb->tensors[i].layer >= 0 && !unused(mb->tensors[i]))
                exp += (mb->tensors[i].n_bytes + 255) / 256 * 256;
        x->ple_host = tab != 0, x->ple_file = tab && tab + exp > x->host_budget;
        if (tab)
            qml_log(QML_LOG_INFO, "exec", "--expert-host hybrid: n-gram tables %.2f GB, experts %.2f GB, budget %.2f GB: the tables %s",
                    QML_CAST(double, tab) / 1e9, QML_CAST(double, exp) / 1e9, QML_CAST(double, x->host_budget) / 1e9, x->ple_file ? "read from the model file" : "in pinned host memory");
        // the experts in the model file when they fit neither the budget (less the tables' row cache) nor it and the GPU's free
        // memory past the other weights (RTX 3080 10 GB with 16 GB of host memory: Qwen4-35B-A3B Q8_0's 35.1 GB and UD-Q4_K_XL's
        // 21.9 GB were refused by the GPU / RAM tiers and by the layers kept on the GPU). One GPU of its own memory, no CPU
        // experts, experts as the file has them (no conversion), a model that maps its tensors
        uint64_t other = 0;
        bool conv_exp = false;
        std::vector<uint64_t> layer_exp(h.n_layer, 0);   // each layer's expert bytes: the cache holds at least one layer's
        uint64_t kind_exp[4] = {};                       // the largest gate, up, down and joined gate | up tensor of the layers run
                                                         // (the MTP layer too): a slot of the runner's stage holds an expert of each
        for (uint32_t i = 0; i < mb->n_tensors; i++)
        {
            const qml_tensor_desc_t & d = mb->tensors[i];
            if (expert_role(d.role) && d.layer >= 0)
            {
                conv_exp = conv_exp || conv[i] || d.xform;
                if (QML_CAST(uint32_t, d.layer) < h.n_layer + x->mtp)
                {
                    uint64_t & k = kind_exp[d.role == QML_ROLE_FFN_GATE_EXPS ? 0 : d.role == QML_ROLE_FFN_UP_EXPS ? 1 : d.role == QML_ROLE_FFN_DOWN_EXPS ? 2 : 3];
                    k = std::max<uint64_t>(k, d.n_bytes);
                }
                if (QML_CAST(uint32_t, d.layer) < h.n_layer)
                    layer_exp[QML_CAST(size_t, d.layer)] += (d.n_bytes + 255) / 256 * 256;
            }
            else if (d.role != QML_ROLE_PLE_TABLE)
                other += (d.n_bytes + 255) / 256 * 256;
        }
        const uint64_t cache_floor = layer_exp.empty() ? 0 : *std::max_element(layer_exp.begin(), layer_exp.end());
        size_t fr = 0, tot = 0;
        int integrated = 0;
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, x->be->device_index);
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess)
            cudaGetLastError(), fr = 0;
        const uint64_t host_room = x->host_budget > (x->ple_file ? 1ull << 30 : tab) ? x->host_budget - (x->ple_file ? 1ull << 30 : tab) : 0;
        // the GPU's room for experts: its free memory less the other weights, what the engine keeps free beside the expert
        // cache (expert_keep_bytes) and the cache's own floor (one layer's experts: the cache serves the layers left in host
        // memory); without them the layers expert_resident put on the GPU left no room for the runner's buffers (RTX 3080,
        // Qwen3-30B-A3B Q4_K_M, --slots 1 --ctx 4096: 19 layers, 6.97 GB, then "buffers")
        // and the prefill pass's buffers, which the runner takes before the cache, with the expert block's and its stage of one
        // expert tensor (not counted, Cascade-3 Q4_0 on an RTX 3080 got the GPU / RAM tiers: 4.71 GiB of buffers for 512 rows,
        // 334 slots left, the start refused)
        uint64_t ex_stage = 0;
        for (uint32_t i = 0; i < mb->n_tensors && x->expert_keep_rows; i++)
            if (expert_role(mb->tensors[i].role) && mb->tensors[i].layer >= 0)
                ex_stage = std::max<uint64_t>(ex_stage, mb->tensors[i].n_bytes);
        const uint64_t pass = x->expert_keep_rows ? qml_exec_pass_bytes(mb, x->expert_keep_rows, true) + ex_stage : 0;
        const uint64_t taken = other + x->expert_keep_bytes + cache_floor + pass;
        const uint64_t dev_room = fr > taken ? fr - taken : 0;
        if (exp > host_room + dev_room && x->n_gpus <= 1 && !x->expert_cpu && !x->expert_peer && !integrated && !conv_exp && mb->ops->map_tensor)
        {
            // the budget's experts pinned (per: a slot of the stage, 16-byte multiples of each kind's rows; more than all experts
            // never). A layer's bytes / n_expert were too few with an MTP layer of larger experts (RTX 3080, Qwen4-35B-A3B
            // UD-Q2_K_XL, --mtp-tokens 1: 12.69 GB pinned with a budget of 9.75)
            uint64_t per = 0;
            for (const uint64_t k : kind_exp)
                per += (k / std::max<uint32_t>(h.n_expert, 1) + 15) / 16 * 16;
            x->expert_file = QML_CAST(uint32_t, std::clamp<uint64_t>(host_room / std::max<uint64_t>(per, 1), 1, QML_CAST(uint64_t, h.n_layer + x->mtp) * h.n_expert));
            qml_log(QML_LOG_INFO, "exec", "--expert-host hybrid: experts %.2f GB, host budget %.2f GB, GPU free past the other weights %.2f GB: "
                    "the experts stay in the model file, the device cache gets them from it", QML_CAST(double, exp) / 1e9,
                    QML_CAST(double, host_room) / 1e9, QML_CAST(double, dev_room) / 1e9);
        }
    }
    if (!why && x->expert_host)
    {
        uint64_t host_other = 0;                           // the n-gram tables in the host arena (ple_host, not the file)
        for (uint32_t i = 0; i < mb->n_tensors; i++)
            if (x->ple_host && !x->ple_file && mb->tensors[i].role == QML_ROLE_PLE_TABLE)
                host_other += (mb->tensors[i].n_bytes + 255) / 256 * 256;
        if (x->host_budget && x->ple_file)
            host_other += 1ull << 30;                      // hybrid: the row cache of the tables read from the file
        if (!x->expert_file)
            expert_tiers(x, mb, conv, host_other);
        if (!x->expert_ram_slots && !x->expert_file)
            why = expert_resident(x, mb, resident, x->host_budget ? host_other : 0, q8);
    }
    x->wh.assign(mb->n_tensors, qml_runner_w_t{});
    for (uint32_t i = 0; i < mb->n_tensors && !why; i++)
    {
        const qml_tensor_desc_t & d = mb->tensors[i];
        // the GGUF type number (QML_TENSOR_T_*); MXFP8 and the engine's NVFP4 blocks have none: QML_TENSOR_T_MXFP8, QML_TENSOR_T_NVFP4
        const int gt = d.dtype == QML_DTYPE_MXFP8   ? QML_TENSOR_T_MXFP8
                       : d.dtype == QML_DTYPE_NVFP4 ? QML_TENSOR_T_NVFP4
                       : d.dtype == QML_DTYPE_E8FP4 ? QML_TENSOR_T_E8FP4
                       : d.dtype == QML_DTYPE_NVFP4_LR ? QML_TENSOR_T_NVFP4_LR
                                                    : qml_gguf_dtype_to_ggml(QML_CAST(qml_dtype_t, d.dtype));
        uint64_t ne[4] = { 1, 1, 1, 1 };
        for (int k = 0; k < d.n_dims && k < 4; k++)
            ne[k] = QML_CAST(uint64_t, d.ne[k]);
        const uint64_t rows = ne[1] * ne[2] * ne[3];
        if (gt < 0 || !rows || d.n_bytes % rows || ne[0] > UINT32_MAX || ne[1] > UINT32_MAX || ne[2] > UINT32_MAX || ne[3] != 1)
            why = "a tensor's type or shape";
        else
        {
            qml_runner_w_t & w = x->wh[i];
            w.type = gt, w.nb1 = d.n_bytes / rows, w.nb2 = w.nb1 * ne[1];
            w.ne0 = QML_CAST(uint32_t, ne[0]), w.ne1 = QML_CAST(uint32_t, ne[1]), w.ne2 = QML_CAST(uint32_t, ne[2]);
            if (q8[i])
            {
                // the arena holds the Q8_0 rows; the file's BF16 rows go to the stage of the tensor's GPU (dense_q8_run)
                w.type = QML_TENSOR_T_Q8_0R, w.nb1 = ne[0] / 32 * 34, w.nb2 = w.nb1 * ne[1];
                stage_off[i] = stage_total[tdev[i]], stage_total[tdev[i]] += (d.n_bytes + 255) / 256 * 256;
            }
            if ((x->ple_file && d.role == QML_ROLE_PLE_TABLE) || (x->expert_file && expert_role(d.role) && d.layer >= 0) || unused(d))
                continue;                                 // in no arena: the file's mapping (below), or not loaded
            if (x->expert_ram_slots && expert_role(d.role) && d.layer >= 0)
            {
                on_host[i] = 1;                           // GPU / RAM tiers: the RAM slots' pool of its kind (below)
                continue;
            }
            uint64_t & at = (on_host[i] = (x->ple_host && d.role == QML_ROLE_PLE_TABLE) || (x->expert_host && expert_role(d.role) &&
                                                                                                          !(d.layer >= 0 && QML_CAST(uint32_t, d.layer) < h.n_layer && resident[QML_CAST(size_t, d.layer)])) || conv[i]) ? htotal
                            : tdev[i] ? gtotal[tdev[i]] : total;   // --gpus: the arena of the tensor's GPU
            off[i] = at;
            at += (dense_q8_bytes(d, q8[i]) + 255) / 256 * 256;
        }
    }
    for (int k = 0; k < 3 && x->expert_ram_slots; k++)    // GPU / RAM tiers: the RAM slots' pools of gate, up, down
        if (x->xt_nb2[k])
            x->xt_off[k] = htotal, htotal += (QML_CAST(uint64_t, x->expert_ram_slots) * x->xt_nb2[k] + 255) / 256 * 256;
    if (!why && cudaMalloc(&x->warena, std::max<uint64_t>(total, 256)) != cudaSuccess)
    {
        cudaGetLastError();
        x->warena = nullptr;
        why = "weight arena";
    }
    if (!why && x->n_gpus > 1)
    {
        // --gpus: the arena of each GPU past 0, allocated with that GPU current
        x->warenas.assign(x->n_gpus, nullptr);
        for (uint32_t g = 1; g < x->n_gpus && !why; g++)
            if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess || cudaMalloc(&x->warenas[g], std::max<uint64_t>(gtotal[g], 256)) != cudaSuccess)
            {
                cudaGetLastError();
                x->warenas[g] = nullptr;
                why = "weight arena of a GPU past 0";
            }
        cudaSetDevice(0);
    }
    // dense_q8_plan: each GPU's stage of the BF16 rows (freed after the conversion, before the runners make their expert caches)
    for (uint32_t g = 0; g < stage_total.size() && !why; g++)
        if (stage_total[g] && ((x->n_gpus > 1 && cudaSetDevice(QML_CAST(int, g)) != cudaSuccess) || cudaMalloc(&stage[g], stage_total[g]) != cudaSuccess))
        {
            cudaGetLastError();
            stage[g] = nullptr;
            why = "--image-dtype q8_0: the stage of the BF16 rows";
        }
    if (x->n_gpus > 1)
        cudaSetDevice(0);
    // the host arena: mapped, so a kernel reads a table row where it is (the loader writes it with memcpy)
    void * hdev = nullptr;
    if (!why && htotal && (!(x->harena = host_alloc(htotal, x->expert_cpu != 0, x->harena_mmap, x->n_gpus > 1, gpu_numa_node(0))) || cudaHostGetDevicePointer(&hdev, x->harena, 0) != cudaSuccess))
    {
        cudaGetLastError();
        host_free(x->harena, htotal, x->harena_mmap);
        x->harena = nullptr;
        why = "host arena (--ple-host / --expert-host)";
    }
    x->harena_bytes = htotal, x->harena_dev = hdev;
    std::vector<void *> dst(mb->n_tensors);
    for (uint32_t i = 0; i < mb->n_tensors && !why; i++)
    {
        if (unused(mb->tensors[i]))
            continue;                                      // (the loader skips a tensor without a destination)
        dst[i] = (on_host[i] ? QML_PTR_CAST(char *, x->harena) : tdev[i] ? QML_PTR_CAST(char *, x->warenas[tdev[i]]) : QML_PTR_CAST(char *, x->warena)) + off[i];
        x->wh[i].data = on_host[i] ? QML_PTR_CAST(char *, hdev) + off[i] : dst[i];
        if (q8[i])
            dst[i] = QML_PTR_CAST(char *, stage[tdev[i]]) + stage_off[i];   // the file's BF16 rows (dense_q8_run makes the arena's)
        if (x->expert_ram_slots && expert_role(mb->tensors[i].role) && mb->tensors[i].layer >= 0)
        {
            // GPU / RAM tiers: not loaded here (expert_put_all after the runner); the data are the RAM slots' pool of its kind
            const int r = mb->tensors[i].role;
            dst[i] = nullptr;
            x->wh[i].data = QML_PTR_CAST(char *, hdev) + x->xt_off[r == QML_ROLE_FFN_GATE_EXPS ? 0 : r == QML_ROLE_FFN_UP_EXPS ? 1 : 2];
        }
        if (x->expert_file && expert_role(mb->tensors[i].role) && mb->tensors[i].layer >= 0)
        {
            // the experts where the model file is mapped (pageable host memory: the runner's fetch reads them, the device never)
            dst[i] = nullptr;
            x->wh[i].data = mb->ops->map_tensor(QML_CONST_CAST(qml_model_base_t *, mb), i, nullptr);
            if (!x->wh[i].data)
                why = "experts: file mapping";
        }
        if (x->ple_file && mb->tensors[i].role == QML_ROLE_PLE_TABLE)
        {
            // ple_host 2: the n-gram tables where the model file is mapped (pageable: the runner's host gathering reads them; the
            // loader skips a tensor without a destination)
            dst[i] = nullptr;
            x->wh[i].data = mb->ops->map_tensor(QML_CONST_CAST(qml_model_base_t *, mb), i, nullptr);
            if (!x->wh[i].data)
                why = "n-gram tables: file mapping";
        }
    }
    // the converted and joined weights: their device copies (wconv_run fills them after the load) as the runner reads them
    // (--gpus: each on the GPU of its tensor)
    std::vector<uint64_t> cbytes(std::max<uint32_t>(x->n_gpus, 1), 0);
    std::vector<uint64_t> coff(x->wconv.size());
    for (size_t k = 0; k < x->wconv.size() && !why; k++)
    {
        qml_exec::wconv_t & c = x->wconv[k];
        qml_runner_w_t & w = x->wh[c.i];
        const uint64_t rows = QML_CAST(uint64_t, w.ne1) * std::max<uint32_t>(w.ne2, 1);
        c.src = c.kind == 1 || c.kind == 6 ? QML_CONST_CAST(void *, w.data) : dst[c.i];
        c.src2 = c.kind == 3 ? dst[c.j] : nullptr;
        if (c.kind == 1)
            w.type = QML_TENSOR_T_BF16, w.nb1 = QML_CAST(uint64_t, w.ne0) * 2;
        else if (c.kind == 5)
            w.type = QML_TENSOR_T_Q8_0R, w.nb1 = QML_CAST(uint64_t, w.ne0) / 32 * 34;
        else if (c.kind == 6)
            w.type = QML_TENSOR_T_Q8_0, w.nb1 = QML_CAST(uint64_t, w.ne0) / 32 * 34;
        else if (c.kind == 2)
            w.type = QML_TENSOR_T_F32, w.nb1 = QML_CAST(uint64_t, w.ne0) * 4;
        else if (c.kind == 4)
            w.nb1 = row_bytes_of(w.type, w.ne0);
        else
            w.ne1 += x->wh[c.j].ne1;
        w.nb2 = w.nb1 * w.ne1;
        coff[k] = cbytes[tdev[c.i]];
        cbytes[tdev[c.i]] += (w.nb1 * (c.kind == 3 ? w.ne1 : rows) + 255) / 256 * 256;
    }
    if (!why && cbytes[0] && cudaMalloc(&x->wconv_mem, cbytes[0]) != cudaSuccess)
    {
        cudaGetLastError();
        x->wconv_mem = nullptr;
        why = "converted weights";
    }
    x->wconv_gpu.assign(cbytes.size(), nullptr);          // [0] unused: wconv_mem
    for (uint32_t g = 1; g < cbytes.size() && !why; g++)
        if (cbytes[g] && (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess || cudaMalloc(&x->wconv_gpu[g], cbytes[g]) != cudaSuccess))
        {
            cudaGetLastError();
            x->wconv_gpu[g] = nullptr;
            why = "converted weights of a GPU past 0";
        }
    if (x->n_gpus > 1)
        cudaSetDevice(0);
    for (size_t k = 0; k < x->wconv.size() && !why; k++)
    {
        const uint32_t g = tdev[x->wconv[k].i];
        x->wh[x->wconv[k].i].data = QML_PTR_CAST(char *, g ? x->wconv_gpu[g] : x->wconv_mem) + coff[k];
    }
    // layers by role (the checks of bind_layers and dec_open for these layers)
    // the MTP layer (x->mtp) after the stack: an attention layer of the same kind, its KV after the stack's (shape_layer)
    x->L.resize(h.n_layer + x->mtp);
    std::vector<qml_runner_layer_t> L(h.n_layer + x->mtp);
    uint32_t kvl = 0;
    const qml_runner_w_t tok = runner_w(x, QML_ROLE_TOKEN_EMBD, -1), out_norm = runner_w(x, QML_ROLE_OUTPUT_NORM, -1);
    const qml_runner_w_t output = runner_w(x, QML_ROLE_OUTPUT, -1);
    qml_runner_w_t freqs = runner_w(x, QML_ROLE_ROPE_FREQS, -1);
    if (!freqs.data)
    {
        const uint32_t orig = h.n_ctx_orig_yarn ? h.n_ctx_orig_yarn : h.n_ctx_train;
        freqs = runner_w(x, x->max_tokens > orig ? QML_ROLE_ROPE_FACTORS_LONG : QML_ROLE_ROPE_FACTORS_SHORT, -1);
    }
    if (!why && (!tok.data || (!out_norm.data && x->spec->mhc != QML_SPEC_MHC_GATED)))   // gated residual: no final norm (mhc_out)
        why = "token_embd / output_norm";
    if (!why && QML_FLOAT_NOT_EQ(h.yarn_ext_factor, 0.0f) && h.yarn_exact)
    {
        // YaRN with the range as computed (alloc_yarn): the factors in a device buffer of their own
        const rope_t r = rope_of(h, false);
        std::vector<float> f(x->n_rot / 2);
        qml_yarn_factors(QML_CAST(int, x->n_rot), r.n_ctx_orig, r.base, r.scale, 32.0, 1.0, f.data());
        if (freqs.data)
            why = "YaRN (exact range) with rope_freqs of the model";
        else if (cudaMalloc(&x->runner_yarn, f.size() * 4) != cudaSuccess || cudaMemcpy(x->runner_yarn, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            why = "YaRN frequency factors";
        else
            freqs.data = x->runner_yarn;
    }
    if (!why && x->mla && QML_FLOAT_NOT_EQ(h.yarn_ext_factor, 0.0f) && !h.yarn_exact)
    {
        // latent attention with ggml's YaRN ramp (GGUF without the exact range, deepseek2): the ramp as frequency factors in a
        // device buffer of their own, the magnitude in dec_model_fill
        const rope_t r = rope_of(h, false);
        std::vector<float> f(x->n_rot / 2);
        qml_yarn_factors_ggml(QML_CAST(int, x->n_rot), r.n_ctx_orig, r.base, r.scale, r.ext_factor, 32.0, 1.0, f.data());
        if (freqs.data)
            why = "YaRN (ggml's ramp) with rope_freqs of the model";
        else if (cudaMalloc(&x->runner_yarn, f.size() * 4) != cudaSuccess || cudaMemcpy(x->runner_yarn, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            why = "YaRN frequency factors";
        else
            freqs.data = x->runner_yarn;
    }
    // older deepseek2 GGUF (attn_kv_b, no attn_k_b / attn_v_b): k_b of every such layer in runner_kb (split_kv_b)
    std::vector<uint32_t> kvb_l;
    std::vector<uint64_t> kvb_at(h.n_layer, 0);
    uint64_t kvb_bytes = 0;
    for (uint32_t l = 0; l < h.n_layer && !why && x->mla; l++)
    {
        const int32_t i = qml_model_find(mb, QML_ROLE_ATTN_KV_B, QML_CAST(int32_t, l));
        if (i < 0 || qml_model_find(mb, QML_ROLE_ATTN_K_B, QML_CAST(int32_t, l)) >= 0)
            continue;
        const int t = x->wh[QML_CAST(size_t, i)].type;
        kvb_at[l] = kvb_bytes;
        kvb_bytes += (QML_CAST(uint64_t, h.n_head) * h.n_lora_kv * (h.head_dim_k_mla - h.n_rot) * (t == QML_TENSOR_T_F32 ? 4 : 2) + 255) / 256 * 256;
        kvb_l.push_back(l);
    }
    if (kvb_bytes && cudaMalloc(&x->runner_kb, kvb_bytes) != cudaSuccess)
    {
        cudaGetLastError();
        x->runner_kb = nullptr;
        why = "attn_kv_b split";
    }
    std::vector<uint32_t> gu_l;                            // Gemma 4: layers whose experts' gate | up is one matrix (regroup_gate_up)
    const arch_spec_t & sp = *x->spec;
    uint32_t n_ba = 0;                                     // recurrent layers with one [beta | alpha] matrix
    for (uint32_t l = 0; l < h.n_layer + x->mtp && !why; l++)
    {
        shape_layer(x, l, kvl);
        layer_t & y = x->L[l];
        if (sp.layer == QML_SPEC_LAYER_G4 && !y.rec)
            shape_g4(x, y);
        y.freqs = QML_PTR_CAST(const float *, freqs.data);
        const int32_t li = QML_CAST(int32_t, l);
        const bool g4x = sp.layer == QML_SPEC_LAYER_G4 && qml_model_find(mb, QML_ROLE_FFN_GATE_INP, li) >= 0;   // Gemma 4 expert layer
        if ((!y.rec && qml_model_find(mb, QML_ROLE_ATTN_QKV, li) >= 0) || (qml_model_find(mb, QML_ROLE_FFN_GATE_UP_EXPS, li) >= 0 && !g4x) ||
            (!sp.shared_expert && (qml_model_find(mb, QML_ROLE_FFN_UP_SHEXP, li) >= 0 || qml_model_find(mb, QML_ROLE_FFN_GATE_SHEXP, li) >= 0 ||
                                   qml_model_find(mb, QML_ROLE_FFN_DOWN_SHEXP, li) >= 0)) || (qml_model_find(mb, QML_ROLE_FFN_DOWN_EXPS_SCALE, li) >= 0 && !g4x) ||
            (sp.layer != QML_SPEC_LAYER_G4 && !sp.mhc && qml_model_find(mb, QML_ROLE_PLE_INP_GATE, li) >= 0) || (!sp.post_norms && qml_model_find(mb, QML_ROLE_FFN_POST_NORM, li) >= 0) ||
            (!sp.ffn_norm_from_post && !sp.post_norms && qml_model_find(mb, QML_ROLE_ATTN_POST_NORM, li) >= 0))
        {
            why = "layer weights";
            break;
        }
        qml_runner_layer_t & d = L[l];
        d.attn_norm = runner_w(x, QML_ROLE_ATTN_NORM, li);
        if (y.rec)
        {
            // gated delta net (its weights as bind_layers finds them; the states after the layers)
            d.rec = 1;
            d.ssm_qkv = runner_w(x, QML_ROLE_ATTN_QKV, li), d.ssm_z = runner_w(x, QML_ROLE_ATTN_GATE, li);
            d.ssm_alpha = runner_w(x, QML_ROLE_SSM_ALPHA, li), d.ssm_beta = runner_w(x, QML_ROLE_SSM_BETA, li);
            const qml_runner_w_t ba = runner_w(x, QML_ROLE_SSM_BETA_ALPHA, li);
            if (ba.data)
            {
                // Qwen3-Next: one matrix of [beta | alpha] rows per key head, regrouped in the arena after the load
                // (regroup_ba) into every alpha row then every beta row; value head h reads key head h / (Hv / Hk)
                const uint32_t Hk = h.ssm_n_group, Hv = h.ssm_dt_rank;
                if (d.ssm_alpha.data || d.ssm_beta.data || !Hk || Hv % Hk || ba.ne1 != 2 * Hv)
                {
                    why = "layer weights";
                    break;
                }
                d.ssm_alpha = ba, d.ssm_alpha.ne1 = Hv, d.ssm_alpha.nb2 = ba.nb1 * Hv;
                d.ssm_beta = d.ssm_alpha, d.ssm_beta.data = QML_CAST(char *, QML_CONST_CAST(void *, ba.data)) + ba.nb1 * Hv;
                x->ba_regrouped = true;
                n_ba++;
            }
            d.ssm_conv1d = runner_w(x, QML_ROLE_SSM_CONV1D, li), d.ssm_dt_b = runner_w(x, QML_ROLE_SSM_DT_BIAS, li);
            d.ssm_a = runner_w(x, QML_ROLE_SSM_A, li), d.ssm_norm = runner_w(x, QML_ROLE_SSM_NORM, li), d.ssm_out = runner_w(x, QML_ROLE_SSM_OUT, li);
            d.ssm_decay_a = runner_w(x, QML_ROLE_SSM_DECAY_A, li), d.ssm_decay_b = runner_w(x, QML_ROLE_SSM_DECAY_B, li);
            d.ssm_write = runner_w(x, QML_ROLE_SSM_WRITE, li);
            const qml_runner_w_t in = runner_w(x, QML_ROLE_SSM_IN, li);
            if (sp.layer == QML_SPEC_LAYER_NEMOTRON)
            {
                // Nemotron-H Mamba2: the input projection's rows z (H P), x B C (H P + 2 G N) and dt (H) as three views of it
                const uint64_t DI = h.ssm_d_inner, CH = DI + 2ull * h.ssm_n_group * h.ssm_d_state, H = h.ssm_dt_rank;
                if (!in.data || in.ne1 != 2 * DI + 2ull * h.ssm_n_group * h.ssm_d_state + H || in.ne2 > 1)
                {
                    why = "layer weights";
                    break;
                }
                auto rows = [&](uint64_t r0, uint64_t n) {
                    qml_runner_w_t v = in;
                    v.data = QML_PTR_CAST(const char *, in.data) + r0 * in.nb1, v.ne1 = QML_CAST(uint32_t, n), v.nb2 = in.nb1 * n;
                    return v;
                };
                d.ssm_z = rows(0, DI), d.ssm_qkv = rows(DI, CH), d.ssm_alpha = rows(DI + CH, H);
                d.ssm_conv1d_b = runner_w(x, QML_ROLE_SSM_CONV1D_BIAS, li), d.ssm_d = runner_w(x, QML_ROLE_SSM_D, li);
            }
        }
        if (sp.mhc == QML_SPEC_MHC_GATED)
        {
            // gated multi-stream residual: each site's norm, low-rank gates and inject weights; the per-layer embedding's weights on its
            // layers; the attention indexer
            d.mhc_attn.norm = runner_w(x, QML_ROLE_MHC_ATTN_NORM, li), d.mhc_attn.down = runner_w(x, QML_ROLE_MHC_ATTN_DOWN, li);
            d.mhc_attn.up = runner_w(x, QML_ROLE_MHC_ATTN_UP, li), d.mhc_attn.inj = runner_w(x, QML_ROLE_MHC_ATTN_INJ, li);
            d.mhc_ffn.norm = runner_w(x, QML_ROLE_MHC_FFN_NORM, li), d.mhc_ffn.down = runner_w(x, QML_ROLE_MHC_FFN_DOWN, li);
            d.mhc_ffn.up = runner_w(x, QML_ROLE_MHC_FFN_UP, li), d.mhc_ffn.inj = runner_w(x, QML_ROLE_MHC_FFN_INJ, li);
            d.ple_table = runner_w(x, QML_ROLE_PLE_TABLE, li), d.ple_key = runner_w(x, QML_ROLE_PLE_KEY, li);
            d.ple_table_host = QML_CAST(uint8_t, x->ple_file && d.ple_table.data ? (x->host_budget ? 2 : 1) : 0);
            d.ple_value = runner_w(x, QML_ROLE_PLE_VALUE, li), d.ple_key_norm = runner_w(x, QML_ROLE_PLE_KEY_NORM, li);
            d.ple_query_norm = runner_w(x, QML_ROLE_PLE_QUERY_NORM, li), d.ple_conv_norm = runner_w(x, QML_ROLE_PLE_CONV_NORM, li);
            d.ple_conv = runner_w(x, QML_ROLE_PLE_CONV, li);
            d.idx_qk = runner_w(x, QML_ROLE_IDX_QK, li), d.idx_q_norm = runner_w(x, QML_ROLE_IDX_Q_NORM, li);
            d.idx_k_norm = runner_w(x, QML_ROLE_IDX_K_NORM, li);
        }
        else if (sp.mhc)
        {
            // multi-stream residual: the two sites' selectors; a latent attention layer's output gate; per-layer embedding
            const qml_tensor_role_t r0[2] = { QML_ROLE_MHC_ATTN_PRE, QML_ROLE_MHC_FFN_PRE };
            for (int k = 0; k < 2; k++)
            {
                auto & t = k == 0 ? d.mhc_attn : d.mhc_ffn;
                auto at = [&](int o) { return runner_w(x, QML_CAST(qml_tensor_role_t, r0[k] + o), li); };
                t.w_pre = at(0), t.s_pre = at(1), t.b_pre = at(2), t.w_post = at(3), t.s_post = at(4), t.b_post = at(5);
                t.w_res = at(6), t.s_res = at(7), t.b_res = at(8), t.mix = at(9);
            }
            if (!y.rec)
                d.attn_gate = runner_w(x, QML_ROLE_ATTN_GATE, li);
            d.ple_inp_gate = runner_w(x, QML_ROLE_PLE_INP_GATE, li), d.ple_proj = runner_w(x, QML_ROLE_PLE_PROJ, li);
            d.ple_post_norm = runner_w(x, QML_ROLE_PLE_POST_NORM, li);
        }
        d.wq = runner_w(x, QML_ROLE_ATTN_Q, li), d.wk = runner_w(x, QML_ROLE_ATTN_K, li), d.wv = runner_w(x, QML_ROLE_ATTN_V, li);
        d.wo = runner_w(x, QML_ROLE_ATTN_OUT, li);
        d.q_norm = runner_w(x, QML_ROLE_ATTN_Q_NORM, li), d.k_norm = runner_w(x, QML_ROLE_ATTN_K_NORM, li);
        d.q_norm_hw = runner_w(x, QML_ROLE_ATTN_Q_NORM_HW, li), d.k_norm_hw = runner_w(x, QML_ROLE_ATTN_K_NORM_HW, li);
        d.bq = runner_w(x, QML_ROLE_ATTN_Q_BIAS, li), d.bk = runner_w(x, QML_ROLE_ATTN_K_BIAS, li), d.bv = runner_w(x, QML_ROLE_ATTN_V_BIAS, li);
        if (!y.rec && !y.writes_kv)                            // shared KV (Gemma 4 E2B / E4B): no K / V of its own (the file's are unused)
            d.wk = d.wv = d.k_norm = d.k_norm_hw = d.bk = d.bv = qml_runner_w_t{};
        d.ffn_norm = runner_w(x, sp.ffn_norm_from_post ? QML_ROLE_ATTN_POST_NORM : QML_ROLE_FFN_NORM, li);
        d.w_gate = runner_w(x, QML_ROLE_FFN_GATE, li), d.w_up = runner_w(x, QML_ROLE_FFN_UP, li), d.w_down = runner_w(x, QML_ROLE_FFN_DOWN, li);
        if (sp.post_norms)                                       // Gemma 3: the attention and FFN outputs normed before the add
            d.attn_post_norm = runner_w(x, QML_ROLE_ATTN_POST_NORM, li), d.ffn_post_norm = runner_w(x, QML_ROLE_FFN_POST_NORM, li);
        d.gate_inp = runner_w(x, QML_ROLE_FFN_GATE_INP, li), d.gate_inp_b = runner_w(x, QML_ROLE_FFN_GATE_INP_BIAS, li);
        d.exp_probs_b = runner_w(x, QML_ROLE_FFN_EXP_PROBS_B, li);
        d.steer = runner_w(x, QML_ROLE_FFN_STEER, li);
        d.gate_exps = runner_w(x, QML_ROLE_FFN_GATE_EXPS, li), d.up_exps = runner_w(x, QML_ROLE_FFN_UP_EXPS, li);
        d.down_exps = runner_w(x, QML_ROLE_FFN_DOWN_EXPS, li);
        const qml_runner_w_t gu = runner_w(x, QML_ROLE_FFN_GATE_UP_EXPS, li);
        if (g4x && gu.data && !d.gate_exps.data && !d.up_exps.data && gu.ne1 % 2 == 0)
        {
            d.gate_exps = gu, d.gate_exps.ne1 = gu.ne1 / 2, d.gate_exps.nb2 = gu.nb1 * d.gate_exps.ne1;
            d.up_exps = d.gate_exps, d.up_exps.data = QML_PTR_CAST(const char *, gu.data) + d.gate_exps.nb2 * gu.ne2;
            gu_l.push_back(l);
        }
        d.rope_freqs = y.freqs;
        d.k_off = qml_kv_pool_k_offset(x->pool, y.kvl), d.v_off = qml_kv_pool_v_offset(x->pool, y.kvl);
        d.swa = y.swa ? 1 : 0;
        if (y.swa && h.swa_ring)
            d.k_off = d.v_off = 0;                              // in the ring (below)
        if (sp.layer == QML_SPEC_LAYER_G4 && !y.rec)
        {
            // Gemma 4: each layer kind's head width, KV heads, rotated dims and RoPE base (theta per layer: the two kinds rotate
            // different widths), rope_freqs on the full layers only (shape_layer), the layer output scale
            d.D = y.D, d.HKV = y.HKV, d.n_rot = QML_CAST(uint32_t, y.n_rot);
            d.theta_scale = powf(rope_of(h, y.swa).base, -2.0f / QML_CAST(float, y.n_rot));
            d.rope_freqs = y.swa ? nullptr : d.rope_freqs;
            d.out_scale = runner_w(x, QML_ROLE_LAYER_OUT_SCALE, li);
            d.ple_inp_gate = runner_w(x, QML_ROLE_PLE_INP_GATE, li), d.ple_proj = runner_w(x, QML_ROLE_PLE_PROJ, li);
            d.ple_post_norm = runner_w(x, QML_ROLE_PLE_POST_NORM, li);
        }
        // NVFP4 experts: the experts' global scales, their down row as each selected expert's weight factor (down_exps_s)
        d.gscale_exps = runner_w(x, QML_ROLE_FFN_GSCALE_EXPS, li);
        if (d.gscale_exps.data && d.gscale_exps.type == QML_TENSOR_T_F32 && d.gscale_exps.ne1 == 3)
        {
            d.down_exps_s = d.gscale_exps;
            d.down_exps_s.data = QML_PTR_CAST(const uint8_t *, d.gscale_exps.data) + 2 * d.gscale_exps.nb1;
            d.down_exps_s.ne1 = 1;
        }
        if (sp.layer == QML_SPEC_LAYER_ERGO)
        {
            // Amazon Ergo: the residual blend weights, the shared expert's output norm, the experts' output norms; no gate
            // tensor of the experts (ReLU^2 of up: the gate rows are never read, gate_exps = up_exps for the checks)
            d.res_attn = runner_w(x, QML_ROLE_ATTN_RESIDUAL_SCALE, li), d.res_ffn = runner_w(x, QML_ROLE_FFN_RESIDUAL_SCALE, li);
            d.ffn_post_norm_1 = runner_w(x, QML_ROLE_FFN_POST_NORM_1, li), d.exp_out_norm = runner_w(x, QML_ROLE_FFN_EXP_OUT_NORM, li);
            if (!d.gate_exps.data && d.up_exps.data)
                d.gate_exps = d.up_exps;
        }
        if (sp.layer == QML_SPEC_LAYER_NEMOTRON)
        {
            // Nemotron-H: Mamba2 or attention, then ReLU^2 experts with a gate-less shared expert, or no FFN (the runner checks the
            // weights: qml_runner_supported)
            d.attn_kind = QML_CAST(uint8_t, y.rec ? QML_RUNNER_ATTN_MAMBA2 : QML_RUNNER_ATTN_STD);
            d.ffn_kind = QML_CAST(uint8_t, QML_RUNNER_FFN_RELU2_MOE);
            if (!d.gate_exps.data && d.up_exps.data)
                d.gate_exps = d.up_exps;                        // ReLU^2 of up: no gate rows (never read), the workspaces' sizes from it
        }
        if (sp.layer == QML_SPEC_LAYER_WIDE)
        {
            // Mistral 5: a block of mix kind wide (the runner's wide_block_step): gated delta product or attention, latent MoE or
            // dense FFN; the delta product's own state rows (conv_state / ssm_state below), not the gated delta net's path
            d.rec = 0, d.mix_kind = QML_RUNNER_MIX_WIDE, d.attn_kind = QML_CAST(uint8_t, y.rec ? QML_RUNNER_ATTN_GDP : QML_RUNNER_ATTN_STD);
            d.ffn_kind = QML_CAST(uint8_t, d.up_exps.data ? QML_RUNNER_FFN_LATENT_MOE : QML_RUNNER_FFN_DENSE);
            d.wide_read = runner_w(x, QML_ROLE_WIDE_READ, li), d.wide_write = runner_w(x, QML_ROLE_WIDE_WRITE, li);
            d.wide_retain = runner_w(x, QML_ROLE_WIDE_RETAIN, li), d.latent_down = runner_w(x, QML_ROLE_LATENT_DOWN, li);
            d.latent_up = runner_w(x, QML_ROLE_LATENT_UP, li), d.latent_norm = runner_w(x, QML_ROLE_LATENT_NORM, li);
            d.shortcut_norm = runner_w(x, QML_ROLE_SHORTCUT_NORM, li);
            if (!y.rec && h.idx_n_head)
            {
                // the sparse attention's indexer, its key right after the layer's V row (qml_kv_layer_t.idx_bytes)
                d.idx_q_b = runner_w(x, QML_ROLE_IDX_Q_B, li), d.idx_k = runner_w(x, QML_ROLE_IDX_K, li);
                d.idx_weights = runner_w(x, QML_ROLE_IDX_WEIGHTS, li), d.idx_k_norm_b = runner_w(x, QML_ROLE_IDX_K_NORM_B, li);
                d.idx_k_norm = runner_w(x, QML_ROLE_IDX_K_NORM, li);
                d.idx_in_norm = runner_w(x, QML_ROLE_IDX_IN_NORM, li), d.idx_in_norm_b = runner_w(x, QML_ROLE_IDX_IN_NORM_B, li);
                d.idx_off = d.v_off + QML_CAST(uint64_t, h.n_head_kv) * h.head_dim_v * 2;
            }
        }
        if (g4x)
        {
            // Gemma 4 expert layer: the dense FFN's and the experts' norms, the router's input scale, each expert's output scale;
            // the experts' gate | up matrix as gate and up after the load's regroup (every gate row, then every up row)
            d.ffn_pre_norm_2 = runner_w(x, QML_ROLE_FFN_PRE_NORM_2, li), d.ffn_post_norm_1 = runner_w(x, QML_ROLE_FFN_POST_NORM_1, li);
            d.ffn_post_norm_2 = runner_w(x, QML_ROLE_FFN_POST_NORM_2, li), d.gate_inp_s = runner_w(x, QML_ROLE_FFN_GATE_INP_SCALE, li);
            d.down_exps_s = runner_w(x, QML_ROLE_FFN_DOWN_EXPS_SCALE, li);
        }
        if (x->mla && !y.rec)
        {
            // latent attention (MLA GGUF): Q plain or low-rank, latent | rope part, k_b / v_b per head
            d.wq_a = runner_w(x, QML_ROLE_ATTN_Q_A, li), d.q_a_norm = runner_w(x, QML_ROLE_ATTN_Q_A_NORM, li), d.wq_b = runner_w(x, QML_ROLE_ATTN_Q_B, li);
            d.wkv_a = runner_w(x, QML_ROLE_ATTN_KV_A_MQA, li), d.kv_a_norm = runner_w(x, QML_ROLE_ATTN_KV_A_NORM, li);
            d.wk_b = runner_w(x, QML_ROLE_ATTN_K_B, li), d.wv_b = runner_w(x, QML_ROLE_ATTN_V_B, li);
            const qml_runner_w_t kvb = runner_w(x, QML_ROLE_ATTN_KV_B, li);
            if (!d.wk_b.data && !d.wv_b.data && kvb.data)
            {
                // older GGUF: attn_kv_b [H][nope + dv][lat] split as llama.cpp's convert does: v_b = each head's V rows in
                // place, k_b = each head's K rows transposed ([H][lat][nope], runner_kb, filled after the load)
                const uint32_t H = h.n_head, nope = h.head_dim_k_mla - h.n_rot, dv = h.head_dim_v_mla, lat = h.n_lora_kv;
                if (!x->runner_kb || kvb.ne0 != lat || kvb.ne1 != H * (nope + dv) || kvb.ne2 != 1 || !kv_b_takes(kvb.type))
                {
                    why = "layer weights";
                    break;
                }
                d.wkv_b = kvb;
                d.wv_b = kvb, d.wv_b.data = QML_PTR_CAST(const char *, kvb.data) + QML_CAST(size_t, nope) * kvb.nb1;
                d.wv_b.ne1 = dv, d.wv_b.ne2 = H, d.wv_b.nb2 = QML_CAST(uint64_t, nope + dv) * kvb.nb1;
                const int t = kvb.type == QML_TENSOR_T_F32 || kvb.type == QML_TENSOR_T_BF16 ? kvb.type : QML_TENSOR_T_F16;
                d.wk_b.type = t, d.wk_b.ne0 = nope, d.wk_b.ne1 = lat, d.wk_b.ne2 = H;
                d.wk_b.nb1 = QML_CAST(uint64_t, nope) * (t == QML_TENSOR_T_F32 ? 4 : 2), d.wk_b.nb2 = d.wk_b.nb1 * lat;
                d.wk_b.data = QML_PTR_CAST(char *, x->runner_kb) + kvb_at[l];
            }
        }
        d.bo = runner_w(x, QML_ROLE_ATTN_OUT_BIAS, li), d.sinks = runner_w(x, QML_ROLE_ATTN_SINKS, li);
        d.gate_exps_b = runner_w(x, QML_ROLE_FFN_GATE_EXPS_BIAS, li), d.up_exps_b = runner_w(x, QML_ROLE_FFN_UP_EXPS_BIAS, li);
        d.down_exps_b = runner_w(x, QML_ROLE_FFN_DOWN_EXPS_BIAS, li);
        d.sh_gate_inp = runner_w(x, QML_ROLE_FFN_GATE_INP_SHEXP, li), d.sh_gate = runner_w(x, QML_ROLE_FFN_GATE_SHEXP, li);
        d.sh_up = runner_w(x, QML_ROLE_FFN_UP_SHEXP, li), d.sh_down = runner_w(x, QML_ROLE_FFN_DOWN_SHEXP, li);
        const bool ergo = sp.layer == QML_SPEC_LAYER_ERGO;   // Amazon Ergo: a leading dense layer, MLPs without a gate
        const bool exp_l = h.n_expert && ((!x->mla && !ergo) || l >= h.n_layer_dense_lead);   // deepseek2 / Ergo: leading layers dense
        const bool ffn_ok = (!exp_l || (d.gate_inp.data && d.gate_exps.data && d.up_exps.data && d.down_exps.data)) &&
                            ((exp_l && !g4x) || ((d.w_gate.data || ergo) && d.w_up.data && d.w_down.data));   // Gemma 4: the dense FFN beside
        const bool mix_ok = y.rec ? d.ssm_qkv.data && d.ssm_z.data && (d.ssm_alpha.data || (d.ssm_decay_a.data && d.ssm_decay_b.data && d.ssm_write.data)) &&
                                        d.ssm_beta.data && d.ssm_conv1d.data && d.ssm_dt_b.data &&
                                        d.ssm_a.data && d.ssm_norm.data && d.ssm_out.data
                          : x->mla ? (d.wq.data || (d.wq_a.data && d.q_a_norm.data && d.wq_b.data)) && d.wkv_a.data && d.kv_a_norm.data && d.wk_b.data &&
                                         d.wv_b.data && d.wo.data
                                   : d.wq.data && (d.wk.data || !y.writes_kv) && (d.wv.data || sp.layer == QML_SPEC_LAYER_G4) && d.wo.data;   // Gemma 4: V = K
        const bool gated = sp.mhc == QML_SPEC_MHC_GATED;      // gated residual (Qwen4): no input norms, the sites' own weights instead
        // Mistral 5: its blocks' weights are checked by the runner (wide_layer_why: blocks without an FFN, q / k / v apart)
        if (sp.layer != QML_SPEC_LAYER_WIDE && sp.layer != QML_SPEC_LAYER_NEMOTRON && ((!gated && (!d.attn_norm.data || !d.ffn_norm.data)) ||
            (gated && (!d.mhc_attn.norm.data || !d.mhc_attn.down.data || !d.mhc_attn.up.data || !d.mhc_attn.inj.data || !d.mhc_ffn.norm.data ||
                       !d.mhc_ffn.down.data || !d.mhc_ffn.up.data || !d.mhc_ffn.inj.data)) || !mix_ok || !ffn_ok || (sp.post_norms && (!d.attn_post_norm.data || !d.ffn_post_norm.data)) ||
            (!y.rec && sp.qk_norm && (!d.q_norm.data || (!d.k_norm.data && y.writes_kv))) ||
            (!y.rec && h.rope_kind == QML_ROPE_THW && (!d.q_norm_hw.data || (!d.k_norm_hw.data && y.writes_kv))) ||   // RoPE THW: the second
                                                                                                                  //   halves' norms
            (h.n_embd_per_layer && (!d.ple_inp_gate.data || !d.ple_proj.data || !d.ple_post_norm.data)) || (!y.rec && sp.qkv_bias && (!d.bq.data || !d.bk.data || !d.bv.data)) ||
            (!y.rec && sp.sinks && (!d.sinks.data || !d.bo.data)) || (d.sinks.data && (d.sinks.type != QML_TENSOR_T_F32 || d.sinks.ne0 != x->HQ))))
        {
            why = "layer weights";
            break;
        }
    }
    if (!why && n_ba && n_ba != x->n_rec)                  // one head order for every recurrent layer (head_map)
        why = "layer weights";
    if (!why && x->n_gpus > 1)
    {
        // --gpus: what the layer split does not take (buffers of one GPU that layers of every GPU would read), then the KV pool's
        // mirror on each GPU past 0 with the bytes of its layers' KV in a token row: from the K row of its first layer with KV in
        // the span to that of the next GPU's (the last GPU: to the row's end). The layers' K / V offsets are the same numbers in
        // every mirror (same geometry)
        if (x->runner_yarn || x->runner_kb || !gu_l.empty())
            why = "--gpus: YaRN factors, a split attn_kv_b or experts' gate | up rows (buffers of one GPU)";
        std::vector<uint64_t> lo(x->n_gpus + 1, x->bpt);
        for (uint32_t g = x->n_gpus; !why && g-- > 1;)
        {
            lo[g] = lo[g + 1];
            for (uint32_t l = x->stage_first[g]; l < x->stage_first[g + 1]; l++)
                if (!x->L[l].rec && x->L[l].writes_kv && !(h.swa_ring && x->L[l].swa))
                {
                    lo[g] = qml_kv_pool_k_offset(x->pool, x->L[l].kvl);
                    break;
                }
        }
        for (uint32_t g = 1; g < x->n_gpus && !why; g++)
            if (qml_kv_pool_add_device(x->pool, QML_CAST(int32_t, g), lo[g], lo[g + 1]) != QML_OK || !qml_kv_pool_on_device(x->pool, QML_CAST(int32_t, g)))
                why = "--gpus: the KV pool's mirror on a GPU past 0";
    }
    // step overlap: the GPU table's switch, and on without batch invariance (the next step's graph launch, about 1 ms on the
    // host, runs while the GPU computes the current step). --gpus: qml_runner_step_stages (the hand-over and the
    // tokens queued ahead too), Mistral 5 only so far; not with experts in host memory. Batch invariance on: Qwen4 on the B200 without MTP
    // (tok/s at 32 / 64 users 3,836 / 5,642 -> 3,910 / 5,720, the same bits; the second part of the states 2.1 GB for 64 slots; with MTP
    // 64 users gained nothing)
    x->dec_overlap = qml_env_int(QML_ENV_DEC_OVERLAP, qml_gpu_tune(QML_CAST(int, x->be->device_index))->dec_overlap || !x->batch_invariant ||
                                                          (is_mhc_bf16(x, L) && !x->mtp && !x->expert_host)) != 0;
    if (x->n_gpus > 1 ? x->spec->layer != QML_SPEC_LAYER_WIDE || x->expert_host : x->spec->layer == QML_SPEC_LAYER_WIDE)
        x->dec_overlap = false;
    // recurrent and n-gram states in two parts of 2 n_slots rows (qml_runner_model_t.rs_half): an MTP check keeps the states
    // after the token row and after the draft row, a step queued ahead (step overlap) writes the part its slot does not read.
    // MTP with the step overlap: three parts (an MTP check queued ahead writes both into the parts its slot does not read)
    // --draft-model, --draft-lookup: rs_rows + 1 parts, a check keeps the state after each of a sequence's rows (rs_rows; no step queued ahead)
    x->rs_half.clear();
    x->rs_rows = x->dft_n && x->n_rec && x->n_gpus == 1 && x->spec->layer != QML_SPEC_LAYER_WIDE && x->spec->layer != QML_SPEC_LAYER_NEMOTRON ? x->dft_n + 1 : 0u;
    if (!why && x->dft_n && x->n_rec && !x->rs_rows)
        why = "several proposals a step (--draft-model, --draft-lookup): recurrent states of this model are not kept row by row";
    if (x->rs_rows)
        x->dec_overlap = false;
    if ((x->n_rec || h.ple_kind == QML_PLE_NGRAM) && (x->mtp || x->dec_overlap || x->rs_rows))
        x->rs_half.assign(x->n_slots, 0);
    x->rs_back.assign(x->rs_rows ? x->n_slots : 0, 0);
    const uint32_t n_rows = x->rs_half.empty() ? x->n_slots : x->rs_rows ? (x->rs_rows + 1) * x->n_slots : (x->mtp && x->dec_overlap ? 3 : 2) * x->n_slots;   // state rows of each pool
    if (!why && x->n_rec)
    {
        // recurrent states (as alloc_states, zero): per layer the conv rows then the delta-net rows of every state row
        uint64_t cb = QML_CAST(uint64_t, conv_size(h)) * 4, sb = QML_CAST(uint64_t, ssm_size(h)) * 2;   // delta-net rows: bf16
        if (x->spec->layer == QML_SPEC_LAYER_NEMOTRON)
            sb = QML_CAST(uint64_t, h.ssm_d_state) * h.ssm_d_inner * 4;   // Nemotron-H Mamba2 (as qml_model_desc): fp32 [H][P][N]
        if (x->spec->layer == QML_SPEC_LAYER_WIDE)
        {
            // Mistral 5's gated delta product (as qml_model_desc): the conv over q, the steps keys and values; fp32 [key][value] states
            const uint64_t steps = QML_CAST(uint64_t, meta_num(x->m, "mistral5_gdp_steps", 1));
            cb = QML_CAST(uint64_t, h.ssm_d_conv - 1) * ((1 + steps) * h.ssm_n_group * h.ssm_d_state + steps * h.ssm_d_inner) * 4;
            sb = QML_CAST(uint64_t, h.ssm_d_state) * h.ssm_d_inner * 4;
        }
        const uint64_t per = (cb + sb) * n_rows;
        // --gpus: each layer's states on the GPU of its layer (its kernels read them there)
        const bool per_gpu = x->n_gpus > 1;
        if (!per_gpu && (cudaMalloc(&x->runner_rs, per * x->n_rec) != cudaSuccess || cudaMemset(x->runner_rs, 0, per * x->n_rec) != cudaSuccess))
        {
            cudaGetLastError();
            why = "recurrent states";
        }
        uint64_t at = 0;
        for (uint32_t l = 0; l < h.n_layer && !why; l++)
            if (x->L[l].rec)
            {
                layer_t & y = x->L[l];
                uint8_t * base = QML_PTR_CAST(uint8_t *, x->runner_rs) + at;
                if (per_gpu)
                {
                    void * p = nullptr;
                    if (cudaSetDevice(QML_CAST(int, x->layer_dev[l])) != cudaSuccess || cudaMalloc(&p, per) != cudaSuccess || cudaMemset(p, 0, per) != cudaSuccess)
                    {
                        cudaGetLastError();
                        why = "recurrent states";
                        break;
                    }
                    x->rs_gpu.push_back(p), base = QML_PTR_CAST(uint8_t *, p), at = 0;
                }
                y.rs_f32 = x->spec->layer == QML_SPEC_LAYER_WIDE || x->spec->layer == QML_SPEC_LAYER_NEMOTRON;
                y.runner_rs[0] = base, y.runner_rs[1] = y.runner_rs[0] + cb * n_rows;
                y.runner_rs_nb[0] = cb, y.runner_rs_nb[1] = sb;
                L[l].conv_state = QML_CAST(float *, QML_CAST(void *, y.runner_rs[0])), L[l].ssm_state = QML_CAST(float *, QML_CAST(void *, y.runner_rs[1]));
                at += per;
            }
        if (per_gpu)
            cudaSetDevice(0);
        x->rs_pos.assign(x->n_slots, 0);
        x->rs_owner.assign(x->n_slots, 0);
    }
    if (!why && h.ple_kind == QML_PLE_NGRAM)
    {
        // per-layer embedding of kind QML_PLE_NGRAM: per such layer (p-th in layer order) the multipliers (seed + 10007 p, SplitMix64,
        // odd), the tables' sizes (the (p tables + j + 1)-th prime after ple_vocab_base - 1) and first rows (int64), the slots' id
        // history (end-of-text ids) and conv history (zero) in runner_ple. Both are part of the stored state (ple_io) and
        // of a slot's copy; cuts and rewinds of a slot's state are still refused for such a model
        const uint32_t N = h.ple_ngram, T = (N - 1) * h.ple_heads, H = N - 1, nE = h.mhc_n_stream * h.n_embd;
        const uint64_t cst = QML_CAST(uint64_t, nE) * (h.ple_conv - 1) * N * 4 * n_rows;
        const uint64_t per = (N + 2 * QML_CAST(uint64_t, T)) * 8 + (QML_CAST(uint64_t, H) * n_rows * 4 + 255) / 256 * 256 + cst;
        // the layers with tables (hparams.ple_layer_mask when set)
        std::vector<bool> ple_on(h.n_layer, false);
        uint32_t n_ple = 0;
        for (uint32_t l = 0; l < h.n_layer; l++)
            if ((h.ple_layer_mask ? l < 64 && ((h.ple_layer_mask >> l) & 1) : true) && qml_model_find(mb, QML_ROLE_PLE_TABLE, QML_CAST(int32_t, l)) >= 0)
                ple_on[l] = true, n_ple++;
        // --gpus: each such layer's part on the GPU of its layer (ple_gpu)
        if (N < 2 || !h.ple_heads || !h.mhc_n_stream || h.ple_conv < 2 || !n_ple ||
            (x->n_gpus <= 1 && (cudaMalloc(&x->runner_ple, per * n_ple) != cudaSuccess || cudaMemset(x->runner_ple, 0, per * n_ple) != cudaSuccess)))
        {
            cudaGetLastError();
            why = "per-layer embedding tables";
        }
        uint32_t p = 0;
        for (uint32_t l = 0; l < h.n_layer && !why; l++)
        {
            if (!ple_on[l])
                continue;
            std::vector<int64_t> v(N + 2 * QML_CAST(size_t, T));
            const uint64_t half = std::max<uint64_t>(1, (0x7FFFFFFFFFFFFFFFull / std::max<uint64_t>(h.n_vocab, 1)) / 2);
            for (uint32_t i = 0; i < N; i++)
                v[i] = QML_CAST(int64_t, 2 * (splitmix_of(QML_CAST(uint64_t, h.ple_seed) + 10007ull * p + 0x9E3779B97F4A7C15ull * (i + 1)) % half) + 1);
            int64_t off = 0;
            for (uint32_t j = 0; j < T; j++)
            {
                v[N + j] = prime_after(QML_CAST(int64_t, h.ple_vocab_base) - 1, p * T + j + 1);
                v[N + T + j] = off;
                off += v[N + j];
            }
            uint8_t * b = QML_PTR_CAST(uint8_t *, x->runner_ple) + per * p;
            if (x->n_gpus > 1)
            {
                void * q = nullptr;
                if (cudaSetDevice(QML_CAST(int, x->layer_dev[l])) != cudaSuccess || cudaMalloc(&q, per) != cudaSuccess || cudaMemset(q, 0, per) != cudaSuccess)
                {
                    cudaGetLastError();
                    cudaFree(q);
                    why = "per-layer embedding tables";
                    break;
                }
                x->ple_gpu.push_back(q), b = QML_PTR_CAST(uint8_t *, q);
            }
            std::vector<int32_t> hist(QML_CAST(size_t, H) * n_rows, QML_CAST(int32_t, h.ple_eos));
            if (cudaMemcpy(b, v.data(), v.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(b + v.size() * 8, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                why = "per-layer embedding tables";
            L[l].ple_mult = QML_PTR_CAST(const int64_t *, b), L[l].ple_sizes = L[l].ple_mult + N, L[l].ple_offs = L[l].ple_sizes + T;
            L[l].ple_hist = QML_PTR_CAST(int32_t *, b + v.size() * 8);
            L[l].ple_conv_state = QML_PTR_CAST(float *, b + v.size() * 8 + (QML_CAST(uint64_t, H) * n_rows * 4 + 255) / 256 * 256);
            x->ple_hist_at.push_back(QML_PTR_CAST(uint8_t *, L[l].ple_hist)), x->ple_conv_at.push_back(QML_PTR_CAST(uint8_t *, L[l].ple_conv_state));
            x->ple_h_nb = QML_CAST(uint64_t, H) * 4, x->ple_c_nb = cst / n_rows;
            p++;
        }
        if (x->n_gpus > 1)
            cudaSetDevice(0);
    }
    if (!why && h.n_swa)
    {
        // sliding-window ring: a span-layout pool (qml_kv_pool) of R entries a slot, an entry the K and V rows (D x HKV F16)
        // of every ring layer that writes its KV, in layer order. Only address space is taken here; a slot's chunks are mapped
        // as its positions reach them (ring_back), from a budget of ring_bytes (0: every slot's whole ring), so a slot of a
        // short request holds its rows alone, not the whole ring
        const uint32_t R = h.swa_ring;
        uint64_t per = 0;                                       // bytes of one entry of every ring layer, K and V
        for (const layer_t & y : x->L)
            per += y.swa && y.writes_kv ? 2ull * y.D * y.HKV * 2 : 0;   // shared KV layers read their source's ring
        if (R % k_kv_pad || R <= h.n_swa)
            why = "sliding-window ring size";
        // --gpus: each GPU's pool holds its own ring layers' entries alone (perg: their bytes of an entry); GPU 0's is the pool
        // (2 x B200 Amazon Ergo: 6.56 GiB of ring on each GPU before, 2.87 / 3.69 GiB of it the other GPU's layers)
        std::vector<uint64_t> perg;
        if (x->n_gpus > 1)
        {
            perg.assign(x->n_gpus, 0);
            for (uint32_t l = 0; l < h.n_layer; l++)
                if (x->L[l].swa && x->L[l].writes_kv)
                    perg[x->layer_dev[l]] += 2ull * x->L[l].D * x->L[l].HKV * 2;
            if (!perg[0])
                perg.clear();                                   // no ring layer on GPU 0: one width (the mirrors below)
            // each width padded until R entries fill whole chunks of that GPU's pool (the kernels take a slot as R entries):
            // a pool of no budget on that GPU tells its stride and span; 8 KiB steps
            for (uint32_t g = 0; g < perg.size() && !why; g++)
            {
                if (!perg[g])
                    continue;
                uint64_t w = (perg[g] + 8191) / 8192 * 8192;
                for (int t = 0;; t++, w += 8192)
                {
                    qml_qkvf_geometry_t pg;
                    memset(&pg, 0, sizeof pg);
                    pg.bytes_per_token = w;
                    qml_kv_pool_params_t pq;
                    memset(&pq, 0, sizeof pq);
                    pq.n_slots = 1, pq.max_tokens = R, pq.budget_bytes = 0, pq.device = QML_CAST(int32_t, g), pq.chunk_mode = QML_KV_CHUNK_TOKEN_ALIGNED;
                    qml_kv_pool_t * probe = nullptr;
                    qml_kv_pool_stats_t qs{};
                    const bool made = qml_kv_pool_create(&pg, &pq, &probe) == QML_OK;
                    if (made)
                        qml_kv_pool_stats(probe, &qs);
                    qml_kv_pool_destroy(probe);
                    if (made && qs.token_stride == w && qs.span_bytes == QML_CAST(uint64_t, R) * w)
                        break;
                    if (t == 16)
                    {
                        perg.clear();                           // none found: one width (the mirrors below)
                        break;
                    }
                }
                if (!perg.empty())
                    perg[g] = w;
            }
            cudaSetDevice(QML_CAST(int, x->be->device_index));
        }
        const uint64_t per0 = perg.empty() ? per : perg[0];
        if (!why)
        {
            qml_qkvf_geometry_t g;
            memset(&g, 0, sizeof g);
            g.bytes_per_token = per0;
            qml_kv_pool_params_t pp;
            memset(&pp, 0, sizeof pp);
            pp.n_slots = x->n_slots;
            pp.max_tokens = R;
            pp.budget_bytes = x->ring_budget ? (x->ring_budget * per0 + per - 1) / per : per0 * R * x->n_slots;
            pp.device = QML_CAST(int32_t, x->be->device_index);
            pp.chunk_mode = QML_KV_CHUNK_TOKEN_ALIGNED;
            if (qml_kv_pool_create(&g, &pp, &x->ring_pool) != QML_OK)
                why = "sliding-window ring";
        }
        qml_kv_pool_stats_t rps{};
        if (!why)
        {
            qml_kv_pool_stats(x->ring_pool, &rps);
            // entry k of slot s at s * span + k * stride: the kernels take the slot stride as R entries
            if (!rps.chunks_total || rps.span_bytes != QML_CAST(uint64_t, R) * rps.token_stride)
                why = "sliding-window ring";
        }
        for (uint32_t g = 1; g < perg.size() && !why; g++)
        {
            if (!perg[g])
                continue;
            qml_kv_pool_stats_t ms{};
            if (qml_kv_pool_add_part(x->ring_pool, QML_CAST(int32_t, g), perg[g]) != QML_OK || !qml_kv_pool_on_device(x->ring_pool, QML_CAST(int32_t, g)))
                why = "--gpus: the sliding-window ring's pool on a GPU past 0";
            else if (qml_kv_pool_stats(qml_kv_pool_on_device(x->ring_pool, QML_CAST(int32_t, g)), &ms), !ms.chunks_total ||
                     ms.span_bytes != QML_CAST(uint64_t, R) * ms.token_stride)
                why = "--gpus: the sliding-window ring's pool on a GPU past 0";
        }
        if (!why && x->n_gpus > 1 && perg.empty())
        {
            // --gpus: the ring pool's mirror on each GPU past 0 (before any slot is bound), its bytes those of its ring layers in
            // an entry (from its first ring layer's K to the next GPU's first, the last GPU to the entry's end)
            std::vector<uint64_t> lo(x->n_gpus + 1, rps.token_stride);
            for (uint32_t g = x->n_gpus; g-- > 1;)
            {
                lo[g] = lo[g + 1];
                uint64_t at = 0;
                for (uint32_t l = 0; l < h.n_layer; l++)
                    if (x->L[l].swa && x->L[l].writes_kv)
                    {
                        if (x->layer_dev[l] == g)
                        {
                            lo[g] = at;
                            break;
                        }
                        at += 2ull * x->L[l].D * x->L[l].HKV * 2;
                    }
            }
            for (uint32_t g = 1; g < x->n_gpus && !why; g++)
                if (qml_kv_pool_add_device(x->ring_pool, QML_CAST(int32_t, g), lo[g], lo[g + 1]) != QML_OK ||
                    !qml_kv_pool_on_device(x->ring_pool, QML_CAST(int32_t, g)))
                    why = "--gpus: the sliding-window ring's mirror on a GPU past 0";
        }
        for (uint32_t s = 0; s < x->n_slots && !why; s++)
            if (qml_kv_pool_bind(x->ring_pool, s, 1) != QML_OK)       // one owner: a slot's sessions are told apart by rs_owner
                why = "sliding-window ring";
        if (!why)
        {
            x->runner_ring = QML_PTR_CAST(void *, qml_kv_pool_base(x->ring_pool));
            x->ring_stride = rps.token_stride, x->ring_span = rps.span_bytes;
        }
        std::vector<uint64_t> at(std::max<uint32_t>(1, x->n_gpus), 0);
        for (uint32_t l = 0; l < h.n_layer && !why; l++)
            if (x->L[l].swa && x->L[l].writes_kv)
            {
                layer_t & y = x->L[l];
                y.runner_ring_nb = QML_CAST(uint64_t, y.D) * y.HKV * 2;
                // --gpus: a layer of a GPU past 0 has its entries in that GPU's pool: its own width (perg), or the mirror of the
                // whole width (same offsets)
                const uint32_t dv = x->n_gpus > 1 ? x->layer_dev[l] : 0;
                qml_kv_pool_t * pl = dv ? qml_kv_pool_on_device(x->ring_pool, QML_CAST(int32_t, dv)) : x->ring_pool;
                qml_kv_pool_stats_t ps{};
                qml_kv_pool_stats(pl, &ps);
                uint64_t & o = at[perg.empty() ? 0 : dv];
                y.runner_ring[0] = QML_PTR_CAST(uint8_t *, qml_kv_pool_base(pl)) + o, y.runner_ring[1] = y.runner_ring[0] + y.runner_ring_nb;
                y.ring_stride = ps.token_stride, y.ring_span = ps.span_bytes;
                o += 2 * y.runner_ring_nb;
                L[l].ring_k = y.runner_ring[0], L[l].ring_v = y.runner_ring[1], L[l].ring_rb = y.ring_stride;
            }
        for (uint32_t l = 0; l < h.n_layer && !why; l++)
            if (x->L[l].swa && !x->L[l].writes_kv)
            {
                const qml_runner_layer_t & src = L[x->L[l].kv_src];
                L[l].ring_k = src.ring_k, L[l].ring_v = src.ring_v, L[l].ring_rb = src.ring_rb;
            }
        if (!why)
        {
            x->ring_r = R;
            x->ring_row.assign(x->n_slots, std::vector<int32_t>(R, -1));
            if (x->rs_pos.empty())
                x->rs_pos.assign(x->n_slots, 0), x->rs_owner.assign(x->n_slots, 0);
            qml_log(QML_LOG_INFO, "exec", "sliding-window ring: %u entries per slot (%.1f MiB each), %.1f MiB of memory mapped as positions reach it%s",
                    R, QML_CAST(double, per0 * R) / 1048576.0, QML_CAST(double, rps.chunks_total) * QML_CAST(double, rps.chunk_bytes) / 1048576.0,
                    perg.empty() ? "" : " (GPU 0; each GPU its own layers' entries)");
        }
    }
    // MoT generation layers (SenseNova U1, layers n_layer .. 2 n_layer - 1 of the file): each a copy of its language layer with
    // the generation weights of the same roles. Only a file with the generation final norm has them: a layer n_layer of
    // another file is its next-token prediction layer (Qwen3.5-0.8B GGUF blk.24, nextn_predict_layers), not read here
    std::vector<qml_runner_layer_t> G;
    const qml_runner_w_t out_norm_gen = runner_w(x, QML_ROLE_OUTPUT_NORM_GEN, -1);
    if (!why && out_norm_gen.data && qml_model_find(mb, QML_ROLE_ATTN_Q, QML_CAST(int32_t, h.n_layer)) >= 0)
    {
        G = L;
        for (uint32_t l = 0; l < h.n_layer && !why; l++)
        {
            const int32_t g = QML_CAST(int32_t, l + h.n_layer);
            qml_runner_layer_t & d = G[l];
            qml_runner_w_t * ws[] = { &d.attn_norm, &d.wq, &d.wk, &d.wv, &d.wo, &d.q_norm, &d.k_norm, &d.q_norm_hw, &d.k_norm_hw, &d.ffn_norm,
                                      &d.w_gate, &d.w_up, &d.w_down };
            const qml_tensor_role_t rs[] = { QML_ROLE_ATTN_NORM, QML_ROLE_ATTN_Q, QML_ROLE_ATTN_K, QML_ROLE_ATTN_V, QML_ROLE_ATTN_OUT,
                                             QML_ROLE_ATTN_Q_NORM, QML_ROLE_ATTN_K_NORM, QML_ROLE_ATTN_Q_NORM_HW, QML_ROLE_ATTN_K_NORM_HW,
                                             sp.ffn_norm_from_post ? QML_ROLE_ATTN_POST_NORM : QML_ROLE_FFN_NORM, QML_ROLE_FFN_GATE, QML_ROLE_FFN_UP,
                                             QML_ROLE_FFN_DOWN };
            for (size_t k = 0; k < sizeof ws / sizeof ws[0] && !why; k++)
            {
                const qml_runner_w_t w = runner_w(x, rs[k], g);
                if (ws[k]->data && !w.data)                    // the generation layer lacks a weight its language layer has
                    why = "generation layer weights";
                *ws[k] = w;
            }
            if (!why && (x->L[l].rec || x->mla || d.gate_exps.data || d.bq.data || d.sinks.data))
                why = "generation layers of a layer kind other than the dense attention layer";
        }
    }
    char fill_why[160] = "";
    qml_runner_model_t m;
    if (!why && !dec_model_fill(x, L, tok, out_norm, output, m, fill_why, sizeof fill_why))
        why = fill_why;
    if (!why && !G.empty())
        m.layers_gen = G.data(), m.out_norm_gen = out_norm_gen;
    if (!why && x->n_gpus > 1 && !G.empty())
        why = "--gpus: generation layers";
    if (!why && x->n_gpus > 1 && m.blk)
    {
        // --gpus: the identity block table on each GPU past 0 (the same rows: the mirrors' slots and spans are the pool's)
        const size_t tb = QML_CAST(size_t, x->n_slots) * m.blk_per_slot * 4;
        x->kv_blks.assign(x->n_gpus, nullptr);
        for (uint32_t g = 1; g < x->n_gpus && !why; g++)
            if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess || cudaMalloc(&x->kv_blks[g], tb) != cudaSuccess ||
                cudaMemcpyPeer(x->kv_blks[g], QML_CAST(int, g), x->kv_blk, 0, tb) != cudaSuccess)
            {
                cudaGetLastError();
                why = "--gpus: identity block table";
            }
        cudaSetDevice(0);
    }
    if (!why)
    {
        // the weights from the file straight into the arena (M1 parallel loader); --gpus: each tensor to its GPU
        qml_load_plan_t plan;
        qml_status_t st = qml_load_plan_build(mb, x->n_gpus > 1 ? x->layer_dev.data() : nullptr, &plan);
        if (st == QML_OK)
        {
            load_ctx_t lc = { &dst, &on_host, QML_CAST(int, x->be->device_index), x->n_gpus > 1 ? &tdev : nullptr };
            qml_loader_t * ld = nullptr;
            st = qml_loader_start(const_cast<qml_model_base_t *>(mb), &plan, load_dst, &lc, nullptr, &ld);
            if (st == QML_OK)
                st = qml_loader_wait(ld, -1);
            qml_loader_destroy(ld);
            qml_load_plan_free(&plan);
        }
        if (st != QML_OK)
            why = "weight load";
        else if (!wconv_run(x, tdev))
            why = "converted weights";
        else if (!dense_q8_run(x, q8, dst, tdev))
            why = "--image-dtype q8_0: the dense matrices to Q8_0 rows";
        else if (x->ba_regrouped && !regroup_ba(x, L))
            why = "beta / alpha rows";
        else if (!kvb_l.empty() && !split_kv_b(x, L, kvb_l))
            why = "attn_kv_b split";
        else if (!gu_l.empty() && !regroup_gate_up(x, gu_l))
            why = "experts' gate | up rows";
    }
    for (uint32_t g = 0; g < stage.size(); g++)
        if (stage[g])
        {
            if (x->n_gpus > 1)
                cudaSetDevice(QML_CAST(int, g));
            cudaFree(stage[g]);
            stage[g] = nullptr;
        }
    if (x->n_gpus > 1)
        cudaSetDevice(0);
    if (!why && x->n_gpus > 1)
    {
        // --gpus: a runner on each GPU with that GPU current, of its layers; its KV in the pool's mirror there, its identity
        // block table there. GPU 0 embeds the tokens (x->dec, whose expert cache alone lends: the vision encoder is on GPU 0); the
        // last gives the logits. The layer table L is the same for all: each layer's ring entries are on its own GPU already
        x->stages.assign(x->n_gpus, nullptr);
        for (uint32_t g = 0; g < x->n_gpus && !why; g++)
        {
            qml_runner_model_t mg = m;
            mg.layer_first = x->stage_first[g];
            mg.layer_end = g + 1 < x->n_gpus ? x->stage_first[g + 1] : 0;
            mg.expert_peer = x->expert_peer ? (g + 1) % x->n_gpus + 1 : 0;   // --expert-peer: the next GPU copies half
            if (g)
            {
                mg.pool = QML_PTR_CAST(void *, qml_kv_pool_base(qml_kv_pool_on_device(x->pool, QML_CAST(int32_t, g))));
                mg.blk = mg.blk ? x->kv_blks[g] : nullptr;
                mg.expert_lend_bytes = 0;
            }
            if (x->mtp && g + 1 == x->n_gpus)
            {
                // the MTP layer on the last GPU embeds the tokens drawn there: a copy of the token table on it
                const size_t nb = QML_CAST(size_t, m.tok_embd.nb1) * m.tok_embd.ne1;
                if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess || cudaMalloc(&x->mtp_tok, nb) != cudaSuccess ||
                    cudaMemcpyPeer(x->mtp_tok, QML_CAST(int, g), m.tok_embd.data, 0, nb) != cudaSuccess)
                {
                    cudaGetLastError();
                    why = "MTP: the token table's copy on the last GPU";
                    break;
                }
                mg.tok_embd.data = x->mtp_tok;
            }
            if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess || qml_runner_create(&mg, x->n_slots, &x->stages[g]) != QML_OK)
                why = "buffers";
        }
        cudaSetDevice(0);
        x->dec = x->stages[0];
    }
    // --draft-model with batch_invariant 1: a step checks a sequence's token and proposals as rows of one decode step
    else if (!why && qml_runner_create(&m, (x->batch_invariant || x->rs_rows) && x->dft_n ? std::max(x->n_slots, x->dft_n + 1) : x->n_slots, &x->dec) != QML_OK)
        why = "buffers";
    if (!why && x->expert_ram_slots)
        why = expert_put_all(x, mb);
    char pf_why[160] = "";
    if (!why && !dec_prefill_on(x, pf_why, sizeof pf_why))
    {
        if (x->spec->layer != QML_SPEC_LAYER_WIDE)
            why = pf_why;
        else                                                   // Mistral 5: passes by decode steps (steps_pass)
            qml_log(QML_LOG_INFO, "exec", "Mistral 5 passes by decode steps: %s", pf_why);
    }
    if (why)
    {
        snprintf(reason, reason_len, "%s", why);
        runner_close(x);
        return false;
    }
    qml_log(QML_LOG_INFO, "exec", "model on the runner: weights in one device arena (%.2f GB, %u tensors), KV %s", QML_CAST(double, total) / 1e9,
            mb->n_tensors, x->kv_blk ? "by identity blocks" : "by slot spans");
    if (htotal)
        qml_log(QML_LOG_INFO, "exec", "%s in pinned host memory (%.2f GB)",
                x->expert_host ? (x->ple_host && !x->ple_file ? "--expert-host, --ple-host: experts and n-gram tables" : "--expert-host: experts")
                               : x->ple_file ? "weights read in another type" : "--ple-host: n-gram tables", QML_CAST(double, htotal) / 1e9);
    if (x->ple_file)
        qml_log(QML_LOG_INFO, "exec", x->host_budget ? "--expert-host hybrid: n-gram rows read from the model file, a row cache, no pages kept"
                                                   : "--ple-host file: n-gram tables in the model file's mapping, their rows gathered by the host");
    return true;
}

//------------------------------------------------------------
//Func : dec_pass
//a pass the runner's decode path takes: every sequence one token with its logits, at most the path's sequences. With batch
//invariance no row of a prompt: whether a prompt's last piece is one row depends on where the passes before were cut, so on
//the requests beside it, and the prefill path's bits are not the decode step's
//  in: x; batch
// out: true when qml_runner_step runs it
//------------------------------------------------------------
bool dec_pass(const qml_exec * x, const qml_batch_t * batch)
{
    if (!x->dec || batch->n_seqs > x->n_slots)
        return false;
    for (uint32_t s = 0; s < batch->n_seqs; s++)
        if (batch->seqs[s].n_tokens != 1 || batch->seqs[s].want_logits != 1 || (x->batch_invariant && x->pf_on && batch->seqs[s].is_prefill))
            return false;
    return true;
}

//------------------------------------------------------------
//Func : pf_pass
//a pass the runner's prefill path takes (pf_on): each sequence wants its last token's logits,
//every token's (perplexity) or none (a pass without logits: none), at most the path's sequences
//  in: x; batch; logits — the caller wants logits
// out: true when qml_runner_prefill runs it
//------------------------------------------------------------
bool pf_pass(const qml_exec * x, const qml_batch_t * batch, bool logits)
{
    if (!x->pf_on || batch->n_seqs > std::min<uint32_t>(x->n_slots, QML_ATTENTION_SEQS_MAX))
        return false;
    for (uint32_t s = 0; s < batch->n_seqs; s++)
        if (batch->seqs[s].want_logits > (logits ? 2 : 0))
            return false;
    return true;
}

} // namespace
static qml_status_t stage_step(qml_exec * x, const qml_runner_seq_t * ds, uint32_t S, const float * tp, const int32_t * tk, const float * tpp,
                               const float * mp, const uint64_t * sd, int32_t * tokens, float * logits);
namespace {

//------------------------------------------------------------
//Func : steps_pass
//Mistral 5 stage 1: a pass as one-token decode steps (qml_runner_step), the sequences side by side, each sequence's last row's
//logits where it wants them; its recurrent states then stand after the pass (rs_pos)
//  in: x; batch (rows reserved by the caller); logits (out) — host [sequences with want_logits][n_vocab], or NULL
// out: QML_OK, QML_ERR (unsupported: every row's logits, input or hidden rows)
//------------------------------------------------------------
qml_status_t steps_pass(qml_exec * x, const qml_batch_t * batch, float * logits)
{
    const uint32_t S = batch->n_seqs, V = x->m->hparams.n_vocab;
    uint32_t n_max = 0;
    for (uint32_t s = 0; s < S; s++)
    {
        const qml_batch_seq_t & sq = batch->seqs[s];
        if (sq.want_logits > 1 || sq.full_attn || sq.gen || batch->n_rows || batch->n_hidden)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "Mistral 5 passes by steps: no logits of every row, input or hidden rows");
        n_max = std::max(n_max, sq.n_tokens);
    }
    const int64_t t0 = now_us();
    std::vector<qml_runner_seq_t> ds;
    std::vector<uint32_t> who;
    std::vector<float> lg;
    qml_status_t st = QML_OK;
    for (uint32_t i = 0; i < n_max && st == QML_OK; i++)
    {
        ds.clear(), who.clear();
        for (uint32_t s = 0; s < S; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            if (i >= sq.n_tokens)
                continue;
            const uint32_t pos = QML_CAST(uint32_t, sq.pos0) + i;
            ds.push_back({ batch->tokens[sq.tok_offset + i], QML_CAST(uint32_t, sq.slot), pos, QML_CAST(int32_t, pos) + sq.pos_delta, sq.think_off ? 1u : 0u, 0u, 0, 0u, 0u });
            who.push_back(s);
        }
        lg.resize(ds.size() * QML_CAST(size_t, V));
        st = x->n_gpus > 1 ? stage_step(x, ds.data(), QML_CAST(uint32_t, ds.size()), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, lg.data())
                           : qml_runner_step(x->dec, ds.data(), QML_CAST(uint32_t, ds.size()), lg.data());
        for (size_t k = 0; k < who.size() && st == QML_OK && logits; k++)
        {
            const qml_batch_seq_t & sq = batch->seqs[who[k]];
            if (sq.want_logits != 1 || i + 1 != sq.n_tokens)
                continue;
            uint32_t at = 0;                                   // its row: the sequences before it that want logits
            for (uint32_t s = 0; s < who[k]; s++)
                at += batch->seqs[s].want_logits == 1;
            std::copy(lg.begin() + QML_CAST(ptrdiff_t, k * V), lg.begin() + QML_CAST(ptrdiff_t, (k + 1) * V), logits + QML_CAST(size_t, at) * V);
        }
    }
    if (st != QML_OK)
        qml_log(QML_LOG_WARN, "exec", "pass of %u rows by decode steps: %s", batch->n_tokens, qml_last_error_detail());
    x->st.n_forward++;
    x->st.us_compute += now_us() - t0;
    for (uint32_t s = 0; s < S && x->n_rec; s++)
    {
        const qml_batch_seq_t & sq = batch->seqs[s];
        x->rs_pos[QML_CAST(size_t, sq.slot)] = st == QML_OK ? sq.pos0 + QML_CAST(int32_t, sq.n_tokens) : -1;
        if (st == QML_OK)
            x->rs_owner[QML_CAST(size_t, sq.slot)] = sq.owner_hash;
    }
    return st;
}
} // namespace

//------------------------------------------------------------
//Func : forward_split
//a batch whose sequences are longer than one pass may write with a sliding-window ring: each sequence alone,
//in pieces of at most `limit` tokens (the sequences do not depend on each other); logits as the batch asks.
//Input rows (image rows) go with the piece that holds them: a piece ends before a block of input rows it could not
//hold whole (the rows of one image attend each other, so a block is never cut). A block longer than `limit` fits no
//pass: the request is refused with the sizes
//  in: x — executor; batch — tokens and sequences; logits (out) — as qml_exec_forward; limit — tokens per pass
// out: as qml_exec_forward
//------------------------------------------------------------
static qml_status_t forward_split(qml_exec * x, const qml_batch_t * batch, float * logits, uint32_t limit)
{
    const size_t nv = x->m->hparams.n_vocab;
    size_t out = 0;
    std::vector<qml_batch_rows> rows;
    for (uint32_t s = 0; s < batch->n_seqs; s++)
    {
        const qml_batch_seq_t & sq = batch->seqs[s];
        for (uint32_t c = 0; c < sq.n_tokens;)
        {
            const uint32_t t0 = sq.tok_offset + c;
            uint32_t t1 = sq.tok_offset + std::min(sq.n_tokens, c + limit);
            for (uint32_t i = 0; i < batch->n_rows; i++)
            {
                const qml_batch_rows & b = batch->rows[i];
                if (b.row < t1 && b.row + b.n > t1)             // the block crosses the piece's end: the piece ends before it
                    t1 = b.row;
            }
            if (t1 <= t0)
            {
                uint32_t n = 0;
                for (uint32_t i = 0; i < batch->n_rows; i++)
                    if (batch->rows[i].row == t0)
                        n = batch->rows[i].n;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED),
                                     "an image of %u rows does not fit a pass of the sliding-window ring (%u rows): raise --prefill-batch to "
                                     "at least %u (the ring holds the window, a pass and 256 rows)", n, limit, (n + 255) / 256 * 256);
            }
            rows.clear();
            for (uint32_t i = 0; i < batch->n_rows; i++)
                if (batch->rows[i].row >= t0 && batch->rows[i].row < t1)
                    rows.push_back(batch->rows[i]);
            qml_batch_seq_t p = sq;
            p.pos0 = sq.pos0 + QML_CAST(int32_t, c);
            p.tok_offset = t0;
            p.n_tokens = t1 - t0;
            p.own_rows = sq.own_rows ? sq.own_rows : sq.n_tokens;
            p.is_prefill = p.n_tokens > 1 || !rows.empty();
            const bool last = c + p.n_tokens == sq.n_tokens;
            p.want_logits = sq.want_logits == 2 ? 2 : sq.want_logits == 1 && last ? 1 : 0;
            qml_batch_t b{};
            b.tokens = batch->tokens, b.seqs = &p, b.n_tokens = p.n_tokens, b.n_seqs = 1;
            b.rows = rows.empty() ? nullptr : rows.data(), b.n_rows = QML_CAST(uint32_t, rows.size());
            qml_status_t st = qml_exec_forward(x, &b, logits && p.want_logits ? logits + out * nv : nullptr);
            if (st != QML_OK)
                return st;
            out += p.want_logits == 2 ? p.n_tokens : p.want_logits;
            c += p.n_tokens;
        }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : forward_parts
//a batch of more sequences than one pass's attention takes: consecutive parts of at most `limit` sequences, each a pass
//of its own (the sequences do not depend on each other); logits, row and hidden outputs and drawn tokens as the batch asks
//  in: x — executor; batch — tokens and sequences (token ranges consecutive); logits (out) — as qml_exec_forward;
//      limit — sequences per pass
// out: as qml_exec_forward
//------------------------------------------------------------
static qml_status_t forward_parts(qml_exec * x, const qml_batch_t * batch, float * logits, uint32_t limit)
{
    const size_t nv = x->m->hparams.n_vocab;
    size_t out = 0;
    std::vector<qml_batch_rows> rows, hid;
    for (uint32_t s0 = 0; s0 < batch->n_seqs; s0 += limit)
    {
        const uint32_t n = std::min(limit, batch->n_seqs - s0);
        const uint32_t t0 = batch->seqs[s0].tok_offset, t1 = batch->seqs[s0 + n - 1].tok_offset + batch->seqs[s0 + n - 1].n_tokens;
        rows.clear(), hid.clear();
        for (uint32_t i = 0; i < batch->n_rows; i++)
            if (batch->rows[i].row >= t0 && batch->rows[i].row < t1)
                rows.push_back(batch->rows[i]);
        for (uint32_t i = 0; i < batch->n_hidden; i++)
            if (batch->hidden[i].row >= t0 && batch->hidden[i].row < t1)
                hid.push_back(batch->hidden[i]);
        qml_batch_t b{};
        b.tokens = batch->tokens, b.seqs = batch->seqs + s0, b.n_tokens = t1 - t0, b.n_seqs = n;
        b.rows = rows.empty() ? nullptr : rows.data(), b.n_rows = QML_CAST(uint32_t, rows.size());
        b.hidden = hid.empty() ? nullptr : hid.data(), b.n_hidden = QML_CAST(uint32_t, hid.size());
        b.sampling = batch->sampling ? batch->sampling + s0 : nullptr;
        b.tokens_out = batch->tokens_out ? batch->tokens_out + s0 : nullptr;
        b.drafts_out = batch->drafts_out ? batch->drafts_out + s0 : nullptr;
        b.drafts_in = batch->drafts_in ? batch->drafts_in + s0 : nullptr;
        b.accepted_out = batch->accepted_out ? batch->accepted_out + s0 : nullptr;
        b.while_busy = batch->while_busy, b.while_busy_arg = batch->while_busy_arg;
        qml_status_t st = qml_exec_forward(x, &b, logits ? logits + out * nv : nullptr);
        if (st != QML_OK)
            return st;
        for (uint32_t s = s0; s < s0 + n; s++)                     // logits rows this part wrote (a drawn or deferred row has none)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            out += sq.want_logits == 2 ? sq.n_tokens : sq.want_logits == 1 && !(batch->tokens_out && batch->tokens_out[s] != -2) ? 1 : 0;
        }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : seq_has_rows
//  in: batch; q — one of its sequences
// out: true when input rows (an image) lie in the sequence's tokens
//------------------------------------------------------------
static bool seq_has_rows(const qml_batch_t * batch, const qml_batch_seq_t & q)
{
    for (uint32_t i = 0; i < batch->n_rows; i++)
        if (batch->rows[i].row >= q.tok_offset && batch->rows[i].row < q.tok_offset + q.n_tokens)
            return true;
    return false;
}

//------------------------------------------------------------
//Func : seq_rows_to
//the input rows in a sequence's tokens, for a batch where these tokens start at another place
//  in: batch; q — one of its sequences; at — its first token in the other batch; rows (out) — appended
// out: none
//------------------------------------------------------------
static void seq_rows_to(const qml_batch_t * batch, const qml_batch_seq_t & q, uint32_t at, std::vector<qml_batch_rows> & rows)
{
    for (uint32_t i = 0; i < batch->n_rows; i++)
        if (batch->rows[i].row >= q.tok_offset && batch->rows[i].row < q.tok_offset + q.n_tokens)
        {
            rows.push_back(batch->rows[i]);
            rows.back().row = batch->rows[i].row - q.tok_offset + at;
        }
}

//------------------------------------------------------------
//Func : ring_prepare
//places a sequence's new rows in its slot's sliding-window ring, a fixed page pool: row k
//at entry k mod R, found by that one computation (no search, no free list, no row moved). The window of the first query
//(rows pos0 - n_swa + 1 .. pos0 - 1) must be in the ring, and the window and the pass must fit it (the scheduler cuts
//passes to R - n_swa rows). The attention (the engine's, or ggml's with the ring mask) reads all R entries of the slot
//  in: x — executor; slot; pos0, n — rows of the pass
//  in: out (out) — entry per new row; n_ring (out) — entries to attend (R); base (out) — first of them (0); contig (out) —
//      false (the entries are not in position order)
// out: QML_OK, QML_ERR_INVALID_ARG (window rows missing, or more rows than the ring has room for)
//------------------------------------------------------------
static qml_status_t ring_prepare(qml_exec * x, uint32_t slot, uint32_t pos0, uint32_t n, std::vector<int64_t> & out, uint32_t * n_ring,
                          uint32_t * base, bool * contig)
{
    std::vector<int32_t> & rr = x->ring_row[slot];
    const uint32_t w = x->m->hparams.n_swa, R = x->ring_r;
    if (pos0 == 0)
    {
        std::fill(rr.begin(), rr.end(), -1);
        qml_kv_pool_set_used(x->ring_pool, slot, 0);           // a new sequence: chunks past its rows may go to other slots
    }
    const int64_t lo = std::max<int64_t>(0, QML_CAST(int64_t, pos0) - w + 1);
    for (int64_t k = lo; k < QML_CAST(int64_t, pos0); k++)
        if (rr[QML_CAST(size_t, k % R)] != QML_CAST(int32_t, k))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "slot %u: sliding-window ring lacks row %lld of [%lld, %u)", slot,
                                 QML_CAST(long long, k), QML_CAST(long long, lo), pos0);
    if (QML_CAST(uint64_t, n) + QML_CAST(size_t, pos0 - lo) > R)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "slot %u: %u rows past a window of %lld for a ring of %u", slot, n,
                             QML_CAST(long long, pos0 - lo), R);
    // memory for the entries the pass writes and the attention reads: up to its last row, a step queued ahead (three rows
    // more: an MTP check) and the 128-row tile it falls in (the kernels read whole tiles of keys)
    const qml_status_t bst = ring_back(x, slot, (pos0 + n + 3 + 127) / 128 * 128);
    if (bst != QML_OK)
        return qml_error_set(bst, "slot %u: sliding-window ring: %s", slot, qml_last_error_detail());
    for (int32_t & r : rr)
        if (r >= QML_CAST(int32_t, pos0))
            r = -1;                                                  // stale: computed again now
    out.resize(n);
    for (uint32_t i = 0; i < n; i++)
    {
        const uint32_t e = (pos0 + i) % R;
        out[i] = e;
        rr[e] = QML_CAST(int32_t, pos0 + i);
    }
    *n_ring = R;
    *base = 0;
    *contig = false;
    return QML_OK;
}

//------------------------------------------------------------
//Func : ds41_forward
//a forward batch on the DeepSeek-V4.1 executor: every sequence's rows (decode rows together, longer ones in passes of its
//pass size), the logits of the sequences that want them packed in batch order. A decode row whose sampling is greedy
//without banned tokens (temperature <= 0, no block_char_china / block_char_other) takes its argmax from the GPU as
//tokens_out (as the standalone program decodes); with ignore_eos an end-of-generation argmax goes back to the host draw (logits). The
//one-token rows' logits are copied back only when a row needs them; tokens_out stays -2 for the rows drawn on the host
//  in: x; batch; logits (out) — NULL: none wanted (a restore's prefill)
// out: QML_OK, or the executor's error
//------------------------------------------------------------
static qml_status_t ds41_forward(qml_exec_t * x, const qml_batch_t * batch, float * logits)
{
    const uint32_t S = batch->n_seqs;
    if (!S || S > x->n_slots)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "%u sequences (1..%u)", S, x->n_slots);
    const auto t0 = std::chrono::steady_clock::now();
    // the pool's rows of each sequence mapped as the runner does (its bookkeeping: captures and restores copy them)
    for (uint32_t i = 0; i < S; i++)
    {
        const qml_batch_seq_t & b = batch->seqs[i];
        const qml_status_t st = qml_kv_pool_reserve(x->pool, QML_CAST(uint32_t, b.slot), QML_CAST(uint32_t, b.pos0) + b.n_tokens);
        if (st != QML_OK)
            return st;
    }
    std::vector<deepseek41_seq_t> q(S);
    for (uint32_t i = 0; i < S; i++)
    {
        const qml_batch_seq_t & b = batch->seqs[i];
        q[i].slot = b.slot, q[i].pos0 = b.pos0, q[i].n = QML_CAST(int, b.n_tokens), q[i].tokens = batch->tokens + b.tok_offset;
        q[i].keep_start = b.answer_back && b.n_tokens > 1;   // a session's prompt end: the answer starts after it
    }
    const size_t V = QML_CAST(size_t, deepseek41_vocab());
    std::vector<float> all(S * V);
    std::vector<int32_t> ids(S, -1);
    // greedy rows drawn from the GPU argmax; the one-token rows' logits are wanted when one of them is not (or may not be)
    std::vector<uint8_t> pick(S, 0);
    bool dec_logits = false;
    for (uint32_t i = 0; i < S; i++)
    {
        const qml_batch_seq_t & b = batch->seqs[i];
        if (b.n_tokens != 1 || !b.want_logits)
            continue;
        const qml_sampling_params_t * sp = batch->sampling && batch->tokens_out ? batch->sampling[i] : nullptr;
        pick[i] = sp && sp->temperature <= 0.0f && !sp->block_char_china && !sp->block_char_other;
        dec_logits = dec_logits || !pick[i] || (sp && sp->ignore_eos);
    }
    std::string err;
    const uint32_t nd = batch->n_drafts;
    if (nd > 1 && batch->drafts_out)
    {
        for (uint32_t j = 0; j < S * nd; j++)
            batch->drafts_out[j] = -1;
        if (batch->accepted_out)
            for (uint32_t j = 0; j < S * nd; j++)
                batch->accepted_out[j] = -1;
        // DSpark (--mtp-tokens 5): one sequence's greedy decode row with the drafts of the step before in one verification pass
        const qml_batch_seq_t & b = batch->seqs[0];
        if (S == 1 && b.n_tokens == 1 && b.want_logits && pick[0] && !batch->sampling[0]->ignore_eos && batch->accepted_out && nd < 16)
        {
            const qml_status_t st = qml_kv_pool_reserve(x->pool, QML_CAST(uint32_t, b.slot), QML_CAST(uint32_t, b.pos0) + 1 + nd);
            if (st != QML_OK)
                return st;
            int32_t idv[16];
            if (deepseek41_spec_step(b.slot, b.pos0, batch->tokens[b.tok_offset], batch->drafts_in, idv, batch->drafts_out, err) != 0)
            {
                x->ds_pos[QML_CAST(size_t, b.slot)] = -1;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "%s", err.c_str());
            }
            uint32_t na = 0;
            for (uint32_t j = 0; j < nd; j++)
            {
                batch->accepted_out[j] = idv[1 + j];
                na += idv[1 + j] >= 0 ? 1u : 0u;
            }
            batch->tokens_out[0] = idv[0];
            x->ds_owner[QML_CAST(size_t, b.slot)] = b.owner_hash;
            x->ds_pos[QML_CAST(size_t, b.slot)] = b.pos0 + 1 + QML_CAST(int32_t, na);
            x->st.n_forward++;
            x->st.us_compute += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
            return QML_OK;
        }
    }
    if (deepseek41_forward(q.data(), QML_CAST(int, S), all.data(), ids.data(), dec_logits, err) != 0)
    {
        for (uint32_t i = 0; i < S; i++)               // the slots of this batch hold no known history now
            if (batch->seqs[i].slot >= 0 && QML_CAST(uint32_t, batch->seqs[i].slot) < x->n_slots)
                x->ds_pos[QML_CAST(size_t, batch->seqs[i].slot)] = -1;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "%s", err.c_str());
    }
    size_t k = 0;
    for (uint32_t i = 0; i < S; i++)
    {
        const qml_batch_seq_t & b = batch->seqs[i];
        x->ds_owner[QML_CAST(size_t, b.slot)] = b.owner_hash;
        x->ds_pos[QML_CAST(size_t, b.slot)] = b.pos0 + QML_CAST(int32_t, b.n_tokens);
        if (pick[i] && ids[i] >= 0 && batch->sampling[i]->ignore_eos)
            for (uint32_t e = 0; e < x->m->vocab.n_eog && pick[i]; e++)
                pick[i] = x->m->vocab.eog_ids[e] != ids[i];  // an end of generation the request ignores: the host draws
        if (pick[i] && ids[i] >= 0)
            batch->tokens_out[i] = ids[i];
        else if (b.want_logits && logits)
            memcpy(logits + k++ * V, all.data() + i * V, V * sizeof(float));
    }
    x->st.n_forward++;
    x->st.us_compute += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    return QML_OK;
}

//------------------------------------------------------------
//Func : stage_step
//qml_serve --gpus: a decode step over the GPUs' runners in layer order, in parts of at most QML_TENSOR_MV_MAX_S sequences
//(one step of each runner: a runner runs a larger call as consecutive steps, and the hidden rows it hands on would then be
//the last step's alone). GPU g > 0 takes the rows of GPU g - 1 after that one's call returned; the last GPU draws the tokens
//or gives the logits, the calls of the others end after their layers. The last GPU's call waits for its step, and its step
//waited for every GPU before it, so every GPU is done with the rows when this returns
//  in: x; ds, S — the step's sequences; tp, tk, tpp, mp, sd — sampling [S], or NULL (logits)
//  in: tokens (out) — [S] the ids (with sampling; MTP: [3 S] as qml_runner_step_tokens); logits (out) — [S][n_vocab] (without)
// out: QML_OK or the first failing call's status (device 0 current again)
//------------------------------------------------------------
static qml_status_t stage_step(qml_exec * x, const qml_runner_seq_t * ds, uint32_t S, const float * tp, const int32_t * tk, const float * tpp,
                               const float * mp, const uint64_t * sd, int32_t * tokens, float * logits)
{
    const size_t nv = x->m->hparams.n_vocab;
    const uint32_t part = x->mtp ? QML_TENSOR_MV_MAX_S / 2 : QML_TENSOR_MV_MAX_S;   // (an MTP check: two rows a sequence)
    if (tp && x->dec_overlap && (!x->mtp || ds[0].has_draft))   // (MTP without drafts, beside a prefill pass: one step at a time)
        return qml_runner_step_stages(x->stages.data(), x->n_gpus, ds, S, tp, tk, tpp, mp, sd, tokens);
    const uint32_t k = x->mtp ? 3 : 1;                      // MTP: the ids, proposals and draft rows' ids (qml_runner_step_tokens)
    std::vector<int32_t> scratch(QML_CAST(size_t, std::min(S, part)) * k), got(scratch.size());   // a GPU before the last draws none
    qml_status_t st = QML_OK;
    for (uint32_t s0 = 0; s0 < S && st == QML_OK; s0 += part)
    {
        const uint32_t n = std::min(part, S - s0);
        for (uint32_t g = 0; g < x->n_gpus && st == QML_OK; g++)
        {
            const bool last = g + 1 == x->n_gpus;
            if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess)
            {
                st = qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: GPU %u: %s", g, cudaGetErrorString(cudaGetLastError()));
                break;
            }
            if (g)
            {
                void * ev = nullptr;
                const float * rows = qml_runner_hand_out(x->stages[g - 1], 0, &ev);
                qml_runner_hand_in(x->stages[g], rows, QML_CAST(int32_t, g - 1), ev);
            }
            st = tp ? qml_runner_step_tokens(x->stages[g], ds + s0, n, tp + s0, tk + s0, tpp + s0, mp + s0, sd + s0, last ? got.data() : scratch.data())
                    : qml_runner_step(x->stages[g], ds + s0, n, logits + s0 * nv);
        }
        for (uint32_t j = 0; j < k && tp && st == QML_OK; j++)
            std::copy(got.begin() + j * n, got.begin() + (j + 1) * n, tokens + j * S + s0);
    }
    cudaSetDevice(0);
    return st;
}

//------------------------------------------------------------
//Func : stage_pass_one
//qml_serve --gpus: a prefill pass over the GPUs' runners in layer order, each call with the same arguments (GPU g > 0 takes
//the rows of GPU g - 1 after that one's call returned); the last GPU gives the logits, hidden rows and drawn tokens, the
//calls of the others end after their layers (their drawn-token list a copy: a call marks it). Then the last GPU's work is
//waited for: the next call of a GPU writes the rows the GPU after it copies, and nothing else orders it after that copy
//  in: x; tokens, ps, S, logits, rows, n_rows, hid, n_hid, tp, tk, tpp, mp, sd, out — as qml_runner_prefill_out (input rows go to
//      GPU 0, whose first layer reads them)
// out: QML_OK or the first failing call's status (device 0 current again)
//------------------------------------------------------------
static qml_status_t stage_pass_one(qml_exec * x, const int32_t * tokens, const qml_runner_pass_seq_t * ps, uint32_t S, float * logits,
                               const qml_runner_rows_t * rows, uint32_t n_rows, const qml_runner_hidden_t * hid, uint32_t n_hid, const float * tp, const int32_t * tk, const float * tpp,
                               const float * mp, const uint64_t * sd, int32_t * out)
{
    std::vector<int32_t> part;
    qml_status_t st = QML_OK;
    for (uint32_t g = 0; g < x->n_gpus && st == QML_OK; g++)
    {
        const bool last = g + 1 == x->n_gpus;
        if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess)
        {
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: GPU %u: %s", g, cudaGetErrorString(cudaGetLastError()));
            break;
        }
        if (g)
        {
            void * ev = nullptr;
            const float * h = qml_runner_hand_out(x->stages[g - 1], 1, &ev);
            qml_runner_hand_in(x->stages[g], h, QML_CAST(int32_t, g - 1), ev);
        }
        if (out && !last)
            part.assign(out, out + S);
        st = qml_runner_prefill_out(x->stages[g], tokens, ps, S, logits, g ? nullptr : rows, g ? 0u : n_rows, hid, n_hid, tp, tk, tpp, mp, sd, last ? out : out ? part.data() : nullptr);
    }
    if (st == QML_OK && (cudaSetDevice(QML_CAST(int, x->n_gpus - 1)) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess))
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: the last GPU: %s", cudaGetErrorString(cudaGetLastError()));
    cudaSetDevice(0);
    return st;
}

// rows of a part of a prefill pass over two GPUs (stage_pass): one call of the latent MoE's grouped int8 matmuls (runner
// k_pf_wide_moe_rows); parts end on multiples of k_stage_part_align positions, the chunk size of the chunked kernels
static const uint32_t k_stage_part_rows = 1024, k_stage_part_align = 64;

namespace
{
//------------------------------------------------------------
//Func : moe_block_bytes_of
//GPU memory of the expert block of qml_tensor_moe_ffn for a pass of rows rows (an upper bound): the used experts' padded
//rows (less than twice the rows and 8 per expert), their outputs, the experts converted to bf16 unless they are BF16
//  in: m — model; rows
// out: bytes (0: no experts)
//------------------------------------------------------------
uint64_t moe_block_bytes_of(const qml_model_base_t * m, uint32_t rows)
{
    const qml_hparams_t & h = m->hparams;
    if (!h.n_expert)
        return 0;
    const uint64_t E = h.n_embd, K = std::max<uint32_t>(h.n_expert_used, 1);
    const uint64_t F = h.n_ff_exp ? h.n_ff_exp : h.n_ff, slots = QML_CAST(uint64_t, rows) * K, R = 2 * slots + 8 * QML_CAST(uint64_t, h.n_expert);
    uint64_t b = R * E * 2 + R * std::max(2 * F, E) * 4 + R * 4 + slots * 4;   // x, c, expert of a row, weights
    bool bf16 = true;
    for (uint32_t i = 0; i < m->n_tensors; i++)
        if ((strstr(m->tensors[i].name, "_exps.") || strstr(m->tensors[i].name, ".experts.")) && m->tensors[i].dtype != QML_DTYPE_BF16)
            bf16 = false;
    if (!bf16)
        b += std::min<uint64_t>(h.n_expert, slots) * 2 * F * E * 2;   // the used experts converted to bf16
    return b;
}
} // namespace

//------------------------------------------------------------
//Func : qml_exec_pass_bytes
//------------------------------------------------------------
uint64_t qml_exec_pass_bytes(const qml_model_base_t * m, uint32_t rows, bool block)
{
    const qml_hparams_t & h = m->hparams;
    const uint64_t T = (rows + 255) / 256 * 256, E = h.n_embd, K = std::max<uint32_t>(h.n_expert_used, 1);
    const uint64_t hd = std::max({ h.head_dim_k, h.head_dim_v, h.head_dim_k_mla, h.head_dim_v_mla, h.head_dim_k_swa, h.n_lora_kv + h.n_rot });
    const uint64_t HQD = QML_CAST(uint64_t, h.n_head) * hd, C = 2 * HQD + 2 * QML_CAST(uint64_t, std::max(h.n_head_kv, h.n_head_kv_swa)) * hd;
    const uint64_t HkS = QML_CAST(uint64_t, h.ssm_n_group) * h.ssm_d_state, DI = h.ssm_d_inner, CH = DI + 2 * HkS;
    uint64_t b = T * E * 4 * 4                                        // pf_h, pf_x, pf_t; shared expert pf_sh
                 + T * std::max(C, CH) * 4 + T * std::max(HQD, DI) * 4  // pf_c, pf_o
                 + (T + 2048) * HQD * 2 + T * HQD * 2                 // pf_qh (one cuDNN piece more), pf_gate
                 + T * K * 8 + T * std::max<uint32_t>(h.n_expert, 1) * 4 + T * 32;
    if (DI)
        b += T * (CH + 2 * HkS + DI + 4 * QML_CAST(uint64_t, h.ssm_dt_rank)) * 4;   // recurrent layers
    bool g4x = false;                                                 // Gemma 4: a dense FFN beside the experts
    for (uint32_t i = 0; i < m->n_tensors && !g4x; i++)
        g4x = strstr(m->tensors[i].name, "pre_ffw_norm_2") != nullptr;
    if (!h.n_expert || h.n_layer_dense_lead || g4x)
        b += T * QML_CAST(uint64_t, h.n_ff) * 8;                               // dense FFN gate and up rows
    if (g4x)
        b += T * E * 8;                                               // its expert rows and expert sum (pf_g4)
    if (h.n_embd_per_layer)
        b += T * QML_CAST(uint64_t, h.n_layer) * h.n_embd_per_layer * 8;       // per-layer embeddings (Gemma 4 E2B / E4B): pf_ple, pf_ple_e
    uint64_t wb = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++)
    {
        const qml_tensor_desc_t & t = m->tensors[i];
        // (not the n-gram tables of a per-layer embedding: rows are looked up, never converted; GGUF qwen4exp puts them on a layer)
        if (t.n_dims == 2 && t.layer >= 0 && t.dtype != QML_DTYPE_BF16 && t.dtype != QML_DTYPE_F32 && t.role != QML_ROLE_PLE_TABLE)
            wb = std::max<uint64_t>(wb, QML_CAST(size_t, t.ne[0] * t.ne[1] * 2));
    }
    b += wb;
    if (rows >= 4096 || block)
        b += moe_block_bytes_of(m, rows);
    if (h.n_expert)
    {
        // the decode expert kernel's workspace of the grouped calls (calls of the pass's rows up to 2,048: per (token, expert)
        // the int8 input row, the gate / up sums, the activations and the down output; about 300 MB for Qwen3.5-35B-A3B)
        const uint64_t F = h.n_ff_exp ? h.n_ff_exp : h.n_ff, pairs = std::min<uint64_t>(T, 2048) * K;
        b += pairs * (E * 6 + F * 14) + (8ull << 20);
    }
    return b + (256ull << 20);
}

//------------------------------------------------------------
//Func : qml_exec_pass_rows
//------------------------------------------------------------
uint32_t qml_exec_pass_rows(const qml_model_base_t * m, uint32_t n_gpus, uint32_t rows)
{
    return m && n_gpus == 2 && meta_num(m, "mistral5_streams", 0) > 0 ? std::min(rows, k_stage_part_rows) : rows;
}

//------------------------------------------------------------
//Func : stage_pass
//qml_serve --gpus: a prefill pass over the GPUs. With two GPUs a Mistral 5 pass of more than k_stage_part_rows rows runs in
//parts, each as a pass of its own (a sequence's rows in several parts one after another): GPU 0 takes part c + 1 while GPU 1
//runs part c. Other passes in one piece (stage_pass_one).
//  in: as stage_pass_one
// out: QML_OK or the first failing call's status (device 0 current again)
//------------------------------------------------------------
static qml_status_t stage_pass(qml_exec * x, const int32_t * tokens, const qml_runner_pass_seq_t * ps, uint32_t S, float * logits,
                               const qml_runner_rows_t * rows, uint32_t n_rows, const qml_runner_hidden_t * hid, uint32_t n_hid, const float * tp, const int32_t * tk, const float * tpp,
                               const float * mp, const uint64_t * sd, int32_t * out)
{
    struct part_t
    {
        std::vector<qml_runner_pass_seq_t> seqs;
        std::vector<uint32_t>              from;               // the pass's sequence of each
        uint32_t                           at = 0, rows = 0;   // its tokens in the pass
        size_t                             lg = 0;             // rows of logits the parts before it give
        const float *                      h = nullptr;        // GPU 0's rows and their event
        void *                             ev = nullptr;
    };
    uint32_t T = 0;
    for (uint32_t s = 0; s < S; s++)
        T += ps[s].n_tokens;
    if (qml_exec_pass_rows(x->m, x->n_gpus, T) == T)
        return stage_pass_one(x, tokens, ps, S, logits, rows, n_rows, hid, n_hid, tp, tk, tpp, mp, sd, out);
    for (uint32_t s = 0; s < S && out; s++)
        if (ps[s].want_logits == 2)
        {
            std::fill(out, out + S, -2);                        // every row's logits wanted: no token drawn on the GPU (as the runner's call)
            out = nullptr;
        }
    std::vector<part_t> parts(1);
    uint32_t at = 0;
    size_t lg = 0;
    for (uint32_t s = 0; s < S; s++)
        for (uint32_t done = 0; done < ps[s].n_tokens;)
        {
            const uint32_t left = ps[s].n_tokens - done, p0 = ps[s].pos0 + done;
            uint32_t n = std::min(left, k_stage_part_rows - parts.back().rows);
            if (n < left)
                n = std::max((p0 + n) / k_stage_part_align * k_stage_part_align, p0) - p0;
            if (!n)
            {
                parts.emplace_back();
                parts.back().at = at, parts.back().lg = lg;
                continue;
            }
            part_t & p = parts.back();
            qml_runner_pass_seq_t q = ps[s];
            q.pos0 = p0, q.n_tokens = n, q.rope_pos0 += QML_CAST(int32_t, done);
            if (n < left && q.want_logits == 1)
                q.want_logits = 0;
            p.seqs.push_back(q), p.from.push_back(s), p.rows += n;
            lg += q.want_logits == 2 ? n : q.want_logits && !(out && out[s] != -2) ? 1 : 0;   // (a token drawn on the GPU: no logits to the host)
            done += n, at += n;
        }
    const uint32_t C = QML_CAST(uint32_t, parts.size());
    qml_status_t st = QML_OK;
    // GPU g's call for part c: the sampling arguments and drawn tokens of its sequences
    auto run = [&](uint32_t g, uint32_t c)
    {
        part_t & p = parts[c];
        const uint32_t n = QML_CAST(uint32_t, p.seqs.size());
        std::vector<float> a(n), b(n), e(n);
        std::vector<int32_t> k(n), o(n, -2);
        std::vector<uint64_t> z(n);
        for (uint32_t i = 0; i < n && out; i++)
        {
            const uint32_t s = p.from[i];
            a[i] = tp[s], k[i] = tk[s], b[i] = tpp[s], e[i] = mp[s], z[i] = sd[s], o[i] = p.seqs[i].want_logits ? out[s] : -2;
        }
        std::vector<qml_runner_hidden_t> hd;                     // the hidden rows inside the part
        for (uint32_t i = 0; i < n_hid; i++)
        {
            const uint32_t r0 = std::max(hid[i].row, p.at), r1 = std::min(hid[i].row + hid[i].n, p.at + p.rows);
            if (r0 < r1)
                hd.push_back({ r0 - p.at, r1 - r0, hid[i].out + QML_CAST(size_t, r0 - hid[i].row) * x->m->hparams.n_embd });
        }
        std::vector<qml_runner_rows_t> rp;                       // the input rows inside the part (GPU 0)
        for (uint32_t i = 0; i < n_rows && !g; i++)
        {
            const uint32_t r0 = std::max(rows[i].row, p.at), r1 = std::min(rows[i].row + rows[i].n, p.at + p.rows);
            if (r0 >= r1)
                continue;
            qml_runner_rows_t y = rows[i];
            y.row = r0 - p.at, y.n = r1 - r0, y.data += QML_CAST(size_t, r0 - rows[i].row) * x->m->hparams.n_embd;
            rp.push_back(y);
        }
        if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: GPU %u: %s", g, cudaGetErrorString(cudaGetLastError()));
        if (g)
            qml_runner_hand_in(x->stages[1], p.h, 0, p.ev);
        const qml_status_t r = qml_runner_prefill_out(x->stages[g], tokens + p.at, p.seqs.data(), n, logits ? logits + p.lg * x->m->hparams.n_vocab : nullptr, rp.data(),
                                                      QML_CAST(uint32_t, rp.size()), hd.data(), QML_CAST(uint32_t, hd.size()), a.data(), k.data(), b.data(), e.data(), z.data(), out ? o.data() : nullptr);
        if (r == QML_OK && !g)
            p.h = qml_runner_hand_out(x->stages[0], 1, &p.ev);
        if (r == QML_OK && g && cudaDeviceSynchronize() != cudaSuccess)   // GPU 0's rows of the part are free again
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: the last GPU: %s", cudaGetErrorString(cudaGetLastError()));
        for (uint32_t i = 0; i < n && g && out && r == QML_OK; i++)
            if (p.seqs[i].want_logits)
                out[p.from[i]] = o[i];
        return r;
    };
    // GPU 0 one part ahead: GPU 1's call returns when its part is done, and GPU 0 runs the next part meanwhile
    for (uint32_t c = 0; c <= C && st == QML_OK; c++)
    {
        if (c < C)
            st = run(0, c);
        if (c && st == QML_OK)
            st = run(1, c - 1);
    }
    for (int g = 0; g < 2 && st != QML_OK; g++)                 // a failed pass: nothing of it still running
        if (cudaSetDevice(g) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
            cudaGetLastError();
    cudaSetDevice(0);
    return st;
}

//------------------------------------------------------------
//Func : qml_exec_set_draft
//------------------------------------------------------------
qml_status_t qml_exec_set_draft(qml_exec_t * x, const char * path, uint32_t n_drafts, uint32_t max_rows)
{
    auto no = [&](const char * why) { return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "--draft-model: %s", why); };
    if (!x || x->ds41 || !x->dec || x->n_gpus > 1)
        return no("the model on the runner of one GPU");
    const qml_model_base_t * mb = x->m;
    const qml_hparams_t & h = mb->hparams;
    const qml_runner_w_t tok = runner_w(x, QML_ROLE_TOKEN_EMBD, -1), out = runner_w(x, QML_ROLE_OUTPUT, -1);
    if (!tok.data || !out.data)
        return no("a model with its own output layer");
    if (x->n_rec && !x->rs_rows)
        return no("recurrent states of this model are not kept row by row (or --mtp-tokens below 2)");
    dflash2_target_t t;
    t.tok_type = tok.type, t.tok = tok.data, t.tok_nb1 = tok.nb1, t.out_type = out.type, t.out = out.data, t.out_nb1 = out.nb1;
    t.n_embd = h.n_embd, t.n_vocab = h.n_vocab, t.n_layer = h.n_layer;
    // a model whose token rows were RMS-normed and whose output rows carry logit_scale at the load (Muse Glimmer GGUF: its side
    // file): the rows' RMS (token_embd.rms) and the factor, so the drafter reads the rows as the target's file has them
    for (uint32_t i = 0; i < mb->n_tensors; i++)
        if (!strcmp(mb->tensors[i].name, "token_embd.rms") && x->wh[i].data)
        {
            t.tok_scale = QML_PTR_CAST(const float *, x->wh[i].data);
            char arch[64] = {}, v[64] = {};
            if (mb->ops->get_meta_str && mb->ops->get_meta_str(QML_CONST_CAST(qml_model_base_t *, mb), "general.architecture", arch, sizeof arch) == QML_OK)
            {
                const std::string k = std::string(arch) + ".logit_scale";
                if (mb->ops->get_meta_str(QML_CONST_CAST(qml_model_base_t *, mb), k.c_str(), v, sizeof v) == QML_OK)
                    t.out_scale = QML_CAST(float, atof(v));
            }
        }
    if (mb->spec && mb->spec->id == "muse_glimmer" && !t.tok_scale)
        return no("Muse Glimmer as its GGUF (the safetensors image holds the token rows normed)");
    x->dft_rows = std::max<uint32_t>(max_rows, 2048u);         // every prefill pass hands its rows' layer inputs over
    std::string err;
    x->dft = dflash2_open(path, t, x->n_slots, x->dft_rows, nullptr, err);
    if (!x->dft)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "%s", err.c_str());
    const uint32_t blk = dflash2_block(x->dft);
    if (!n_drafts || n_drafts > blk - 1)
    {
        dflash2_close(x->dft), x->dft = nullptr;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "--mtp-tokens %u: 1 .. %u with this drafter", n_drafts, blk - 1);
    }
    uint32_t n = 0;
    const uint32_t * layers = dflash2_layers(x->dft, &n);
    if (cudaMalloc(&x->dft_tap, QML_CAST(size_t, x->dft_rows) * n * h.n_embd * 4) != cudaSuccess ||
        qml_runner_set_taps(x->dec, layers, n, x->dft_tap, x->dft_rows) != QML_OK)
    {
        cudaGetLastError();
        dflash2_close(x->dft), x->dft = nullptr;
        cudaFree(x->dft_tap), x->dft_tap = nullptr;
        return no("device memory for the layer inputs of a pass, or layers the runner does not copy out");
    }
    x->dft_n = n_drafts, x->dft_taps = n;
    x->dft_conf.assign(x->n_slots, {});
    x->dft_end.assign(x->n_slots, -1), x->dft_owner.assign(x->n_slots, 0);
    qml_log(QML_LOG_INFO, "exec", "--draft-model %s: %u proposals a step, the inputs of %u target layers", path, n_drafts, n);
    return QML_OK;
}

//------------------------------------------------------------
//Func : rs_rewind
//--draft-model or --draft-lookup on a model with recurrent states: a slot's states back to a row of its last check (a turn that closed at a kept
//proposal; the parts after the rows before are still there, qml_runner_model_t.rs_rows)
//  in: x; slot; pos; owner
// out: true when the states stand at pos now
//------------------------------------------------------------
static bool rs_rewind(qml_exec * x, uint32_t slot, int32_t pos, uint64_t owner)
{
    if (!x->rs_rows || slot >= x->n_slots || x->rs_owner[slot] != owner || pos < 0 || x->rs_pos[slot] <= pos || x->rs_pos[slot] - pos > QML_CAST(int32_t, x->rs_back[slot]))
        return false;
    const uint32_t P = x->rs_rows + 1, n = QML_CAST(uint32_t, x->rs_pos[slot] - pos);
    x->rs_half[slot] = QML_CAST(uint8_t, (x->rs_half[slot] + P - n) % P);
    x->rs_back[slot] -= n, x->rs_pos[slot] = pos;
    if (x->dft && x->dft_owner[slot] == owner && x->dft_end[slot] > pos)
        x->dft_end[slot] = pos;                                 // the drafter's rows from pos on are written again
    return true;
}

namespace
{
//------------------------------------------------------------
//Func : draft_take
//the drafter's context rows of a prefill pass's sequence (its rows' layer inputs at tap rows row0 ..): a slot whose context
//does not reach pos0 (another owner, rows skipped) starts again
//  in: x; slot; owner; pos0; row0 — its first row in the pass; n
// out: 0 / -1
//------------------------------------------------------------
int draft_take(qml_exec * x, uint32_t slot, uint64_t owner, int32_t pos0, uint32_t row0, uint32_t n)
{
    // the runner's rows are written (its stream), the drafter runs on the default stream and is done before the next pass
    cudaDeviceSynchronize();
    if (x->dft_end[slot] != pos0 || x->dft_owner[slot] != owner)
        dflash2_reset(x->dft, slot);
    std::string err;
    const size_t rs = QML_CAST(size_t, x->dft_taps) * x->m->hparams.n_embd;
    if (dflash2_inject(x->dft, slot, pos0, n, x->dft_tap + row0 * rs, rs, err) != 0)
    {
        qml_log(QML_LOG_WARN, "exec", "--draft-model: %s", err.c_str());
        x->dft_end[slot] = -1;
        return -1;
    }
    cudaDeviceSynchronize();
    x->dft_end[slot] = pos0 + QML_CAST(int32_t, n), x->dft_owner[slot] = owner;
    return 0;
}

constexpr uint32_t k_draft_rows = 16;      // rows of a step with proposals at most: what the device sets' several-row matvec takes at once
constexpr uint32_t k_draft_min = 4;        // rows of a sequence at least when several share them (3 proposals)

//------------------------------------------------------------
//Func : draft_rows
//  in: x
// out: rows of a decode step with proposals at most (the runner's step holds max(slots, proposals + 1) rows: runner_open)
//------------------------------------------------------------
uint32_t draft_rows(const qml_exec * x)
{
    return std::min(k_draft_rows, std::max(x->n_slots, x->dft_n + 1));
}

//------------------------------------------------------------
//Func : draft_keep
//how many of the proposals of a check are worth their rows (rs_rows: a row of a MoE step reads its own experts): the rows in
//the order of their chance to be kept (the product of the drafter's shares, each as often as shares of its tenth held so
//far), while the tokens expected per time of the next check and its proposals rise
//  in: x; S; np; conf — [S][np]; keep (out) — [S] proposals to send
// out: none
//------------------------------------------------------------
void draft_keep(qml_exec * x, uint32_t S, uint32_t np, const std::vector<float> & conf, std::vector<uint32_t> & keep)
{
    keep.assign(S, np);
    // a check's time by its rows: the times met, between them and past them a line
    uint32_t lo = 0, hi = 0;
    for (uint32_t n = 1; n < x->dft_row_us.size(); n++)
        if (x->dft_row_us[n] > 0.0)
            lo = lo ? lo : n, hi = n;
    if (hi <= lo || x->dft_probe || ++x->dft_checks >= 32)
    {
        if (!x->dft_probe && hi && (hi > lo || lo != S))
            keep.assign(S, 0), x->dft_checks = 0;               // the time without proposals, met again now and then
        x->dft_probe = false;
        return;
    }
    const double b = std::max(0.0, (x->dft_row_us[hi] - x->dft_row_us[lo]) / (hi - lo));
    const auto t_of = [&](uint32_t n) { return n < x->dft_row_us.size() && x->dft_row_us[n] > 0.0 ? x->dft_row_us[n] : x->dft_row_us[lo] + b * (QML_CAST(double, n) - lo); };
    std::vector<double> p(QML_CAST(size_t, S) * np);
    for (uint32_t s = 0; s < S; s++)
        for (uint32_t j = 0; j < np; j++)
        {
            const uint32_t t = std::min(9u, QML_CAST(uint32_t, conf[s * np + j] * 10.0f));
            const double c = (x->dft_held[t][1] + 4.0 * conf[s * np + j]) / (x->dft_held[t][0] + 4.0);
            p[s * np + j] = c * (j ? p[s * np + j - 1] : 1.0);
        }
    std::vector<uint32_t> k(S, 0);
    uint32_t rows = S;
    double e = S, best = e / (t_of(rows) + x->dft_draw_us);
    keep = k;
    while (rows < S * (np + 1))
    {
        uint32_t m = S;
        for (uint32_t s = 0; s < S; s++)
            if (k[s] < np && (m == S || p[s * np + k[s]] > p[m * np + k[m]]))
                m = s;
        e += p[m * np + k[m]], k[m]++, rows++;
        const double r = e / (t_of(rows) + x->dft_draw_us);
        if (r > best)
            best = r, keep = k;
    }
    // over the last checks no better than steps without the drafter: it rests, twice as long each time; the check after a rest
    // sends every proposal (its time is met again)
    x->dft_gain = 0.9 * x->dft_gain + 0.1 * best * t_of(S) / S;
    if (x->dft_gain < 1.0)
    {
        x->dft_rest_n = std::min(64u, std::max(8u, x->dft_rest_n * 2));
        x->dft_rest = x->dft_rest_n, x->dft_probe = true, x->dft_gain = 1.05;
    }
    else if (x->dft_gain > 1.1)
        x->dft_rest_n = 0;
}

//------------------------------------------------------------
//Func : draft_step
//a decode row of each sequence with the drafter (qml_exec_set_draft): the row's token and the proposals of the step
//before (the leading ones given) checked — batch_invariant 1: as rows of one decode step of the slots (each row's bits those
//of decoding it alone, its id drawn as the decode step draws it: the tokens of decoding without the drafter), several
//sequences sharing the draft_rows rows evenly; 0: one prefill pass of one sequence, each row's greedy id from its
//final-norm row (the drafter's argmax over the output layer) — the proposals kept while each equals the id drawn before it,
//the kept rows' context to the drafter, then its proposals after the last id drawn
//  in: x; batch — sequences of one row (n_drafts > 1, drafts_out, accepted_out, tokens_out); more than one: batch_invariant 1
// out: status
//------------------------------------------------------------
qml_status_t draft_step(qml_exec * x, const qml_batch_t * batch)
{
    const uint32_t S = batch->n_seqs, nd = batch->n_drafts, E = x->m->hparams.n_embd;
    const uint32_t np = S > 1 && x->dft ? std::min({ nd, draft_rows(x) / S - 1, dflash2_block(x->dft) / S }) : nd;   // a sequence's proposals
    // --draft-lookup: the rows left after one each go to the sequences with proposals in turn
    std::vector<uint32_t> give(S, x->dft ? np : 0u);
    for (uint32_t left = x->dft ? 0u : draft_rows(x) - S, any = 1; left && any;)
    {
        any = 0;
        for (uint32_t s = 0; s < S && left; s++)
            if (give[s] < nd && batch->drafts_in[s * nd + give[s]] >= 0)
                give[s]++, left--, any = 1;
    }
    std::vector<int32_t> toks;
    std::vector<uint32_t> at(S + 1, 0);                             // sequence s's rows: at[s] .. at[s + 1]
    qml_status_t st = QML_OK;
    for (uint32_t j = 0; j < S * nd; j++)
        batch->drafts_out[j] = -1, batch->accepted_out[j] = -1;
    for (uint32_t s = 0; s < S; s++)
    {
        const qml_batch_seq_t & sq = batch->seqs[s];
        const uint32_t slot = QML_CAST(uint32_t, sq.slot), p = QML_CAST(uint32_t, sq.pos0);
        const int32_t * dr = batch->drafts_in ? batch->drafts_in + s * nd : nullptr;
        toks.push_back(batch->tokens[sq.tok_offset]);
        for (uint32_t j = 0; j < give[s] && dr && dr[j] >= 0 && p + 2 + j <= x->max_tokens; j++)
            toks.push_back(dr[j]);
        uint32_t n = QML_CAST(uint32_t, toks.size()) - at[s];
        st = qml_kv_pool_reserve(x->pool, slot, p + n);
        if (st != QML_OK && !x->dft && n > 1)                   // no memory for the proposals' rows: the token's alone
            toks.resize(at[s] + 1), n = 1, st = qml_kv_pool_reserve(x->pool, slot, p + 1);
        if (st != QML_OK)
            return st;
        at[s + 1] = QML_CAST(uint32_t, toks.size());
        if (x->ring_r)
        {
            std::vector<int64_t> ra;
            uint32_t nr = 0, rb = 0;
            bool rc = false;
            if ((st = ring_prepare(x, slot, p, n, ra, &nr, &rb, &rc)) != QML_OK)
                return st;
        }
    }
    const uint32_t N = at[S];
    const int64_t t0 = now_us();
    std::vector<int32_t> ids(QML_CAST(size_t, N) * (x->mtp ? 3 : 1), -1);   // MTP: the rows' ids, then each row's proposal
    std::string err;
    if (x->batch_invariant || x->rs_rows)
    {
        // batch_invariant 1 (or recurrent states, which a prefill pass keeps only at its end): the rows as rows of one decode step (each by the decode kernels as alone at its row, its id drawn
        // as the decode step draws it): the ids those of decoding without the drafter
        std::vector<qml_runner_seq_t> ds(N);
        std::vector<float> tp(N), tpp(N), mp(N);
        std::vector<int32_t> tk(N);
        std::vector<uint64_t> sd(N);
        for (uint32_t s = 0; s < S; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            const qml_sampling_params_t & sp = *batch->sampling[s];
            for (uint32_t i = at[s]; i < at[s + 1]; i++)
            {
                const uint32_t j = i - at[s];
                ds[i] = { toks[i], QML_CAST(uint32_t, sq.slot), QML_CAST(uint32_t, sq.pos0) + j, sq.pos0 + sq.pos_delta + QML_CAST(int32_t, j), sq.think_off ? 1u : 0u, 0u, 0 };
                ds[i].ban = QML_CAST(uint32_t, sp.block_char_china) | (sp.block_char_other ? 8u : 0u);
                tp[i] = sp.temperature, tpp[i] = sp.top_p, mp[i] = sp.min_p, tk[i] = sp.top_k, sd[i] = sp.seed;
            }
        }
        st = qml_runner_step_tokens(x->dec, ds.data(), N, tp.data(), tk.data(), tpp.data(), mp.data(), sd.data(), ids.data());
        cudaDeviceSynchronize();
    }
    else
    {
        const qml_batch_seq_t & sq = batch->seqs[0];
        qml_runner_pass_seq_t ps = { QML_CAST(uint32_t, sq.slot), QML_CAST(uint32_t, sq.pos0), N, sq.pos0 + sq.pos_delta, 0, 0, 0, sq.think_off ? 1u : 0u, N };
        std::vector<float> hrow(QML_CAST(size_t, N) * E);
        qml_runner_hidden_t hid = { 0, N, hrow.data() };
        st = qml_runner_prefill_out(x->dec, toks.data(), &ps, 1, nullptr, nullptr, 0, &hid, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        cudaDeviceSynchronize();
        if (st == QML_OK && dflash2_argmax(x->dft, hrow.data(), N, ids.data(), err) != 0)
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "--draft-model: %s", err.c_str());
    }
    const int64_t t1 = now_us();
    x->dft_us[0] += t1 - t0;
    if (x->rs_rows && st == QML_OK && x->dft_warm)
    {
        // a check's time by its rows, a running mean (a step that made a graph counts at most twice the mean)
        x->dft_row_us.resize(std::max<size_t>(x->dft_row_us.size(), N + 1), 0.0);
        double & v = x->dft_row_us[N];
        v = v > 0.0 ? v * 0.75 + 0.25 * std::min(v * 2.0, QML_CAST(double, t1 - t0)) : QML_CAST(double, t1 - t0);
    }
    std::vector<uint32_t> dsl;                                      // the sequences the drafter goes on with: slots, anchors, positions, places
    std::vector<int32_t> dan, dps;
    std::vector<int32_t *> dto;
    std::vector<const qml_sampling_params_t *> dsp;
    for (uint32_t s = 0; s < S; s++)
    {
        const qml_batch_seq_t & sq = batch->seqs[s];
        const uint32_t slot = QML_CAST(uint32_t, sq.slot), n = at[s + 1] - at[s];
        if (st != QML_OK)
        {
            if (x->ring_r)
                x->rs_pos[slot] = -1, std::fill(x->ring_row[slot].begin(), x->ring_row[slot].end(), -1);
            if (x->dft)
                x->dft_end[slot] = -1;
            continue;
        }
        const int32_t * tk = toks.data() + at[s], * id = ids.data() + at[s];
        uint32_t a = 0;
        batch->tokens_out[s] = id[0];
        while (a + 1 < n && tk[a + 1] == id[a])
        {
            batch->accepted_out[s * nd + a] = id[a + 1];
            a++;
        }
        if (x->ring_r || x->n_rec)
            x->rs_pos[slot] = sq.pos0 + QML_CAST(int32_t, a) + 1, x->rs_owner[slot] = sq.owner_hash;
        if (x->rs_rows)
            x->rs_back[slot] = a + 1;                               // the states after the rows before are still in their parts
        for (uint32_t j = 0; x->rs_rows && x->dft && j < std::min(a + 1, n - 1) && j < x->dft_conf[slot].size(); j++)
        {
            // how often shares of this tenth held (the first miss ends the row: later ones were not decided)
            double * hd = x->dft_held[std::min(9u, QML_CAST(uint32_t, x->dft_conf[slot][j] * 10.0f))];
            hd[0] = hd[0] * 0.99 + 1.0, hd[1] = hd[1] * 0.99 + (j < a ? 1.0 : 0.0);
        }
        x->dft_steps++, x->dft_proposed += n - 1, x->dft_accepted += a;
        if (!x->dft && x->mtp)                                     // the MTP layer ran at every row: its proposal after the last kept
        {
            batch->drafts_out[s * nd] = ids[N + at[s] + a];
            continue;
        }
        if (!x->dft)                                               // the proposals checked, back to the caller
        {
            std::copy(tk + 1, tk + n, batch->drafts_out + s * nd);
            continue;
        }
        // the kept rows' context, then the proposals after the last id drawn (at pos0 + a + 1)
        const int64_t t2 = now_us();
        if (draft_take(x, slot, sq.owner_hash, sq.pos0, at[s], a + 1) == 0)
            dsl.push_back(slot), dan.push_back(id[a]), dps.push_back(sq.pos0 + QML_CAST(int32_t, a) + 1), dto.push_back(batch->drafts_out + s * nd), dsp.push_back(batch->sampling[s]);
        x->dft_us[2] += now_us() - t2;
    }
    const int64_t t3 = now_us();
    std::vector<float> conf(dsl.size() * np, 0.0f);
    std::vector<float *> dcf(dsl.size());
    for (size_t i = 0; i < dsl.size(); i++)
        dcf[i] = conf.data() + i * np;
    if (!dsl.empty() && x->rs_rows && x->dft_rest)
    {
        x->dft_rest--;
        std::fill(batch->drafts_out, batch->drafts_out + S * nd, -1);
        for (uint32_t sl : dsl)
            x->dft_conf[sl].clear();
    }
    else if (!dsl.empty() && dflash2_draft(x->dft, QML_CAST(uint32_t, dsl.size()), dsl.data(), dan.data(), dps.data(), dsp.data(), np, dto.data(), err, x->rs_rows ? dcf.data() : nullptr) != 0)
    {
        qml_log(QML_LOG_WARN, "exec", "--draft-model: %s", err.c_str());
        std::fill(batch->drafts_out, batch->drafts_out + S * nd, -1);
    }
    else if (x->rs_rows && !dsl.empty())
    {
        const double td = QML_CAST(double, now_us() - t3);
        x->dft_draw_us = x->dft_draw_us > 0.0 ? std::min(x->dft_draw_us * 1.01, td) : td;
        std::vector<uint32_t> keep;
        draft_keep(x, QML_CAST(uint32_t, dsl.size()), np, conf, keep);
        for (size_t i = 0; i < dsl.size(); i++)
        {
            x->dft_conf[dsl[i]].assign(conf.begin() + QML_CAST(long, i * np), conf.begin() + QML_CAST(long, i * np + keep[i]));
            std::fill(dto[i] + keep[i], dto[i] + np, -1);
        }
    }
    x->dft_warm = true;
    x->dft_us[3] += now_us() - t3;
    if (st != QML_OK)
        return st;
    x->st.n_forward++;
    x->st.us_compute += now_us() - t0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : draft_takes
//  in: x; batch
// out: true when draft_step takes the pass: a drafter, room for its proposals, every sequence one decode row that draws its id
//      (batch_invariant 1: with any sampling, a draw depends on the seed, the position and the logits alone; 0: greedy without
//      block_char_china / block_char_other; more than one sequence: batch_invariant 1 and k_draft_min rows for each).
//      --draft-lookup, without a drafter: a proposal of the caller's, a row for it beside one of each sequence, batch_invariant 1
//      and no step queued ahead (that one serves this call)
//------------------------------------------------------------
bool draft_takes(const qml_exec * x, const qml_batch_t * batch)
{
    if ((!x->dft && !x->dft_n) || batch->n_drafts < 2 || !batch->drafts_out || !batch->accepted_out || !batch->tokens_out || !batch->sampling || batch->n_rows ||
        batch->n_hidden || (x->dft && batch->n_seqs > 1 && ((!x->batch_invariant && !x->rs_rows) || batch->n_seqs * k_draft_min > draft_rows(x))))
        return false;
    if (!x->dft && (!x->batch_invariant || !x->dec || x->n_gpus > 1 || !batch->drafts_in || batch->n_seqs >= draft_rows(x)))
        return false;
    for (uint32_t s = 0; s < batch->n_seqs; s++)
    {
        const qml_batch_seq_t & sq = batch->seqs[s];
        const qml_sampling_params_t * sp = batch->sampling[s];
        if (sq.n_tokens != 1 || sq.is_prefill || sq.want_logits != 1 || sq.full_attn || !sp || sp->ignore_eos)
            return false;
        // batch_invariant 0 takes each row's argmax by the drafter's kernel: no temperature, no ids kept out
        if (!x->batch_invariant && !x->rs_rows && (sp->temperature > 0.0f || sp->block_char_china || sp->block_char_other))
            return false;
    }
    bool given = x->dft != nullptr;
    for (uint32_t s = 0; s < batch->n_seqs && !given; s++)
        given = batch->drafts_in[s * batch->n_drafts] >= 0;
    return given && (x->dft || !x->dec_overlap || !qml_runner_step_hold(x->dec));
}
} // namespace

//------------------------------------------------------------
//Func : qml_exec_forward
//runs one forward pass over one or more sequences (continuous batching) on the runner: a decode step (every sequence
//one token with its logits: qml_runner_step) or a prefill pass (qml_runner_prefill_out)
//  in: x — executor
//  in: batch — tokens and their sequences (distinct slots; tok_offset ranges consecutive from seqs[0].tok_offset)
//  in: logits (out) — per sequence in batch order: n_vocab floats with want_logits = 1,
//      n_vocab x n_tokens with want_logits = 2
// out: QML_OK, QML_ERR_INVALID_ARG (slot range: bound check, layout), QML_ERR_NO_MEMORY (pool), QML_ERR_IO (device),
//      QML_ERR_UNSUPPORTED (a pass the runner does not take)
//------------------------------------------------------------
qml_status_t qml_exec_forward(qml_exec_t * x, const qml_batch_t * batch, float * logits)
{
    if (x->ds41)
        return ds41_forward(x, batch, logits);
    const uint32_t S = batch->n_seqs;
    k_pass_thread.store(std::this_thread::get_id(), std::memory_order_relaxed);   // io_wait
    // a sequence per slot
    if (!S || S > x->n_slots)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "%u sequences (1..%u)", S, x->n_slots);
    // tokens chosen on the GPU on the runner's decode step. A pass of decode steps and prefill chunks runs as two: the decode
    // step (its tokens on the GPU, its rows by the decode kernels as in any step: a sequence's bits do not depend on the
    // prompts of the other sequences) and the prefill pass (logits; tokens_out -2 for those sequences). A one-token row
    // without logits that has its sampling parameters (a turn's closing row) is a row of the decode step too: the kernels
    // draw for every row, the caller drops its id. Input rows (images) go with the prefill pass; batch_invariant 0: one pass.
    // Sliding-window models too (each sequence's ring is its own slot's): as prefill passes the two closing rows of an answer
    // converted every weight twice (RTX 4090, Muse Glimmer INT4: 295 ms at the end of each answer)
    if (batch->tokens_out && batch->sampling && logits && (!batch->n_rows || x->batch_invariant) && !batch->n_hidden)
    {
        std::vector<uint32_t> dec, rest;
        bool no_draw = false;                                  // decode step rows without logits
        for (uint32_t s = 0; s < S; s++)
        {
            const qml_batch_seq_t & q = batch->seqs[s];
            const bool on_step = q.n_tokens == 1 && !q.is_prefill && q.want_logits <= 1 && !q.full_attn && batch->sampling[s] && !seq_has_rows(batch, q);
            (on_step ? dec : rest).push_back(s);
            no_draw = no_draw || (on_step && !q.want_logits);
        }
        // (rows without logits alone beside the decode rows: only when the decode step can take them)
        const bool step_ok = x->dec && dec.size() <= x->n_slots;
        // batch_invariant 0: decode rows beside prefill chunks stay rows of the one prefill pass (each layer's expert weights
        // read once for both; their tokens drawn on the host from the pass's logits). H200 Qwen3-30B-A3B, a step of 32 decode
        // rows and a prompt of 818 tokens: 44.1 ms as two, 38.2 ms as one
        const bool one_pass = !x->batch_invariant && !rest.empty() && pf_pass(x, batch, true);
        // step overlap: the one pass would drop the decode step queued ahead, so with one queued this call takes only the
        // decode rows from it and the prefill sequences wait one call (-3: sent again, then one pass with nothing queued)
        const bool held = one_pass && !dec.empty() && x->dec_overlap && step_ok && qml_runner_step_hold(x->dec);
        if (!dec.empty() && (!one_pass || held) && (!rest.empty() || (no_draw && step_ok)))
        {
            // each part's tokens consecutive from its first sequence
            std::vector<qml_batch_rows> rows_r;                  // the prefill part's input rows
            auto part = [&](const std::vector<uint32_t> & ix, std::vector<int32_t> & tk, std::vector<qml_batch_seq_t> & sq,
                            std::vector<const qml_sampling_params_t *> & sp) {
                for (uint32_t s : ix)
                {
                    qml_batch_seq_t q = batch->seqs[s];
                    const int32_t * src = batch->tokens + q.tok_offset;
                    seq_rows_to(batch, q, QML_CAST(uint32_t, tk.size()), rows_r);   // (none in a decode row)
                    q.tok_offset = QML_CAST(uint32_t, tk.size());
                    tk.insert(tk.end(), src, src + q.n_tokens);
                    sq.push_back(q);
                    sp.push_back(batch->sampling[s]);
                }
            };
            std::vector<int32_t> tk_d, tk_r, out_r(rest.size(), -2), out_d(dec.size(), -2), dr_d(dec.size(), -1), di_d(dec.size(), 0), ac_d(dec.size(), -1);
            for (uint32_t i = 0; i < dec.size() && batch->drafts_in; i++)
                di_d[i] = batch->drafts_in[dec[i]];
            std::vector<qml_batch_seq_t> sq_d, sq_r;
            std::vector<const qml_sampling_params_t *> sp_d, sp_r;
            part(dec, tk_d, sq_d, sp_d);
            part(rest, tk_r, sq_r, sp_r);
            for (qml_batch_seq_t & q : sq_d)
                q.want_logits = 1;                              // the decode step takes rows with logits only (dec_pass)
            qml_batch_t bd{}, br{};
            bd.tokens = tk_d.data(), bd.seqs = sq_d.data(), bd.n_tokens = QML_CAST(uint32_t, tk_d.size()), bd.n_seqs = QML_CAST(uint32_t, sq_d.size());
            bd.sampling = sp_d.data(), bd.tokens_out = out_d.data(), bd.drafts_out = batch->drafts_out && batch->n_drafts < 2 ? dr_d.data() : nullptr;
            bd.drafts_in = batch->drafts_in ? di_d.data() : nullptr, bd.accepted_out = batch->accepted_out ? ac_d.data() : nullptr;
            br.tokens = tk_r.data(), br.seqs = sq_r.data(), br.n_tokens = QML_CAST(uint32_t, tk_r.size()), br.n_seqs = QML_CAST(uint32_t, sq_r.size());
            br.rows = rows_r.empty() ? nullptr : rows_r.data(), br.n_rows = QML_CAST(uint32_t, rows_r.size());
            br.sampling = sp_r.data(), br.tokens_out = out_r.data(), br.while_busy = batch->while_busy, br.while_busy_arg = batch->while_busy_arg;
            qml_status_t st = qml_exec_forward(x, &bd, logits);
            if (st == QML_OK && out_d[0] == -2)
            {
                batch->tokens_out[0] = -2;                         // the decode part did not run on the decode step
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_STATE), "decode part of a mixed pass not on the decode step");
            }
            if (st == QML_OK && !rest.empty() && !held)
                st = qml_exec_forward(x, &br, logits);           // the logits of the prefill part, in its order
            for (uint32_t i = 0; i < dec.size(); i++)
            {
                batch->tokens_out[dec[i]] = out_d[i];
                if (bd.drafts_out)
                    batch->drafts_out[dec[i]] = dr_d[i];
                if (batch->accepted_out)
                    batch->accepted_out[dec[i]] = ac_d[i];
            }
            for (uint32_t i = 0; i < rest.size(); i++)
                batch->tokens_out[rest[i]] = held ? -3 : out_r[i];
            return st;
        }
    }
    // batch_invariant 1, tokens drawn on the host (no GPU draw, or a request with logprobs, a grammar or a penalty): the rows
    // the decode step takes when they come alone (one token with its logits) run on it beside other sequences too, the rest as
    // a pass of its own; as one pass they were rows of the prefill path, their bits other than alone (H200,
    // Qwen3.5-0.8B, four requests started together: other answers than each alone). Logits back in batch order
    if (x->batch_invariant && x->dec && logits && !batch->tokens_out && !batch->n_hidden)
    {
        std::vector<uint32_t> dec, rest;
        size_t rest_rows = 0;                                  // logits rows of the rest
        for (uint32_t s = 0; s < S; s++)
        {
            const qml_batch_seq_t & q = batch->seqs[s];
            const bool on_step = q.n_tokens == 1 && q.want_logits == 1 && !q.full_attn && !(x->pf_on && q.is_prefill) && !seq_has_rows(batch, q);   // as dec_pass
            (on_step ? dec : rest).push_back(s);
            rest_rows += on_step ? 0 : q.want_logits == 2 ? q.n_tokens : q.want_logits == 1 ? 1 : 0;
        }
        if (!dec.empty() && !rest.empty())
        {
            const size_t nv = x->m->hparams.n_vocab;
            std::vector<int32_t> tk_d, tk_r;
            std::vector<qml_batch_seq_t> sq_d, sq_r;
            std::vector<const qml_sampling_params_t *> sp_d, sp_r;
            std::vector<qml_batch_rows> rows_r;                // the rest's input rows
            for (uint32_t s = 0; s < S; s++)                   // each part's tokens consecutive from its first sequence
            {
                const bool on_step = std::find(dec.begin(), dec.end(), s) != dec.end();
                std::vector<int32_t> & tk = on_step ? tk_d : tk_r;
                qml_batch_seq_t q = batch->seqs[s];
                const int32_t * src = batch->tokens + q.tok_offset;
                if (!on_step)
                    seq_rows_to(batch, q, QML_CAST(uint32_t, tk.size()), rows_r);
                q.tok_offset = QML_CAST(uint32_t, tk.size());
                tk.insert(tk.end(), src, src + q.n_tokens);
                (on_step ? sq_d : sq_r).push_back(q);
                if (batch->sampling)
                    (on_step ? sp_d : sp_r).push_back(batch->sampling[s]);
            }
            qml_batch_t bd{}, br{};
            bd.tokens = tk_d.data(), bd.seqs = sq_d.data(), bd.n_tokens = QML_CAST(uint32_t, tk_d.size()), bd.n_seqs = QML_CAST(uint32_t, sq_d.size());
            br.tokens = tk_r.data(), br.seqs = sq_r.data(), br.n_tokens = QML_CAST(uint32_t, tk_r.size()), br.n_seqs = QML_CAST(uint32_t, sq_r.size());
            bd.sampling = batch->sampling ? sp_d.data() : nullptr, br.sampling = batch->sampling ? sp_r.data() : nullptr;
            br.rows = rows_r.empty() ? nullptr : rows_r.data(), br.n_rows = QML_CAST(uint32_t, rows_r.size());
            std::vector<float> lg_d(dec.size() * nv), lg_r(std::max<size_t>(rest_rows, 1) * nv);
            qml_status_t st = qml_exec_forward(x, &bd, lg_d.data());
            if (st == QML_OK)
                st = qml_exec_forward(x, &br, lg_r.data());
            if (st != QML_OK)
                return st;
            size_t out = 0, at_d = 0, at_r = 0;                // logits rows written: of the batch, of each part
            for (uint32_t s = 0; s < S; s++)
            {
                const qml_batch_seq_t & q = batch->seqs[s];
                const bool on_step = q.n_tokens == 1 && q.want_logits == 1 && !q.full_attn && !(x->pf_on && q.is_prefill) && !seq_has_rows(batch, q);
                const size_t n = q.want_logits == 2 ? q.n_tokens : q.want_logits == 1 ? 1 : 0;
                memcpy(logits + out * nv, on_step ? lg_d.data() + at_d * nv : lg_r.data() + at_r * nv, n * nv * sizeof(float));
                (on_step ? at_d : at_r) += n;
                out += n;
            }
            return QML_OK;
        }
    }
    if (x->pf_on && S > QML_ATTENTION_SEQS_MAX && !(logits && dec_pass(x, batch)))
        return forward_parts(x, batch, logits, QML_ATTENTION_SEQS_MAX);   // more sequences than one pass's attention takes
    if (batch->tokens_out && !(logits && batch->sampling && dec_pass(x, batch)))
        batch->tokens_out[0] = -2;
    const qml_hparams_t & h = x->m->hparams;
    const uint32_t n_all = batch->n_tokens;
    // sliding-window ring: a pass of more than R - n_swa rows would overwrite window rows it reads; passes of a
    // multiple of 512 below that (512 with the default ring, llama.cpp's n_ubatch which its SWA cache is sized for)
    // sliding-window ring: a pass and the window before it fit the ring (ring_prepare)
    const uint32_t ring_pass = x->ring_r ? x->ring_r - h.n_swa : 0;
    for (uint32_t s = 0; s < S && batch->n_hidden; s++)        // hidden-state outputs do not go over pieces (forward_split)
        if ((ring_pass && batch->seqs[s].n_tokens > ring_pass) || qml_env_int(QML_ENV_EXEC_SPLIT, 0) > 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "hidden rows of a pass the sliding-window ring or a split cuts (%u rows)",
                                 batch->seqs[s].n_tokens);
    for (uint32_t s = 0; s < S && ring_pass; s++)
        if (batch->seqs[s].n_tokens > ring_pass)
            return forward_split(x, batch, logits, ring_pass);
    static const uint32_t k_split = QML_CAST(uint32_t, std::max<int64_t>(0, qml_env_int(QML_ENV_EXEC_SPLIT, 0)));   // diagnosis
    for (uint32_t s = 0; s < S && k_split; s++)
        if (batch->seqs[s].n_tokens > k_split)
            return forward_split(x, batch, logits, k_split);
    std::vector<uint32_t> n_kv_pad(S);
    const uint32_t base = batch->seqs[0].tok_offset;   // tokens of the pass start at tokens + base
    uint32_t next_off = base;
    for (uint32_t s = 0; s < S; s++)
    {
        const qml_batch_seq_t & sq = batch->seqs[s];
        const uint32_t n = sq.n_tokens, pos0 = QML_CAST(uint32_t, sq.pos0), n_kv = pos0 + n;
        if (!n || QML_CAST(int64_t, pos0) + sq.pos_delta < 0 || sq.tok_offset != next_off || sq.tok_offset - base + n > n_all || n_kv > x->max_tokens || sq.slot < 0 ||
            QML_CAST(uint32_t, sq.slot) >= x->n_slots)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "seq %u: %u tokens at %u, offset %u (slot %d, max %u)",
                                 s, n, pos0, sq.tok_offset, sq.slot, x->max_tokens);
        for (uint32_t r = 0; r < s; r++)
            if (batch->seqs[r].slot == sq.slot)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "slot %d twice in one batch", sq.slot);
        next_off += n;
        uint32_t slot = QML_CAST(uint32_t, sq.slot);
        qml_kv_slot_info_t info;
        qml_kv_pool_slot_info(x->pool, slot, &info);
        if (pos0 < info.ro_tokens)
        {
            // the pass writes rows of a shared prefix: they become the slot's own first (copy-on-write)
            const qml_status_t us = qml_kv_pool_unshare(x->pool, slot);
            if (us != QML_OK)
                return us;
        }
        // recurrent states continue only where the slot's last pass left them (or start at 0), or at one of its rows (rs_rewind)
        rs_rewind(x, slot, sq.pos0, sq.owner_hash);
        if (x->rs_rows)
            x->rs_back[slot] = 0;
        if (x->n_rec && pos0 != 0 && (x->rs_owner[slot] != sq.owner_hash || x->rs_pos[slot] != QML_CAST(int32_t, pos0)))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG),
                                 "slot %u: recurrent state at %d (owner %016llx), batch continues at %u (owner %016llx)", slot,
                                 x->rs_pos[slot], QML_CAST(unsigned long long, x->rs_owner[slot]), pos0, QML_CAST(unsigned long long, sq.owner_hash));
        // sliding-window ring: the window rows belong to the slot's owner (ring_prepare checks they are there)
        if (x->ring_r && pos0 != 0 && x->rs_owner[slot] != sq.owner_hash)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "slot %u: sliding-window ring of another owner", slot);
        // a step queued ahead (dec_overlap) writes the row after this one; MTP: the draft's row, and an MTP check queued ahead
        // its token and draft rows up to three rows on (the draft held: two rows on, its draft one more)
        const bool chk = batch->tokens_out && x->mtp && batch->drafts_in && batch->n_drafts < 2;
        const uint32_t n_back = n_kv + (chk ? (x->dec_overlap ? 3u : 1u) : batch->tokens_out && x->dec_overlap ? 1u : 0u);
        n_kv_pad[s] = std::min((n_back + k_kv_pad - 1) / k_kv_pad * k_kv_pad, x->max_tokens);
        qml_status_t st = qml_kv_pool_reserve(x->pool, slot, n_kv_pad[s]);
        if (st != QML_OK)
            return st;
        st = qml_kv_pool_check(x->pool, &slot, &n_kv_pad[s], 1);  // bound check
        if (st != QML_OK)
            return st;
    }
    if (next_off - base != n_all)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "sequences cover %u of %u tokens", next_off - base, n_all);
    // an id outside the vocabulary would make the embedding lookup read outside the weights on the device
    for (uint32_t i = 0; i < n_all; i++)
        if (QML_CAST(uint32_t, batch->tokens[base + i]) >= h.n_vocab)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "token %d at %u outside the vocabulary (%u)",
                                 batch->tokens[base + i], base + i, h.n_vocab);
    // input rows (VLA image rows) replace token rows only on the runner's prefill path
    // and so do full attention and hidden rows out (OpenVLA-OFT)
    bool full = false;
    for (uint32_t s = 0; s < S; s++)
        full = full || batch->seqs[s].full_attn;
    if ((batch->n_rows || batch->n_hidden || full) && (!pf_pass(x, batch, logits != nullptr) || (logits && dec_pass(x, batch))))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "input rows, full attention or hidden rows of a pass need the runner's prefill path");
    // --gpus: plain input rows go in on GPU 0; h / w positions, deepstack parts and both-way rows are the later layers' too
    for (uint32_t i = 0; i < batch->n_rows && x->n_gpus > 1; i++)
        if (batch->rows[i].pos_hw || batch->rows[i].n_deepstack || batch->rows[i].bidir)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "--gpus: this model's input rows (images) of a pass are not taken by the layer split");
    // --draft-model: decode rows with proposal slots (the step before's proposals checked, the next asked for)
    if (draft_takes(x, batch))
        return draft_step(x, batch);
    x->dft_warm = false;
    if (logits && dec_pass(x, batch))
    {
        // the runner's decode path: rows reserved above, one CUDA graph per step size (runner)
        std::vector<qml_runner_seq_t> ds(S);
        for (uint32_t s = 0; s < S; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            ds[s] = { batch->tokens[sq.tok_offset], QML_CAST(uint32_t, sq.slot), QML_CAST(uint32_t, sq.pos0), sq.pos0 + sq.pos_delta, sq.think_off ? 1u : 0u, 0u, 0 };
            if (x->mtp && batch->drafts_in && batch->tokens_out && batch->n_drafts < 2)
                ds[s].has_draft = 1, ds[s].draft = batch->drafts_in[s];
            ds[s].ignore_eog = batch->tokens_out && batch->sampling && batch->sampling[s] && batch->sampling[s]->ignore_eos ? 1u : 0u;
            ds[s].ban = batch->tokens_out && batch->sampling && batch->sampling[s] ? QML_CAST(uint32_t, batch->sampling[s]->block_char_china) |
                                                                                       (batch->sampling[s]->block_char_other ? 8u : 0u) : 0u;
        }
        // sliding-window ring: each sequence's new row at entry position mod R (ring_prepare checks the window rows)
        for (uint32_t s = 0; s < S && x->ring_r; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            std::vector<int64_t> at;
            uint32_t nr = 0, rb = 0;
            bool rc = false;
            const qml_status_t pst = ring_prepare(x, QML_CAST(uint32_t, sq.slot), QML_CAST(uint32_t, sq.pos0), sq.n_tokens, at, &nr, &rb, &rc);
            if (pst != QML_OK)
                return pst;
        }
        const int64_t t0 = now_us();
        qml_status_t st;
        bool gpu_draw = batch->tokens_out && batch->sampling;
        for (uint32_t s = 0; s < S && gpu_draw; s++)
            gpu_draw = batch->sampling[s] != nullptr;           // a row without sampling: the host draws for the whole step
        if (gpu_draw)
        {
            // the tokens chosen on the GPU: only their ids come back
            std::vector<float> tp(S), tpp(S), mp(S);
            std::vector<int32_t> tk(S);
            std::vector<uint64_t> sd(S);
            for (uint32_t s = 0; s < S; s++)
            {
                const qml_sampling_params_t & sp = *batch->sampling[s];
                tp[s] = sp.temperature, tk[s] = sp.top_k, tpp[s] = sp.top_p, mp[s] = sp.min_p, sd[s] = sp.seed;
            }
            if (x->mtp)
            {
                // the ids, the MTP layer's proposals, the draft rows' ids (or -1)
                std::vector<int32_t> three(3 * QML_CAST(size_t, S));
                st = x->n_gpus > 1 ? stage_step(x, ds.data(), S, tp.data(), tk.data(), tpp.data(), mp.data(), sd.data(), three.data(), nullptr)
                                   : qml_runner_step_tokens(x->dec, ds.data(), S, tp.data(), tk.data(), tpp.data(), mp.data(), sd.data(), three.data());
                if (st == QML_OK)
                {
                    std::copy(three.begin(), three.begin() + S, batch->tokens_out);
                    for (uint32_t s = 0; s < S && batch->drafts_out; s++)
                        batch->drafts_out[QML_CAST(size_t, s) * std::max(1u, batch->n_drafts)] = three[S + s];
                    if (batch->accepted_out && batch->n_drafts < 2)
                        std::copy(three.begin() + 2 * S, three.end(), batch->accepted_out);
                }
            }
            else if (x->n_gpus > 1)                                  // --gpus: the step over the GPUs' runners
                st = stage_step(x, ds.data(), S, tp.data(), tk.data(), tpp.data(), mp.data(), sd.data(), batch->tokens_out, nullptr);
            else
                st = qml_runner_step_tokens(x->dec, ds.data(), S, tp.data(), tk.data(), tpp.data(), mp.data(), sd.data(), batch->tokens_out);
        }
        else if (x->n_gpus > 1)
            st = stage_step(x, ds.data(), S, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, logits);
        else
            st = qml_runner_step(x->dec, ds.data(), S, logits);
        const int64_t t1 = now_us();
        if (st != QML_OK)                                       // logged here: later steps of the request overwrite the detail
            qml_log(QML_LOG_WARN, "exec", "decode step of %u sequences on the runner: %s", S, qml_last_error_detail());
        x->st.n_forward++;
        x->st.us_compute += t1 - t0;
        // the slots' ring or recurrent states now stand after the step's token (unknown after a failed step); a row deferred by
        // the step overlap (-3) did not run
        for (uint32_t s = 0; s < S && (x->ring_r || x->n_rec); s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            if (st == QML_OK && gpu_draw && batch->tokens_out[s] == -3)
                continue;
            if (st == QML_OK)
                x->rs_pos[QML_CAST(size_t, sq.slot)] = sq.pos0 + QML_CAST(int32_t, sq.n_tokens) + (batch->accepted_out && batch->accepted_out[s] >= 0 ? 1 : 0),
                x->rs_owner[QML_CAST(size_t, sq.slot)] = sq.owner_hash;   // MTP: a kept draft row is one more
            else
            {
                x->rs_pos[QML_CAST(size_t, sq.slot)] = -1;
                if (x->ring_r)
                    std::fill(x->ring_row[QML_CAST(size_t, sq.slot)].begin(), x->ring_row[QML_CAST(size_t, sq.slot)].end(), -1);
            }
        }
        // --draft-model: the rows as the drafter's context, where it goes on with them (a step beside a prompt, closing rows); not
        // after a step with the next one queued ahead, whose rows are in the taps (the runner queues none for a ring)
        for (uint32_t s = 0; s < S && x->dft && st == QML_OK && (!x->dec_overlap || x->ring_r) && S * k_draft_min <= draft_rows(x); s++)
            draft_take(x, QML_CAST(uint32_t, batch->seqs[s].slot), batch->seqs[s].owner_hash, batch->seqs[s].pos0, s, 1);
        return st;
    }

    if (pf_pass(x, batch, logits != nullptr))
    {
        // the runner's prefill path: rows reserved above (runner qml_runner_prefill)
        std::vector<qml_runner_pass_seq_t> ps(S);
        for (uint32_t s = 0; s < S; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            ps[s] = { QML_CAST(uint32_t, sq.slot), QML_CAST(uint32_t, sq.pos0), sq.n_tokens, sq.pos0 + sq.pos_delta, std::min<uint32_t>(sq.want_logits, 2), sq.full_attn ? 1u : 0u,
                      sq.gen ? 1u : 0u, sq.think_off ? 1u : 0u, sq.own_rows ? sq.own_rows : sq.n_tokens, 0u, 0u };
        }
        // sliding-window ring: the pass's rows at entry position mod R (ring_prepare checks the window rows; passes were cut above)
        for (uint32_t s = 0; s < S && x->ring_r; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            std::vector<int64_t> at;
            uint32_t nr = 0, rb = 0;
            bool rc = false;
            const qml_status_t pst = ring_prepare(x, QML_CAST(uint32_t, sq.slot), QML_CAST(uint32_t, sq.pos0), sq.n_tokens, at, &nr, &rb, &rc);
            if (pst != QML_OK)
                return pst;
        }
        const int64_t t0 = now_us();
        std::vector<qml_runner_rows_t> rows(batch->n_rows);
        for (uint32_t i = 0; i < batch->n_rows; i++)
        {
            if (batch->rows[i].row < base)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "input rows at %u before the pass (%u)", batch->rows[i].row, base);
            rows[i] = { batch->rows[i].row - base, batch->rows[i].n, batch->rows[i].data, batch->rows[i].pos_hw, batch->rows[i].n_deepstack,
                        batch->rows[i].bidir };
        }
        std::vector<qml_runner_hidden_t> hid(batch->n_hidden);
        for (uint32_t i = 0; i < batch->n_hidden; i++)
        {
            if (batch->hidden[i].row < base)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "hidden rows at %u before the pass (%u)", batch->hidden[i].row, base);
            hid[i] = { batch->hidden[i].row - base, batch->hidden[i].n, QML_CONST_CAST(float *, batch->hidden[i].data) };
        }
        // batch_invariant 0: the decode rows of the one pass draw on the GPU as on the decode step (their ids alone come back:
        // the logits of 32 rows are 20 MB to the host and a host draw each, with the GPU idle); the other sequences' logits
        // go to the host as before, in their order. A prefill chunk with its sampling parameters draws there too (either setting)
        std::vector<float> tp(S), tpp(S), mp(S);
        std::vector<int32_t> tk(S), out(S, -2);
        std::vector<uint64_t> sd(S);
        bool draw = false;
        for (uint32_t s = 0; s < S && batch->tokens_out && batch->sampling && logits; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            if (!batch->sampling[s] || sq.want_logits != 1 || (!sq.is_prefill && (x->batch_invariant || sq.n_tokens != 1 || sq.full_attn || batch->sampling[s]->ignore_eos ||
                                                                                               batch->sampling[s]->block_char_china || batch->sampling[s]->block_char_other)))
                continue;                                      // (a decode row in the one pass with masks: the caller draws it)
            const qml_sampling_params_t & sp = *batch->sampling[s];
            ps[s].ignore_eog = sp.ignore_eos ? 1u : 0u;
            ps[s].ban = QML_CAST(uint32_t, sp.block_char_china) | (sp.block_char_other ? 8u : 0u);
            tp[s] = sp.temperature, tk[s] = sp.top_k, tpp[s] = sp.top_p, mp[s] = sp.min_p, sd[s] = sp.seed;
            out[s] = 0, draw = true;
        }
        qml_runner_set_while_busy(x->dec, x->n_gpus > 1 ? nullptr : batch->while_busy, batch->while_busy_arg);
        const qml_status_t st = x->n_gpus > 1   // --gpus: the pass over the GPUs' runners
                                    ? stage_pass(x, batch->tokens + base, ps.data(), S, logits, rows.data(), QML_CAST(uint32_t, rows.size()), hid.data(), QML_CAST(uint32_t, hid.size()), tp.data(), tk.data(),
                                                 tpp.data(), mp.data(), sd.data(), draw ? out.data() : nullptr)
                                    : qml_runner_prefill_out(x->dec, batch->tokens + base, ps.data(), S, logits, rows.data(), QML_CAST(uint32_t, rows.size()), hid.data(),
                                                             QML_CAST(uint32_t, hid.size()), tp.data(), tk.data(), tpp.data(), mp.data(), sd.data(),
                                                             draw ? out.data() : nullptr);
        qml_runner_set_while_busy(x->dec, nullptr, nullptr);
        for (uint32_t s = 0; s < S && draw && st == QML_OK; s++)
            if (out[s] != -2)
                batch->tokens_out[s] = out[s];
        // --draft-model: the pass's rows as the drafter's context (each sequence's rows in the pass)
        for (uint32_t s = 0; s < S && x->dft && st == QML_OK; s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            if (batch->n_tokens <= x->dft_rows)
                draft_take(x, QML_CAST(uint32_t, sq.slot), sq.owner_hash, sq.pos0, sq.tok_offset - base, sq.n_tokens);
            else
                x->dft_end[QML_CAST(size_t, sq.slot)] = -1;
        }
        const int64_t t1 = now_us();
        if (st != QML_OK)
            qml_log(QML_LOG_WARN, "exec", "prefill pass of %u rows on the runner: %s", batch->n_tokens, qml_last_error_detail());
        x->st.n_forward++;
        x->st.us_compute += t1 - t0;
        for (uint32_t s = 0; s < S && (x->ring_r || x->n_rec); s++)
        {
            const qml_batch_seq_t & sq = batch->seqs[s];
            if (st == QML_OK)
                x->rs_pos[QML_CAST(size_t, sq.slot)] = sq.pos0 + QML_CAST(int32_t, sq.n_tokens), x->rs_owner[QML_CAST(size_t, sq.slot)] = sq.owner_hash;
            else
            {
                x->rs_pos[QML_CAST(size_t, sq.slot)] = -1;                       // the ring or recurrent states of the pass unknown
                if (x->ring_r)
                    std::fill(x->ring_row[QML_CAST(size_t, sq.slot)].begin(), x->ring_row[QML_CAST(size_t, sq.slot)].end(), -1);
            }
        }
        return st;
    }

    if (x->dec && x->spec->layer == QML_SPEC_LAYER_WIDE)
        return steps_pass(x, batch, logits);
    uint32_t all_rows = 0;
    for (uint32_t s = 0; s < S; s++)
        all_rows += batch->seqs[s].want_logits == 2;
    return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "a pass the runner does not take (%u rows, %u sequences, %u "
                         "wanting every row's logits)", batch->n_tokens, S, all_rows);
}

namespace
{
//------------------------------------------------------------
//Func : mrope_thw
//whether every rotated pair of the model's M-RoPE takes the t, h or w position (none the fourth section, which stays at 0):
//interleaved M-RoPE always (the engine turns pairs past the sections by t, as HF's apply_interleaved_mrope), sections in
//blocks (MROPE) when they cover the pairs
//  in: x — executor (M-RoPE)
// out: true when so
//------------------------------------------------------------
bool mrope_thw(const qml_exec * x)
{
    const int32_t * sec = x->m->hparams.rope_sections;
    const int32_t n = sec[0] + sec[1] + sec[2] + sec[3];
    if (n <= 0)
        return false;
    for (uint32_t k = 0; k < x->n_rot / 2; k++)
    {
        const int32_t c = QML_CAST(int32_t, k) % n;
        const bool thw = x->rope_mode == k_rope_imrope || c < sec[0] + sec[1] + sec[2];   // IMROPE: every pair (qml_tensor_rope_kv)
        if (!thw)
            return false;
    }
    return true;
}
} // namespace

//------------------------------------------------------------
//Func : qml_exec_shift_k
//rotates stored K rows of a slot by delta positions in every layer
//  in: x — executor; slot — span; row0, n — rows; delta — positions to add
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
//------------------------------------------------------------
//Func : qml_exec_step_wait
//  in: x
// out: none (the runner's queued decode step done or dropped: qml_runner_step_wait; --gpus: every GPU's runner)
//------------------------------------------------------------
void qml_exec_step_wait(qml_exec_t * x)
{
    if (x && x->n_gpus > 1)
        for (qml_runner_t * d : x->stages)
            qml_runner_step_wait(d);
    else if (x && x->dec)
        qml_runner_step_wait(x->dec);
}

qml_status_t qml_exec_shift_k(qml_exec_t * x, uint32_t slot, uint32_t row0, uint32_t n, int32_t delta)
{
    if (x->ds41)                                        // its rows are its own (the pool's are bookkeeping): nothing to turn
        return QML_OK;
    qml_exec_step_wait(x);
    if (!n || !delta)
        return QML_OK;
    qml_kv_slot_info_t info;
    qml_kv_pool_slot_info(x->pool, slot, &info);
    if (slot < x->n_slots && row0 < info.ro_tokens)
    {
        // copy-on-write of a shared prefix before rows of it are rotated in place
        const qml_status_t us = qml_kv_pool_unshare(x->pool, slot);
        if (us != QML_OK)
            return us;
        qml_kv_pool_slot_info(x->pool, slot, &info);
    }
    if (slot >= x->n_slots || QML_CAST(uint64_t, row0) + n > info.mapped_tokens || row0 < info.ro_tokens)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "shift_k: rows [%u, %u) of slot %u (mapped %u, read-only %u)",
                             row0, row0 + n, slot, info.mapped_tokens, info.ro_tokens);
    // the rotation (qml_tensor_rope_shift): pool layers with RoPE without the YaRN ramp (MLA: its rope part); a
    // sliding-window ring rotates the runs of entries that hold the rows (the others by 0: unchanged). M-RoPE moved by the same delta in its t, h and w sections is the
    // NEOX rotation by delta (its pairs are NEOX pairs) when every pair belongs to one of them (Qwen3.5: 11 / 11 / 10 of 32;
    // before, its TAWT archive failed here and the request answered 400)
    {
        const qml_hparams_t & hp = x->m->hparams;
        // MLA: the rope part at the end of the K row, ggml's YaRN ramp in the layers' factors (runner_open)
        const bool runner_mla = x->mla;
        bool runner_ok = x->be->kind == QML_BACKEND_CUDA && (!x->mrope || mrope_thw(x)) && (x->spec->layer != QML_SPEC_LAYER_MLA || runner_mla);
        for (uint32_t l = 0; l < hp.n_layer && runner_ok; l++)
            runner_ok = x->L[l].rec || !x->L[l].writes_kv || QML_FLOAT_EQ(rope_of(hp, x->L[l].swa).ext_factor, 0.0f) || runner_mla;
        if (!runner_ok)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "shift_k: a rotation the runner does not make");
        // --gpus: each GPU's layers with that GPU current, on a stream of its own there, in its mirror of the pool
        for (uint32_t g = 0; g < x->n_gpus; g++)
        {
            if (x->n_gpus > 1)
            {
                if (x->stage_st.size() < x->n_gpus)
                    x->stage_st.resize(x->n_gpus, nullptr);
                if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess)
                {
                    cudaSetDevice(0);
                    return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "shift_k: GPU %u", g);
                }
            }
            cudaStream_t & sst = g ? x->stage_st[g] : x->sdpa_st;
            if (!sst && cudaStreamCreateWithFlags(&sst, cudaStreamNonBlocking) != cudaSuccess)
            {
                if (x->n_gpus > 1)
                    cudaSetDevice(0);
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "shift_k: stream");
            }
            const uint64_t row_off = QML_CAST(uint64_t, slot) * x->span + QML_CAST(uint64_t, row0) * x->bpt;
            const uint64_t kv_base = x->n_gpus > 1 ? qml_kv_pool_base(qml_kv_pool_on_device(x->pool, QML_CAST(int32_t, g))) : qml_kv_pool_base(x->pool);
            for (uint32_t l = 0; l < hp.n_layer; l++)
            {
                const layer_t & y = x->L[l];
                if (y.rec || !y.writes_kv || hp.rope_kind == QML_ROPE_NONE)   // no rotation: moved rows stay as they are
                    continue;
                if (x->n_gpus > 1 && x->layer_dev[l] != g)
                    continue;                                   // another GPU's layer
                const rope_t r = rope_of(hp, y.swa);
                qml_tensor_rope_shift_t a{};
                a.k = QML_PTR_CAST(char *, kv_base) + row_off + qml_kv_pool_k_offset(x->pool, y.kvl) +
                      (runner_mla ? QML_CAST(uint64_t, y.D - QML_CAST(uint32_t, y.n_rot)) * 2 : 0);   // MLA: the latent stays
                a.row_stride = x->bpt, a.n_rows = n, a.hkv = y.HKV, a.d = y.D, a.n_rot = QML_CAST(uint32_t, y.n_rot);
                a.neox = x->rope_mode == k_rope_neox || x->mrope ? 1 : 0, a.theta_scale = powf(r.base, -2.0f / QML_CAST(float, y.n_rot));
                a.freq_scale = r.scale, a.freq_factors = y.freqs;
                a.delta = delta, a.kv_dtype = x->kv_dtype;
                if (y.runner_ring[0])
                {
                    // the slot's ring entries holding rows [row0, row0 + n), by runs of consecutive entries
                    char * k0 = QML_PTR_CAST(char *, y.runner_ring[0]) + QML_CAST(uint64_t, slot) * y.ring_span;
                    const std::vector<int32_t> & rr = x->ring_row[slot];
                    auto in = [&](uint32_t e) { return rr[e] >= QML_CAST(int32_t, row0) && rr[e] < QML_CAST(int32_t, row0 + n); };
                    for (uint32_t e = 0; e < x->ring_r;)
                    {
                        if (!in(e))
                        {
                            e++;
                            continue;
                        }
                        uint32_t e1 = e;
                        while (e1 < x->ring_r && in(e1))
                            e1++;
                        a.k = k0 + QML_CAST(uint64_t, e) * y.ring_stride, a.row_stride = y.ring_stride, a.n_rows = e1 - e;
                        if (qml_tensor_rope_shift(&a, sst) != QML_TENSOR_OK)
                        {
                            if (x->n_gpus > 1)
                                cudaSetDevice(0);
                            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "shift_k: ring of layer %u", l);
                        }
                        e = e1;
                    }
                    continue;
                }
                if (qml_tensor_rope_shift(&a, sst) != QML_TENSOR_OK)
                {
                    if (x->n_gpus > 1)
                        cudaSetDevice(0);
                    return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "shift_k: layer %u", l);
                }
            }
            if (cudaStreamSynchronize(sst) != cudaSuccess)
            {
                if (x->n_gpus > 1)
                    cudaSetDevice(0);
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "shift_k: %s", cudaGetErrorString(cudaGetLastError()));
            }
        }
        if (x->n_gpus > 1)
            cudaSetDevice(0);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_exec_stats
//  in: x — executor; out (out) — cumulative times
// out: none
//------------------------------------------------------------
void qml_exec_stats(const qml_exec_t * x, qml_exec_stats_t * out)
{
    *out = x->st;
}

//------------------------------------------------------------
//Func : qml_exec_pool
//  in: x — executor
// out: the span-layout pool the executor reads and writes
//------------------------------------------------------------
qml_kv_pool_t * qml_exec_pool(qml_exec_t * x)
{
    return x->pool;
}

//------------------------------------------------------------
//Func : qml_exec_state_bytes
//  in: x — executor
// out: bytes of one slot's recurrent states (0 without recurrent layers)
namespace
{
//------------------------------------------------------------
//Func : ring_row_bytes
//  in: x — executor
// out: bytes of one row of every ring layer, K and V (0 without a ring)
//------------------------------------------------------------
uint64_t ring_row_bytes(const qml_exec * x)
{
    uint64_t n = 0;
    for (const layer_t & y : x->L)
        if (y.runner_ring[0])
            n += 2 * ring_nb(y);
    return n;
}

//------------------------------------------------------------
//Func : ring_window_has
//  in: x — executor; slot; pos — position
// out: true when the ring holds every row of the window before pos (pos - n_swa + 1 .. pos - 1)
//------------------------------------------------------------
bool ring_window_has(const qml_exec * x, uint32_t slot, int32_t pos)
{
    const int32_t lo = std::max<int32_t>(0, pos - QML_CAST(int32_t, x->m->hparams.n_swa) + 1);
    int32_t have = 0;
    for (int32_t r : x->ring_row[slot])
        have += r >= lo && r < pos;
    return have == pos - lo;
}
} // namespace

//------------------------------------------------------------
//Func : qml_exec_state_bytes
//  in: x
// out: bytes of one slot's state: recurrent states, and with a sliding-window ring the window before the state
//      position (n_swa - 1 rows of every ring layer, K and V)
//------------------------------------------------------------
uint64_t qml_exec_state_bytes(const qml_exec_t * x)
{
    if (x->ds41)                                        // the DeepSeek-V4.1 executor's slot state (deepseek41_state_save)
        return deepseek41_state_bytes();
    uint64_t n = 0;
    for (const layer_t & y : x->L)
        if (y.rec)
            n += rs_bytes(y, 0) + rs_bytes(y, 1);
    if (x->ring_r)
        n += QML_CAST(uint64_t, x->m->hparams.n_swa - 1) * ring_row_bytes(x);
    n += x->ple_hist_at.size() * (x->ple_h_nb + x->ple_c_nb);   // n-gram per-layer embedding histories (ple_io)
    return n;
}

//------------------------------------------------------------
//Func : qml_exec_state_save
//  in: x; slot; dst (out), bytes; pos, owner (out)
// out: QML_OK, QML_ERR_INVALID_ARG (also: the ring lacks a window row)
//------------------------------------------------------------
qml_status_t qml_exec_state_save(qml_exec_t * x, uint32_t slot, void * dst, uint64_t bytes, int32_t * pos, uint64_t * owner)
{
    if (x->ds41)                                        // the slot's whole state where it stands
    {
        if (slot >= x->n_slots || x->ds_pos[slot] < 0 || deepseek41_state_save(QML_CAST(int, slot), x->ds_pos[slot], dst, QML_CAST(size_t, bytes)) != x->ds_pos[slot])
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "DeepSeek-V4.1: slot %u holds no state to save", slot);
        *pos = x->ds_pos[slot], *owner = x->ds_owner[slot];
        return QML_OK;
    }
    qml_exec_step_wait(x);
    if ((!x->n_rec && !x->ring_r) || slot >= x->n_slots || bytes != qml_exec_state_bytes(x) || x->rs_pos[slot] < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "state save: slot %u, %llu bytes", slot, QML_CAST(unsigned long long, bytes));
    *pos = x->rs_pos[slot];
    *owner = x->rs_owner[slot];
    return qml_exec_state_save_at(x, slot, x->rs_pos[slot], x->rs_owner[slot], dst, bytes);
}

//------------------------------------------------------------
//Func : qml_exec_state_can
//  in: x; slot; pos; owner
// out: 1 / 0
//------------------------------------------------------------
int qml_exec_state_can(const qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner)
{
    if (x->ds41)                                        // where the slot stands, or where its last prompt ended but one row
        return slot < x->n_slots && x->ds_owner[slot] == owner && x->ds_pos[slot] >= 0 &&
                       (pos == x->ds_pos[slot] || pos == deepseek41_turn_start(QML_CAST(int, slot))) ? 1 : 0;
    if ((!x->n_rec && !x->ring_r) || slot >= x->n_slots || x->rs_pos[slot] < 0 || x->rs_owner[slot] != owner || pos < 0 || pos > x->rs_pos[slot])
        return 0;
    if (x->n_rec && pos != x->rs_pos[slot] && !(x->rs_rows && x->rs_pos[slot] - pos <= QML_CAST(int32_t, x->rs_back[slot])))
        return 0;                                               // recurrent states only where they stand (or a check's rows before)
    return !x->ring_r || ring_window_has(x, slot, pos) ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_exec_state_save_at
//  in: x; slot; pos; owner; dst (out), bytes
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_exec_state_save_at(qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner, void * dst, uint64_t bytes)
{
    if (x->ds41)                                        // only where the slot stands (qml_exec_state_can)
    {
        if (!qml_exec_state_can(x, slot, pos, owner) || deepseek41_state_save(QML_CAST(int, slot), pos, dst, QML_CAST(size_t, bytes)) != pos)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "DeepSeek-V4.1: slot %u does not stand at %d", slot, pos);
        return QML_OK;
    }
    qml_exec_step_wait(x);
    if (bytes != qml_exec_state_bytes(x) || !qml_exec_state_can(x, slot, pos, owner))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "state save: slot %u at %d (states at %d), %llu bytes", slot, pos,
                             slot < x->n_slots ? x->rs_pos[slot] : -1, QML_CAST(unsigned long long, bytes));
    rs_rewind(x, slot, pos, owner);
    uint8_t * at = QML_PTR_CAST(uint8_t *, dst);
    for (const layer_t & y : x->L)
        if (y.rec)
        {
            for (int k = 0; k < 2; k++)
            {
                rs_io(x, y, k, slot, at, nullptr);
                at += rs_bytes(y, k);
            }
        }
    if (x->ring_r)
    {
        // the window rows before pos in position order, per ring layer K rows then V rows; rows before 0 are zero
        const int32_t p = pos, w1 = QML_CAST(int32_t, x->m->hparams.n_swa) - 1, R = QML_CAST(int32_t, x->ring_r);
        std::vector<int32_t> entry(QML_CAST(size_t, w1), -1);
        for (int32_t k = 0; k < R; k++)
        {
            const int32_t r = x->ring_row[slot][QML_CAST(size_t, k)];
            if (r >= p - w1 && r < p)
                entry[QML_CAST(size_t, r - (p - w1))] = k;
        }
        std::vector<uint8_t> ring;
        const uint32_t nm = ring_mapped(x, slot);              // entries holding rows are backed; the others are not read
        for (const layer_t & y : x->L)
            if (y.runner_ring[0])
                for (int kv = 0; kv < 2; kv++)
                {
                    const size_t rb = ring_nb(y);
                    ring.resize(QML_CAST(size_t, R) * rb);
                    ring_io(x, y, kv, slot, 0, nm, ring.data(), nullptr);
                    for (int32_t i = 0; i < w1; i++, at += rb)
                        if (entry[QML_CAST(size_t, i)] >= 0)
                            memcpy(at, ring.data() + QML_CAST(size_t, entry[QML_CAST(size_t, i)]) * rb, rb);
                        else
                            memset(at, 0, rb);
                }
    }
    if (!x->ple_hist_at.empty())
        ple_io(x, slot, at, nullptr);                          // the n-gram per-layer embedding histories last
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_exec_state_load
//  in: x; slot; src, bytes; pos, owner
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_exec_state_load(qml_exec_t * x, uint32_t slot, const void * src, uint64_t bytes, int32_t pos, uint64_t owner)
{
    if (x->ds41)
    {
        if (slot >= x->n_slots)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "slot %u", slot);
        const int at = deepseek41_state_load(QML_CAST(int, slot), src, QML_CAST(size_t, bytes));
        x->ds_pos[slot] = at == pos ? pos : -1, x->ds_owner[slot] = owner;
        if (at != pos)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "DeepSeek-V4.1: a state of position %d, not %d", at, pos);
        return QML_OK;
    }
    qml_exec_step_wait(x);
    if ((!x->n_rec && !x->ring_r) || slot >= x->n_slots || bytes != qml_exec_state_bytes(x) || pos < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "state load: slot %u, %llu bytes", slot, QML_CAST(unsigned long long, bytes));
    const uint8_t * at = QML_PTR_CAST(const uint8_t *, src);
    for (const layer_t & y : x->L)
        if (y.rec)
        {
            for (int k = 0; k < 2; k++)
            {
                rs_io(x, y, k, slot, nullptr, at);
                at += rs_bytes(y, k);
            }
        }
    if (x->ring_r)
    {
        // the window rows (positions pos - w1 .. pos - 1, saved in that order) to their entries: position k at k mod R
        const int32_t w1 = QML_CAST(int32_t, x->m->hparams.n_swa) - 1, R = QML_CAST(int32_t, x->ring_r);
        std::vector<int32_t> & rr = x->ring_row[slot];
        std::fill(rr.begin(), rr.end(), -1);
        qml_kv_pool_set_used(x->ring_pool, slot, 0);
        const qml_status_t bst = ring_back(x, slot, (QML_CAST(uint32_t, pos) + 127) / 128 * 128);
        if (bst != QML_OK)
            return qml_error_set(bst, "state load: slot %u: sliding-window ring: %s", slot, qml_last_error_detail());
        const int32_t k0 = std::max(0, pos - w1), skip = k0 - (pos - w1);   // saved rows before position 0 are zero
        for (const layer_t & y : x->L)
            if (y.runner_ring[0])
                for (int kv = 0; kv < 2; kv++)
                {
                    const size_t rb = ring_nb(y);
                    for (int32_t k = k0; k < pos;)
                    {
                        const int32_t e = k % R, m = std::min(pos - k, R - e);   // rows up to the ring's end, then from entry 0
                        ring_io(x, y, kv, slot, QML_CAST(uint32_t, e), QML_CAST(uint32_t, m), nullptr, at + QML_CAST(size_t, k - k0 + skip) * rb);
                        k += m;
                    }
                    at += QML_CAST(size_t, w1) * rb;
                }
        for (int32_t k = k0; k < pos; k++)
            rr[QML_CAST(size_t, k % R)] = k;
    }
    if (!x->ple_hist_at.empty())
        ple_io(x, slot, nullptr, at);                          // the n-gram per-layer embedding histories last
    if (x->rs_rows)
        x->rs_back[slot] = 0;
    x->rs_pos[slot] = pos;
    x->rs_owner[slot] = owner;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_exec_state_copy
//  in: x; src, dst — slots; owner
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_exec_state_copy(qml_exec_t * x, uint32_t src, uint32_t dst, uint64_t owner)
{
    if (x->ds41)
    {
        if (src >= x->n_slots || dst >= x->n_slots || deepseek41_state_copy(QML_CAST(int, src), QML_CAST(int, dst)) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "slots %u -> %u", src, dst);
        x->ds_pos[dst] = x->ds_pos[src], x->ds_owner[dst] = owner;
        return QML_OK;
    }
    qml_exec_step_wait(x);
    if (!x->ple_hist_at.empty() && !x->n_rec && !x->ring_r)       // the histories stand where the recurrent states do (rs_pos)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "state copy: a per-layer embedding of kind ngram without recurrent layers");
    if (!x->n_rec && !x->ring_r)
        return QML_OK;
    if (src >= x->n_slots || dst >= x->n_slots || x->rs_pos[src] < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "state copy: slots %u -> %u", src, dst);
    // device to device through a small graph would need the allocator; the states are a few MB per slot
    std::vector<uint8_t> buf;
    if (x->ring_r)
    {
        qml_kv_pool_set_used(x->ring_pool, dst, 0);
        const qml_status_t bst = ring_back(x, dst, ring_mapped(x, src));
        if (bst != QML_OK)
            return qml_error_set(bst, "state copy: slot %u: sliding-window ring: %s", dst, qml_last_error_detail());
    }
    for (const layer_t & y : x->L)
        if (y.rec)
            for (int k = 0; k < 2; k++)
            {
                buf.resize(rs_bytes(y, k));
                rs_io(x, y, k, src, buf.data(), nullptr);
                rs_io(x, y, k, dst, nullptr, buf.data());
            }
        else if (y.runner_ring[0])
            for (int kv = 0; kv < 2; kv++)
            {
                // the source's backed entries (the others hold no row) to the same entries of the destination (backed above)
                const uint32_t nm = ring_mapped(x, src);
                buf.resize(QML_CAST(size_t, nm) * ring_nb(y));
                ring_io(x, y, kv, src, 0, nm, buf.data(), nullptr);
                ring_io(x, y, kv, dst, 0, nm, nullptr, buf.data());
            }
    if (!x->ple_hist_at.empty())                        // the n-gram per-layer embedding histories
    {
        buf.resize(x->ple_hist_at.size() * (x->ple_h_nb + x->ple_c_nb));
        ple_io(x, src, buf.data(), nullptr);
        ple_io(x, dst, nullptr, buf.data());
    }
    if (x->ring_r)
        x->ring_row[dst] = x->ring_row[src];
    if (x->rs_rows)
        x->rs_back[dst] = 0;
    x->rs_pos[dst] = x->rs_pos[src];
    x->rs_owner[dst] = owner;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_exec_state_at
//  in: x; slot; owner
// out: position of the states for that owner, -1 otherwise (0 without recurrent layers or a ring)
//------------------------------------------------------------
int32_t qml_exec_state_at(const qml_exec_t * x, uint32_t slot, uint64_t owner)
{
    if (x->ds41)
        return slot < x->n_slots && x->ds_owner[slot] == owner ? x->ds_pos[slot] : -1;
    if (!x->n_rec && !x->ring_r)
        return 0;
    if (slot >= x->n_slots || x->rs_owner[slot] != owner)
        return -1;
    return x->rs_pos[slot];
}

//------------------------------------------------------------
//Func : qml_exec_state_back
//  in: x
// out: 1 when the executor keeps a state where a slot's answer started (the DeepSeek-V4.1 executor: its last prompt's end
//      but one row), so a slot with states can go back there (answer_align); 0 otherwise
//------------------------------------------------------------
int qml_exec_state_back(const qml_exec_t * x)
{
    return x && x->ds41 ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_exec_state_rebase
//  in: x; slot; pos; owner
// out: QML_OK, QML_ERR_INVALID_ARG (a ring stands only where its rows are: qml_exec_state_cut)
//------------------------------------------------------------
qml_status_t qml_exec_state_rebase(qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner)
{
    if (x->ds41)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "DeepSeek-V4.1: no rebase");
    qml_exec_step_wait(x);
    if (!x->n_rec && !x->ring_r)
        return QML_OK;
    if (slot >= x->n_slots || x->rs_owner[slot] != owner || x->rs_pos[slot] < 0 || pos < 0 || (x->ring_r && pos != x->rs_pos[slot]))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "state rebase: slot %u", slot);
    x->rs_pos[slot] = pos;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_exec_state_cut
//  in: x; slot; a, L — rows [a, a + L) removed; owner
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_exec_state_cut(qml_exec_t * x, uint32_t slot, uint32_t a, uint32_t L, uint64_t owner)
{
    if (x->ds41)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "DeepSeek-V4.1: its states are not stored or moved");
    qml_exec_step_wait(x);
    if (!x->ple_hist_at.empty())                        // the per-layer embedding's histories: saved and loaded only (ple_io)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "state of a per-layer embedding of kind ngram: saved and loaded only");
    if ((!x->n_rec && !x->ring_r) || !L)
        return QML_OK;
    if (slot >= x->n_slots || x->rs_owner[slot] != owner || x->rs_pos[slot] < QML_CAST(int32_t, a + L))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "state cut: slot %u, rows [%u, %u), state at %d", slot, a,
                             a + L, x->rs_pos[slot]);
    if (x->ring_r)
    {
        // rows past the cut stand L lower: each row of the new window (positions p - w1 .. p - 1 after the cut) moves from
        // entry (k + L) mod R to k mod R; other rows leave the map (only the window is read again)
        const int32_t R = QML_CAST(int32_t, x->ring_r), p = x->rs_pos[slot] - QML_CAST(int32_t, L), k0 = std::max<int32_t>({ 0, p - QML_CAST(int32_t, x->m->hparams.n_swa) + 1, QML_CAST(int32_t, a) });
        std::vector<int32_t> & rr = x->ring_row[slot];
        // every row of the new window must still be in the ring: the rows of the cut span and the tail took R entries
        // after the rows before the cut, so a long span overwrote some of those (a reference-data block of 1,538 rows or
        // more on Gemma 4: ring 2,560, window 1,024). Nothing is changed then: the caller drops the slot's KV
        // and the next request computes it again (before, the cut went on and that request failed on the missing rows)
        for (int32_t k = std::max<int32_t>(0, p - QML_CAST(int32_t, x->m->hparams.n_swa) + 1); k < p; k++)
        {
            const int32_t from = k < QML_CAST(int32_t, a) ? k : k + QML_CAST(int32_t, L);
            if (rr[QML_CAST(size_t, from % R)] != from)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG),
                                     "state cut: slot %u, rows [%u, %u): row %d of the window after the cut is no longer in the ring", slot, a,
                                     a + L, from);
        }
        std::vector<uint8_t> buf;
        for (const layer_t & y : x->L)
            if ((y.runner_ring[0]) && k0 < p)
                for (int kv = 0; kv < 2; kv++)
                {
                    const size_t rb = ring_nb(y);
                    buf.resize(QML_CAST(size_t, p - k0) * rb);
                    for (int32_t k = k0; k < p;)                        // all read before any is written (entries may overlap)
                    {
                        const int32_t e = (k + QML_CAST(int32_t, L)) % R, m = std::min(p - k, R - e);
                        ring_io(x, y, kv, slot, QML_CAST(uint32_t, e), QML_CAST(uint32_t, m), buf.data() + QML_CAST(size_t, k - k0) * rb, nullptr);
                        k += m;
                    }
                    for (int32_t k = k0; k < p;)
                    {
                        const int32_t e = k % R, m = std::min(p - k, R - e);
                        ring_io(x, y, kv, slot, QML_CAST(uint32_t, e), QML_CAST(uint32_t, m), nullptr, buf.data() + QML_CAST(size_t, k - k0) * rb);
                        k += m;
                    }
                }
        std::vector<int32_t> moved(rr.size(), -1);
        for (int32_t k = std::max<int32_t>(0, p - QML_CAST(int32_t, x->m->hparams.n_swa) + 1); k < p; k++)
        {
            const int32_t from = k < QML_CAST(int32_t, a) ? k : k + QML_CAST(int32_t, L);   // rows before the cut keep their entry
            if (rr[QML_CAST(size_t, from % R)] == from)
                moved[QML_CAST(size_t, k % R)] = k;
        }
        rr = moved;
    }
    x->rs_pos[slot] -= QML_CAST(int32_t, L);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_exec_state_rewind
//  in: x; slot; pos; owner
// out: QML_OK, QML_ERR_INVALID_ARG (recurrent states elsewhere, or the window rows not in the ring)
//------------------------------------------------------------
qml_status_t qml_exec_state_rewind(qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner)
{
    if (x->ds41)                                        // to where it stands, or back to where its last prompt ended but one row
    {
        if (slot < x->n_slots && x->ds_owner[slot] == owner && x->ds_pos[slot] >= 0 && x->ds_pos[slot] == pos)
            return QML_OK;
        if (slot < x->n_slots && x->ds_owner[slot] == owner && x->ds_pos[slot] >= 0 && pos >= 0 &&
            pos == deepseek41_turn_start(QML_CAST(int, slot)) && deepseek41_rewind(QML_CAST(int, slot)) == pos)
        {
            x->ds_pos[slot] = pos;
            return QML_OK;
        }
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "DeepSeek-V4.1: back to %d not kept", pos);
    }
    qml_exec_step_wait(x);
    if (rs_rewind(x, slot, pos, owner))
        return QML_OK;
    if (!x->ple_hist_at.empty())                        // the per-layer embedding's histories: saved and loaded only (ple_io)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "state of a per-layer embedding of kind ngram: saved and loaded only");
    if (!x->n_rec && !x->ring_r)
        return QML_OK;
    if (slot >= x->n_slots || x->rs_owner[slot] != owner || x->rs_pos[slot] < pos || pos < 0 || (x->n_rec && pos != x->rs_pos[slot]) ||
        (x->ring_r && !ring_window_has(x, slot, pos)))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "state rewind: slot %u to %d (state at %d)", slot, pos,
                             x->rs_pos[slot]);
    if (x->ring_r)
        for (int32_t & r : x->ring_row[slot])
            if (r >= pos)
                r = -1;
    x->rs_pos[slot] = pos;
    return QML_OK;
}
