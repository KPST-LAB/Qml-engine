// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// runner/qml_runner.cpp — the runner's decode path (qml_runner.h). One step:
//   checks of the sequences (slot range, one sequence per slot, rows in the slot) -> the step table into pinned memory
//   -> one copy to the device -> the CUDA graph of this step size (captured once: embedding, per layer norm and int8
//   codes, Q / K / V, RoPE and KV writes, attention, output projection, norm, FFN or experts; final norm, logits) ->
//   logits to the host. Mixed precision: quantized weights take int8 inputs (32-value groups,
//   as ggml's q8_1), the output projection takes the attention's fp32 rows, the router fp32.

#include "runner/qml_runner.h"
#include "runner/qml_runner_cpu.h"

#include "common/qml_common.h"
#include "common/qml_env.h"
#include "qml/qml_types.h"
#include "attention/qml_attention.h"
#include "attention/qml_attention_sdpa.h"
#include "device/qml_device.h"

#include <cuda.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <map>
#include <numeric>
#include <tuple>
#include <vector>

//------------------------------------------------------------
//Type : qml_runner — the model description, step buffers, captured graphs
//------------------------------------------------------------
//------------------------------------------------------------
//Type : wide_rows_t — the rows of Mistral 5's wide blocks (wide_block): the streams [rows][wide_n][E], the reads, the gated
//delta product's projections, conv, expanded steps and output, the FFN's and the latent MoE's rows (wide_alloc)
//------------------------------------------------------------
struct wide_rows_t
{
    float *  s = nullptr, * xs = nullptr, * xn = nullptr, * xm = nullptr, * xf = nullptr, * u = nullptr, * u2 = nullptr, * cat = nullptr, * cv = nullptr,
             * qk = nullptr, * q3 = nullptr, * k3 = nullptr, * v3 = nullptr, * g3 = nullptr, * b3 = nullptr, * o3 = nullptr, * z = nullptr,
             * a = nullptr, * b = nullptr, * g = nullptr, * ff = nullptr, * lat = nullptr, * ls = nullptr, * ls2 = nullptr, * lg = nullptr;
    uint32_t cap = 0;
    float ** all() { return &s; }
    static constexpr size_t n_bufs = 25;
};

struct stage_queue_t;

struct qml_runner
{
    qml_runner_model_t              m{};
    std::vector<qml_runner_layer_t> layers;
    std::vector<qml_runner_layer_t> layers_gen;            // generation layers (m.layers_gen), swapped in for a pass of them (gen_swap_t)
    // reasoning-effort steering (Raon-1 mini): per layer with a steer vector, [2][E] = the vector times steer_alpha and times
    // steer_alpha_off (made at create, steer_make), row 1 for a sequence with think_off; null for the other layers
    float *                      steer_tab = nullptr;
    std::vector<const float *>   steer_rows;
    std::vector<std::pair<uint32_t, uint32_t>> pf_think_off;   // rows of the current pass with think_off: (first row, rows)
    uint32_t                     max_seqs = 0;
    uint32_t                     step_seqs = 0;           // sequences of one decode step (step_seqs_of); more run as consecutive steps
    cudaStream_t                 st = nullptr;
    // device buffers (sized for max_seqs), all in buf from 4 KB boundaries
    void *                       buf = nullptr;
    // the expert cache (m.expert_keep_bytes): per layer (index as layers; empty: none) its part of the tables and the pools in xc_mem
    struct xcache_t
    {
        int32_t *  slot = nullptr, * expert = nullptr;
        uint32_t * stamp = nullptr;
        void *     gate = nullptr, * up = nullptr, * down = nullptr;
        uint32_t   key0 = 0;                                // the layer's part of the one table
    };
    std::vector<xcache_t>        xc;
    uint32_t                     xc_slots = 0;            // slots of the pools (shared by the layers)
    uint32_t                     xc_active = 0;           // slots in use: xc_slots, or xc_lend.keep while the last ones are lent
    // the pools in virtual memory when slots can be lent (m.expert_lend_bytes): per pool (gate, up, down) its range, the
    // physical memory of the slots kept and of the lendable ones, those slots' first byte; the first slot that can be lent
    struct xlend_t
    {
        CUdeviceptr                  va[3] = {};
        size_t                       bytes[3] = {}, head[3] = {}, tail[3] = {};
        CUmemGenericAllocationHandle hh[3] = {}, ht[3] = {};
        uint32_t                     keep = 0;
        uint32_t                     users = 0;   // who wants the slots lent: 1 qml_runner_expert_lend, 2 the prefill passes
        bool                         on = false, lent = false;
        int                          dev = 0;
        int                          peer = -1;           // --expert-peer: the other GPU, which writes copies into the pools

    }                            xc_lend;
    uint64_t                     xc_nb2[3] = {};          // bytes between two slots of the gate, up and down pools
    // exclusive tiers (m.expert_ram_slots): the spare lists on the device ([1 + 2 n]: n, pool slots, RAM slots), the slots
    // qml_runner_expert_put filled so far, where it put each expert (host copy of the table: slot, -(RAM slot + 2), -1 none)
    int32_t *                    xc_spare = nullptr;
    uint32_t                     xc_nspare = 0, xc_put_gpu = 0, xc_put_ram = 0;
    std::vector<int32_t>         xc_where;
    // n-gram tables in host memory the GPU does not read (qml_runner_layer_t.ple_table_host): the host gathering's buffers
    // of decode steps (made with the runner: the step graphs keep them) and of longer passes (grown)
    qml_tensor_ple_host_t        ple_hd{}, ple_hp{};
    void *                       xc_mem = nullptr;
    // m.expert_file: per layer what the host fetch reads (xfetch_t: the experts' file addresses and row bytes), the copy list's
    // host copy and the stage (pinned; the stage's device address) with what its slots hold (xstage_t); host threads that copy a
    // call's experts at once (xpool_t: several page faults in flight, so several reads of the disk)
    struct xpool_t;
    struct xstage_t
    {
        uint64_t                                   slot_bytes = 0;      // a slot: the largest layer's gate, up and down rows
        std::vector<int32_t>                       slot, key;           // [layers][experts] its slot (-1: none); a slot's expert
        std::vector<uint64_t>                      stamp;               // the fetch that used the slot last
        std::vector<uint8_t>                       pass;                // the slot's expert was read by a pass (xfetch_run)
        uint32_t                                   n_step = 0;          // experts a decode step's call can ask for at most
        uint32_t                                   last = UINT32_MAX;   // the last fetch's layer (key0): a smaller one is a new forward
        bool                                       big = false;         // this forward has several calls a layer (a long pass)
        std::vector<uint32_t>                      n_use;               // [layers][experts] fetches that asked for it
        std::vector<int32_t>                       pool;                // the expert in each device cache slot (-1: none)
        std::vector<uint8_t>                       on_gpu;              // [layers][experts] in the device cache
        uint64_t                                   clock = 0, n_ask = 0, n_read = 0;   // fetches; experts asked for, read from the file
        std::vector<std::pair<uint32_t, uint32_t>> todo;                // this fetch's experts to read: expert, slot
    };
    xstage_t                     xf_held;
    struct xfetch_t
    {
        xpool_t *       pool = nullptr;
        const uint8_t * gate = nullptr, * up = nullptr, * down = nullptr;
        uint64_t        gate_nb2 = 0, up_nb2 = 0, down_nb2 = 0, g = 0, u = 0, dn = 0;
        uint64_t        o_up = 0, o_down = 0;            // where a stage slot's up and down rows start (the largest layer's sizes)
        int32_t *       list = nullptr;
        uint8_t *       stage = nullptr;
        xstage_t *      held = nullptr;
        uint32_t        key0 = 0;
        bool            pass = false;                    // the calls of a prompt over several passes
        const xfetch_t * next = nullptr;                 // the next layer with fetched experts (none: the last one)
        uint32_t        n_all = 1;                       // layers of the model (xstage_t.slot: [n_all][experts])
    };
    std::vector<xfetch_t>        xf;                      // [2][layers]: the calls of steps and short prompts, of a prompt over several passes
    std::vector<uint32_t>        xf_next;                 // [n_slots]: the row where the slot's prompt goes on in the next pass (0: none)
    bool                         xf_split = false;        // the pass has part of a prompt over several passes
    xpool_t *                    xf_pool = nullptr;
    int32_t *                    xf_list = nullptr;
    uint8_t *                    xf_stage = nullptr, * xf_stage_dev = nullptr;
    // --expert-peer (m.expert_peer): the board in this GPU's memory (qml_tensor_moe_dec_t.peer_board), the other GPU, its stream
    // for qml_tensor_moe_peer_copy, the event before a MoE call (this GPU) and after the other GPU's copies (that GPU)
    uint32_t *                   peer_board = nullptr;
    int                          peer_dev = -1;
    cudaStream_t                 peer_st = nullptr;
    cudaEvent_t                  peer_fork = nullptr, peer_join = nullptr;
    // the expert cache's copies of a decode call on their own stream of this GPU beside the cached experts' pairs
    // (qml_tensor_moe_decode_split; copy_open), the events around them
    cudaStream_t                 cp_st = nullptr;
    cudaEvent_t                  cp_fork = nullptr, cp_join = nullptr;
    // --expert-host-cpu (m.expert_cpu): the job board (mapped host memory: host and device address), its capacity, the workers,
    // and per layer whether the CPU takes its experts (empty: none)
    qml_tensor_cpu_job_t *       cpu_job_h = nullptr, * cpu_job_d = nullptr;
    uint32_t                     cpu_rows = 0, cpu_pairs = 0, cpu_emax = 0;
    cpu_pool_t *                 cpu_pool = nullptr;
    std::vector<bool>            cpu_on;
    uint64_t                     xc_held = 0;      // pass buffers allocated before the cache (m.expert_keep_rows)
    uint64_t                     xc_pass_bytes = 0; // m.expert_lend_pass: the pass buffers' bytes, in the cache's lendable part
    float *                      h = nullptr, * x = nullptr, * c = nullptr, * o = nullptr, * act = nullptr, * logits = nullptr;
    float *                      act2 = nullptr;          // decode: [S][ff] up rows of a GELU-gated dense FFN (Gemma 3)
    // Mistral 5 (m.wide_n): the wide blocks' rows of the decode step (wd, max_seqs rows) and of the prefill pass (pw, grown
    // with the pass buffers: pf_grow)
    wide_rows_t                  wd, pw;
    // Mistral 5's sparse attention past m.idx_topk rows (idx_select): [rows][max_rows] scores, the chosen rows [rows][idx_topk],
    // their count [rows][2], the pass's query rows [rows][2], the attention's partials; for idx_cap query rows a call
    float *                      idx_scores = nullptr;
    uint32_t *                   idx_sel = nullptr, * idx_dsel = nullptr, * idx_dev = nullptr;
    void *                       idx_ws = nullptr;
    size_t                       idx_ws_bytes = 0;
    uint32_t                     idx_cap = 0;
    int8_t *                     xq = nullptr;            // int8 codes of the current input rows [S][max K] (mixed precision)
    float *                      xd = nullptr, * xs = nullptr;   // their group scales and sums [S][max K / 32]
    uint32_t                     kmax = 0;                // widest input row
    void *                       qh = nullptr;            // f16 [S][HQ][D]
    // latent attention with more query heads than the kernel takes per KV head (Raon-1 mini, 40): one group's Q copied out of
    // qh (f16 [S][HQ / G][D]) and its output (f32 [S][HQ / G][lat]); mla_groups_of
    void *                       mla_gq = nullptr;
    float *                      mla_go = nullptr;
    void *                       attn_ws = nullptr, * moe_ws = nullptr;
    size_t                       attn_ws_bytes = 0, moe_ws_bytes = 0;
    uint8_t *                    in_dev = nullptr;        // step table: tokens [S], rope table [S][3], attention table [S][2]
    uint8_t *                    in_host = nullptr;       // pinned mirror
    size_t                       in_bytes = 0;
    uint32_t                     ff = 0;                  // dense FFN width (0: expert layers only)
    struct graph_t
    {
        cudaGraphExec_t exec = nullptr;
        uint64_t        used = 0;                          // graph_tick of its last step (least recently used goes first)
    };
    std::map<uint64_t, graph_t>  graphs;                   // by step size, sampling kernel and attention rows (gkey_of), at most k_step_graphs_max
    uint64_t                     graph_tick = 0;
    std::map<uint64_t, uint32_t> graph_met;                // by gkey_of: steps of that shape without a graph so far (k_graph_after)
    // F16 / BF16 expert weights (no int8 decode kernel for them): router, then the weight-major expert block of short passes
    qml_tensor_moe_small_t *         small = nullptr;         // NULL: quantized experts (qml_tensor_moe_decode)
    qml_tensor_moe_mma_t *           sm_mma = nullptr;        // BF16 experts: short passes' block on mma.sync (else small)
    int32_t *                    sm_ids = nullptr;        // [max(S, small_rows)][top_k]
    float *                      sm_w = nullptr, * sm_lg = nullptr;   // [..][top_k], [..][n_expert]
    float *                      sm_act = nullptr;        // decode: [S][top_k][F] the activations (qml_tensor_moe_f16)
    float *                      sm_sum = nullptr;        // decode on bf16 tensor cores (dec_bf16_mma): [S][E] the expert block
    qml_tensor_dense_t *         dec_dense2 = nullptr;    // the plans of the decode step's calls on st2 (a workspace of their own: st2_plans)
    std::vector<void *>          dec_ab, dec_sh;          // st2_plans: a recurrent layer's [alpha | beta], a shared expert's [gate | up | its gate's row | 7
                                                          // zero rows] as one bf16 weight of n_embd columns, or NULL
    float *                      sh_gu = nullptr;         // st2_plans: that shared weight's products [S][2 F + 8]
    qml_tensor_dense_t *         dec_dense = nullptr;     // dec_bf16_mma: the BF16 output layer of decode steps on one fixed
                                                          // cuBLASLt plan for 1 .. max_seqs rows
    bool                         dec_fixed = false;       // fixed_dense: the decode steps' dense calls carry fixed_order
    std::vector<void *>          dec_qkv;                 // batch_invariant 0, dec_fixed: per layer the BF16 Q, K and V rows as one weight
                                                          // for the plan (NULL: the layer's projections stay on mvb_k)
    // tokens chosen on the GPU (qml_runner_step_tokens): per sequence temperature, top-k, top-p, min-p, position, seed and
    // the chosen id, device and pinned host (made on first use, before that step's graph is captured)
    uint8_t *                    tk_dev = nullptr, * tk_host = nullptr;
    // the same table for the rows a prefill pass draws (its own: a decode step queued ahead still reads tk_dev), made at
    // create: a pass on a nearly full GPU has nothing left to allocate
    uint8_t *                    pf_tk_dev = nullptr, * pf_tk_host = nullptr;
    void                      (* while_busy)(void *) = nullptr;   // qml_runner_set_while_busy
    void *                       while_busy_arg = nullptr;
    // step overlap (dec_overlap): the next step of the same sequences (one row on, the tokens this step chose, copied on the
    // device) is queued before this step's ids are read; tables twice (A for even, B for odd queued steps)
    uint8_t *                    tk_host2 = nullptr, * in_host2 = nullptr;
    cudaEvent_t                  tk_ev[2] = { nullptr, nullptr };   // after a queued step's ids reached its host table
    bool                         ahead = false;           // a step for the expected next call is queued (ahead_*)
    bool                         ergo_xn = false;         // Amazon Ergo: the attention's blend wrote the FFN input norm into g4_x (ergo_ffn)
    bool                         queued = false;          // the stream holds steps not waited for
    bool                         hold = false;            // the next qml_runner_step_tokens call queues no step ahead
    int                          ahead_ib = 0;            // its tables
    std::vector<qml_runner_seq_t> ahead_seqs;              // the call it serves: slots, rows, RoPE positions
    std::vector<int32_t>         ahead_tok;               // the tokens the call must bring (the ids returned last)
    std::vector<float>           ahead_t, ahead_tp, ahead_mp;
    std::vector<int32_t>         ahead_k;
    std::vector<uint64_t>        ahead_seed;
    // an MTP check queued ahead (dec_overlap with MTP layers): its table made on the device (qml_tensor_mtp_next) from the
    // check step before it, whose ids the host has not read when it is queued
    bool                         ahead_chk = false;       // the step queued ahead is such a check (ahead_seqs: positions, tokens and
    std::vector<int32_t>         ahead_draft;             //   drafts the call must bring, set once the step before was read)
    uint8_t *                    nx_dev = nullptr;        // qml_tensor_mtp_next's from, draft_prev, rows_held (int32 [max_seqs][6]),
    uint8_t *                    nx_host[2] = { nullptr, nullptr };   // device and pinned (tables A / B)
    int32_t *                    mtp_host2 = nullptr;     // the proposals of a step queued with tables B (mtp_host: A)
    std::vector<int32_t>         eog_host;                // the model's eog_ids (the drafts a call brings: qml_tensor_mtp_next's rule)
    int                          rec_line = 0;            // source line of the kernel call that failed in record (step errors)
    // recurrent layers (gated delta net) and the attention output gate: step buffers [S][..]
    float *                      r_qkv = nullptr, * r_conv = nullptr;   // [S][ch]: the projection, the conv output (Q | K | V)
    float *                      r_q = nullptr, * r_k = nullptr;        // [S][Hk][S_]: L2-normed Q, K
    float *                      r_z = nullptr, * r_o = nullptr, * r_on = nullptr;   // [S][d_inner]: output gate, delta net output, normed
    float *                      r_ab = nullptr, * r_g = nullptr, * r_b = nullptr;   // [S][2 Hv] alpha | beta, [S][Hv] gates
    void *                       gate_h = nullptr;                      // f16 [S][HQ][D] attention output gate (q_gate)
    float *                      sh_o = nullptr, * sh_s = nullptr;      // shared expert: its output [S][E], its gate's value [S]
    float *                      mtp_logits = nullptr;    // MTP: the MTP layer's logits [max_seqs][n_vocab]
    int32_t *                    mtp_ids = nullptr;       //   its proposed tokens (device [max_seqs]) and their host copy (pinned)
    int32_t *                    mtp_host = nullptr;
    int32_t *                    eog_dev = nullptr;       // the model's eog_ids on the device (NULL: none)
    int32_t *                    ban_dev = nullptr;       // the model's ban_ids on the device (NULL: none)
    uint8_t *                    mtp_zero = nullptr;      //   zeros as the draft's sampling table (greedy: temperature 0)
    int32_t *                    mtp_pf = nullptr;        // MTP in a prefill pass: each row's next token (device), rows held
    uint32_t                     mtp_pf_cap = 0;
    cudaStream_t                 st2 = nullptr;           // recurrent layers: the output gate's product beside the rest (captured
    cudaEvent_t                  ev_fork = nullptr, ev_join = nullptr;   //   as a branch of the step's graph)
    cudaEvent_t                  ev_ab = nullptr;         // a recurrent layer's alpha and beta on st2 are done (is_plan_rec)
    // prefill passes (qml_runner_prefill): buffers grow with the largest pass seen
    uint32_t                     pf_cap = 0;              // rows the pass buffers hold
    int                          pf_fail_line = 0;     // the line of pf_record whose kernel failed last (pf_fail)
    float *                      pf_h = nullptr, * pf_x = nullptr, * pf_c = nullptr, * pf_o = nullptr, * pf_t = nullptr, * pf_w = nullptr;
    void *                       pf_qh = nullptr;         // f16 [T][HQ][D]
    void *                       pf_xb = nullptr;         // expert models: the FFN site's normed rows as bf16 [T][E] (one conversion for the
                                                          // shared expert's gate and up and the experts' bf16 input)
    void *                       pf_mla_gq = nullptr;     // as mla_gq / mla_go for a pass's rows (pf_grow)
    float *                      pf_mla_go = nullptr;
    int32_t *                    pf_ids = nullptr;        // experts [T][top_k]
    float *                      pf_lg = nullptr;         // router logits [T][n_expert]
    uint8_t *                    pf_in = nullptr, * pf_in_host = nullptr;   // tokens [T], rope table [T][3], h / w [T][2]
    void *                       pf_attn_ws = nullptr;
    float *                      pf_ds = nullptr;         // deepstack parts of the pass's input rows [part][row][E] per block (Qwen3-VL)
    size_t                       pf_ds_cap = 0;           //   floats
    size_t                       pf_attn_ws_bytes = 0;
    qml_tensor_dense_t *             pf_dense[3] = {};        // weight matmuls by pass size class (pf_dense_of), made on first use
    // weight_cache_mb: the BF16 form of quantized weights of pf_dense_mm, by (weight, rows, row width); nullptr: not kept
    // (its conversion or its memory failed), converted per call
    std::map<std::tuple<const void *, uint32_t, uint32_t>, void *> pf_wcache;
    uint64_t                         pf_wcache_bytes = 0;
    float *                      pf_g = nullptr, * pf_u = nullptr;   // dense FFN: gate (then the activation) and up rows [T][ff]
    int8_t *                     pf_i8q = nullptr;        // int8 codes of a short pass's input rows [k_pf_i8_rows][pf_i8_k]
    float *                      pf_i8d = nullptr, * pf_i8s = nullptr;   // their scales and sums [k_pf_i8_rows][pf_i8_k / 32]
    uint32_t                     pf_i8_k = 0;
    const qml_device_ops_t *    dev = nullptr;           // the device's tensor-core kernel set (device), NULL: none
    uint32_t                     pipe_sms = 0;            // the device's SMs when its set says moe_down_pipe (down_pipe_k), else 0
    void *                       pf_moe = nullptr;        // its expert block
    // long passes (pf_long): cuDNN attention, the one-call expert
    // block, the router logits as one GEMM
    qml_attention_sdpa_t *              pf_sdpa = nullptr;       // NULL after pf_long: identity blocks missing or cuDNN not built
                                                                 // (latent attention: the plan of mla_long's heads)
    qml_attention_sdpa_t *              pf_sdpa_sink = nullptr;  // the same with per-head sinks (gpt-oss's full attention layers), NULL without
    qml_attention_sdpa_t *              pf_sdpa_few[2] = {}, * pf_sdpa_sink_few[2] = {};   // batch invariance: the two for calls of up to
                                                                 // k_pf_sdpa_few rows (the same bits), NULL: the plans above take them
    std::vector<uint32_t>           pf_own;                      // [slot] the pass's qml_runner_pass_seq_t.own_rows (pf_attn_split)
    qml_attention_sdpa_t *              pf_sdpa_full = nullptr;  // no causal mask (full-attention sequences, OpenVLA-OFT), k_pf_full_q rows a call
    bool                         pf_full_tried = false;
    int                          pf_ident = -1;           // KV blocks are the identity layout: -1 not checked yet, 0 / 1
    // KV rows of codes and scales (m.kv_dtype QML_DTYPE_I8): the K and V rows of a pass's sequences as f16, one layer at a time
    // (pf_kvf_set, qml_tensor_kv_f16), for the prefill attention kernels and cuDNN, which read f16 rows
    void *                       kvf = nullptr;           // f16 [kvf_cap][256] rows of K [HKV][D], then V [HKV][D]
    uint32_t                     kvf_cap = 0;             //   blocks of 256 rows it holds
    uint32_t *                   kvf_blk = nullptr;       // device [n_slots][kvf_bps]: a slot's blocks in kvf (qml_attention_t.blk)
    uint32_t                     kvf_bps = 0;
    uint32_t *                   kvf_tab = nullptr;       // device [kvf_tab_cap][3]: qml_tensor_kv_f16's table of the pass
    uint32_t                     kvf_tab_cap = 0, kvf_n = 0;
    std::vector<uint32_t>        kvf_blk_host, kvf_tab_host, kvf_row0;   // the tables' host forms; first kvf row of each slot
    qml_tensor_moe_t *               pf_bmoe = nullptr;
    qml_tensor_moe_mma_t *           pf_qmma = nullptr;       // batch invariance: quantized experts of short passes
    int                              pf_qmma_same = -1;       // 1: its bits are pf_bmoe's block's (0: they are not; -1: not compared, pf_qmma_check)
    // --expert-host: the one-call block's reserve at create (qml_tensor_moe_reserve's tokens, width, experts, stage bytes),
    // made again when m.expert_lend_pass has the block made again (pf_long): its buffers then never grow within a pass
    uint32_t                         pf_bmoe_rtok = 0, pf_bmoe_rF = 0, pf_bmoe_rexp = 0;
    size_t                           pf_bmoe_rstage = 0;
    uint32_t                     pf_bmoe_cap = 0;
    qml_tensor_gemm_plan_t *         pf_route = nullptr;
    bool                         pf_long_tried = false;
    // latent attention of long prefill sequences with each head's K and V on pf_sdpa (mla_long, made by pf_long): the padded
    // head width, the latent rows of a piece (bf16), its K and V products (f32), the slot's K and V (f16 [max_rows][HQ][D]),
    // a call's Q (f16, rows of two calls) and its output (f32)
    uint32_t                     mla_D = 0;
    void *                       mla_lb = nullptr, * mla_kx = nullptr, * mla_vx = nullptr, * mla_qx = nullptr;
    float *                      mla_kn = nullptr, * mla_vn = nullptr, * mla_o = nullptr;
    // gpt-oss style layers: attention by qml_attention_run (sinks, window, ring), experts by the decode kernel in pieces
    void *                       pf_nk_ws = nullptr;      // qml_attention_run partials
    size_t                       pf_nk_ws_bytes = 0;
    void *                       pf_dmoe_ws = nullptr;    // qml_tensor_moe_decode workspace for pf_dmoe_rows rows (first 256 bytes zero)
    size_t                       pf_dmoe_ws_bytes = 0;
    uint32_t                     pf_dmoe_rows = 0;        // rows of a qml_tensor_moe_decode call the workspace holds
    // --expert-host, Nemotron-H: one layer's experts (up, then down) copied to the device once for all the pieces of a pass
    void *                       pf_xstage = nullptr;
    size_t                       pf_xstage_bytes = 0;
    // recurrent layers: the projection Q | K | V in pf_c, the conv output (then the gated norm's), the L2-normed Q | K,
    // the output gate, alpha | beta then the gates; the delta net output in pf_o
    float *                      pf_rc = nullptr, * pf_rqk = nullptr, * pf_rz = nullptr, * pf_rab = nullptr;
    // multi-stream residual and the gated delta net's decay per key channel (Raon-1): of a step (mb) and of a pass (pf_mb)
    struct mhc_buf_t
    {
        void *  mem = nullptr;      // one allocation for the parts below
        float * x = nullptr;        // streams [rows][n][E]
        float * coef = nullptr;     // [rows][2 n + n n] of the open site
        float * a = nullptr;        // [rows][E]: the open site's branch input
        float * dec = nullptr;      // [rows][decay rank]
        float * gch = nullptr;      // [rows][Hv S]: the decay's input, then the log decay per key channel
        float * vs = nullptr;       // [rows][Hv]: write gate over erase gate
        float * ws = nullptr;       // gated kind (mhc_rank): the open site's workspace [rows][2 n E + rank + 4 ceil(n / 4)]
        float * ple = nullptr;      // per-layer embedding of kind QML_TENSOR_PLE_NGRAM: [rows][emb | key, query (n E) | value (E) | u, normed u,
                                    //   conv (n E)] (ple_parts)
    }                            mb, pf_mb;
    void *                       pf_gdn_ws = nullptr;     // qml_tensor_gdn_aligned workspace (k_pf_gdn_chunks a window)
    size_t                       pf_gdn_ws_bytes = 0;
    void *                       pf_gate = nullptr;       // f16 [T][HQ][D] attention output gate (q_gate)
    float *                      pf_sh = nullptr, * pf_shs = nullptr;   // shared expert: output [T][E], gate value [T]
    // per-layer embeddings (Gemma 4 E2B / E4B): the per-layer inputs [rows][n_layer P] and the embedding table's rows [rows][n_layer P]
    // of a step (ple_x, ple_e) or a pass (pf_ple, pf_ple_e); a step's gate rows [S][P]; constants 1 / sqrt(n_embd), 1 / sqrt(2)
    float *                      ple_x = nullptr, * ple_e = nullptr, * ple_g = nullptr, * ple_c = nullptr;
    float *                      pf_ple = nullptr, * pf_ple_e = nullptr;
    qml_tensor_gemm_plan_t *         pf_shg = nullptr;        // its gate as one fp32 GEMM of k_pf_route_max rows at most
    // gated hyper-connections without batch invariance: a pass's products with W_down / W_inj / W_up through this object (qml_tensor_mhc_t.dense)
    qml_tensor_dense_t *             pf_hc = nullptr;
    void *                       hc_wbf = nullptr;        // QML_TENSOR_T_Q8_0R hyper-connection weights: a pass's bf16 copy (qml_tensor_mhc_t.w_bf)
    bool                         hc_bf = false;           // a pass's streams (pf_mb.x) hold bf16 values (qml_tensor_mhc_t.x_type): with those plans;
                                                          // a step's stay fp32 (the fp32 reads of the per-layer embedding and the experts'
                                                          // sum kernel cost a step more than the halved streams save)
    // Gemma 4 dense FFN beside the experts (qml_runner_layer_t.ffn_pre_norm_2): a step's expert rows and expert sum [S][E] each,
    // its router logits [S][n_expert]; per layer the router's RMS norm weight gate_inp_s / sqrt(E) (none: NULL); a pass's expert
    // rows (first the router's rows) and expert sum [2][T][E]
    bool                         g4m = false;
    float *                      g4_x = nullptr, * g4_y = nullptr, * g4_lg = nullptr;
    std::vector<float *>         g4_rs;
    std::vector<float *>         ergo_w;
    // qml_serve --gpus (layer split): the next call's hidden rows from the GPU before (qml_runner_hand_in: rows, their device,
    // the event they are ready at), and this runner's event after its layers when it is not the last (qml_runner_hand_out)
    const float *                in_h = nullptr;
    int32_t                      in_h_dev = -1;
    struct stage_queue_t *       sq = nullptr;             // qml_runner_step_stages: the steps queued over the GPUs (GPU 0's runner)
    // a prefill pass's (pf_out_ev; Mistral 5: its rows change places with pf_s2 after each pass, so the next one can run while the
    // GPU after it still reads them), and the event after the pass's input copy (pf_in_ev: the host buffer free again)
    cudaEvent_t                  pf_out_ev[2] = {}, pf_in_ev = nullptr;
    float *                      pf_s2 = nullptr;
    uint32_t                     pf_out_at = 0;
    cudaEvent_t                  in_ev = nullptr, out_ev = nullptr;                     // Amazon Ergo: per layer [4][E] (qml_runner_open's fold)
    float *                      mb_x2 = nullptr;         // decode: the streams' second buffer [S][n][E] (the FFN site's route with mix_coef writes the mixed streams there; mb.x and it change places)
    std::vector<void *>          lg_bf;                   // decode: each expert layer's router as bf16 [n_expert][n_embd] (is_plan_lg), or NULL
    std::vector<void *>          hc_di;                   // compute capability 10.x: the gated sites' W_down and W_inj copied as one matrix
                                                          // (the sites' down / inj point into it; the sm100 kind's site read)
    float *                      pf_g4 = nullptr;
    // prefill passes: the layer inputs of these layers copied out (qml_runner_set_taps): rows [T][n][n_embd], part k the input
    // of tap_layers[k]
    std::vector<uint32_t>        tap_layers;
    float *                      tap_out = nullptr;
    std::vector<qml_tensor_e8fp4_step_t> e8_wait;                // SubFP4 products of the step not launched yet (e8_flush)
    void *                       e8_work = nullptr;              // their work memory for several input rows (qml_tensor_e8fp4_step_t.work)
    uint32_t                     e8_work_rs = 0;
    uint32_t                     tap_rows = 0;
};

//------------------------------------------------------------
//Func : xfetch_one
//expert k of the ones a fetch reads (xstage_t.todo): its gate, up and down rows from the model file into its stage slot
//  in: f; k
// out: none
//------------------------------------------------------------
static void xfetch_one(const qml_runner::xfetch_t & f, uint32_t k)
{
    const uint64_t e = f.held->todo[k].first;
    uint8_t * o = f.stage + f.held->todo[k].second * f.held->slot_bytes;
    if (f.g)
        memcpy(o, f.gate + e * f.gate_nb2, f.g);
    memcpy(o + f.o_up, f.up + e * f.up_nb2, f.u);
    memcpy(o + f.o_down, f.down + e * f.down_nb2, f.dn);
}

//------------------------------------------------------------
//Type : qml_runner::xpool_t — host threads that copy one fetch's entries with the calling thread: a fetch hands out its
//       entries one at a time (next), each thread copies the ones it takes; the caller waits until all are done
//------------------------------------------------------------
struct qml_runner::xpool_t
{
    std::vector<std::thread>       th;
    std::mutex                     mu;
    std::condition_variable        cv, cv_done;
    const qml_runner::xfetch_t *   job = nullptr;
    uint32_t                       n = 0, busy = 0;
    uint64_t                       gen = 0;
    std::atomic<uint32_t>          next{ 0 };
    bool                           stop = false;
    // reading ahead: a thread that brings the next layer's experts into the page cache while no fetch reads the disk
    struct range_t { const uint8_t * a; uint64_t b; };
    std::thread                    ra;
    std::mutex                     ra_mu;
    std::condition_variable        ra_cv;
    std::vector<range_t>           ra_list;                 // gate, up, down of an expert after the other
    size_t                         ra_at = 0;
    bool                           ra_hold = false, ra_stop = false;   // a fetch reads the disk; the thread ends

    //Func : ahead — the kernel asked to read [a, a + b) ahead (its pages)
    static void ahead(const uint8_t * a, uint64_t b)
    {
        if (!a || !b)
            return;
        const uintptr_t pg = QML_CAST(uintptr_t, sysconf(_SC_PAGESIZE)), a0 = QML_PTR_CAST(uintptr_t, a) & ~(pg - 1);
        madvise(QML_PTR_CAST(void *, a0), QML_PTR_CAST(uintptr_t, a) + b - a0, MADV_WILLNEED);
    }

    //Func : ra_loop — the reading thread: an expert at a time (a fetch that comes waits for one at most), its pages touched so
    //       that the next one is asked for when this one is read
    void ra_loop()
    {
        std::unique_lock<std::mutex> g(ra_mu);
        for (;;)
        {
            ra_cv.wait(g, [&] { return ra_stop || (!ra_hold && ra_at + 3 <= ra_list.size()); });
            if (ra_stop)
                return;
            const range_t x[3] = { ra_list[ra_at], ra_list[ra_at + 1], ra_list[ra_at + 2] };
            ra_at += 3;
            g.unlock();
            for (const range_t & y : x)
                ahead(y.a, y.b);
            for (const range_t & y : x)
                for (uint64_t o = 0; y.a && o < y.b; o += 4096)
                    (void)*QML_CAST(const volatile uint8_t *, y.a + o);
            g.lock();
        }
    }

    //Func : ra_pause — on: a fetch reads the disk, the reading thread waits; off: it goes on
    void ra_pause(bool on)
    {
        {
            std::lock_guard<std::mutex> g(ra_mu);
            ra_hold = on;
        }
        if (!on)
            ra_cv.notify_all();
    }

    //Func : ra_set — the ranges to read ahead from now on (the ones left of the former list dropped)
    void ra_set(std::vector<range_t> & l)
    {
        {
            std::lock_guard<std::mutex> g(ra_mu);
            ra_list.swap(l), ra_at = 0;
        }
        ra_cv.notify_all();
    }

    //Func : work — the entries left of the current fetch
    void work()
    {
        for (uint32_t k; (k = next.fetch_add(1)) < n;)
            xfetch_one(*job, k);
    }

    //Func : loop — a thread: waits for a fetch, takes entries, says when done
    void loop()
    {
        uint64_t seen = 0;
        for (;;)
        {
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [&] { return stop || gen != seen; });
                if (stop)
                    return;
                seen = gen, busy++;
            }
            work();
            std::lock_guard<std::mutex> g(mu);
            if (!--busy)
                cv_done.notify_all();
        }
    }

    //Func : run — one fetch of n entries with the threads and the caller
    void run(const qml_runner::xfetch_t & f, uint32_t cnt)
    {
        {
            std::lock_guard<std::mutex> g(mu);
            job = &f, n = cnt, next.store(0), gen++;
        }
        cv.notify_all();
        work();
        std::unique_lock<std::mutex> g(mu);
        cv_done.wait(g, [&] { return busy == 0 && next.load() >= n; });
    }
};

//------------------------------------------------------------
//Func : xpool_open / xpool_close
//  in: n — threads (0: none); p — the pool
// out: the pool (NULL: none); none
//------------------------------------------------------------
static qml_runner::xpool_t * xpool_open(uint32_t n)
{
    if (!n)
        return nullptr;
    qml_runner::xpool_t * p = new qml_runner::xpool_t;
    for (uint32_t i = 0; i < n; i++)
        p->th.emplace_back([p] { p->loop(); });
    p->ra = std::thread([p] { p->ra_loop(); });
    return p;
}
static void xpool_close(qml_runner::xpool_t * p)
{
    if (!p)
        return;
    {
        std::lock_guard<std::mutex> g(p->mu);
        p->stop = true;
    }
    p->cv.notify_all();
    {
        std::lock_guard<std::mutex> g(p->ra_mu);
        p->ra_stop = true;
    }
    p->ra_cv.notify_all();
    p->ra.join();
    for (std::thread & t : p->th)
        t.join();
    delete p;
}

namespace
{
//------------------------------------------------------------
//Func : is_cc8
//  in: none (the current device)
// out: true on compute capability 8.x: with batch_invariant 0 the weight-matmul objects there take each call's own
//      algorithm (qml_tensor_dense_by_rows; RTX 4090, us, fixed / by rows: attention output 2560 x 4096 at 32 rows 59.4 /
//      39.9, QKV 6144 x 2560 63.5 / 53.2, prefill 800 rows ffn 9728 x 2560 342.0 / 279.6, 2560 x 9728 324.6 / 295.8).
//      H100 / H200 keep the fixed plans (no gain there). Also: the int8 tensor rate
//      there is four times the bf16 one with fp32 sums, so a layer the grouped int8 matmuls take keeps them at every pass
//      length (pf_dmoe_block_rows)
//------------------------------------------------------------
bool is_cc8()
{
    static const bool on = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major == 8;
    }();
    return on;
}

//------------------------------------------------------------
//Func : is_cc9
//  in: none (the current device)
// out: true on compute capability 9.x (H100 / H200): with batch_invariant 0 a decode step's dense FFN (gate, up, down) runs
//      on the step's plan there as on 10.x (is_plan_down, is_plan_ffn; H200 Qwen3-8B BF16 tok/s at 8 / 32 / 64 concurrent
//      1,277 / 3,249 / 3,693 -> 1,289 / 3,431 / 5,511)
//------------------------------------------------------------
bool is_cc9()
{
    static const bool on = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major == 9;
    }();
    return on;
}

//------------------------------------------------------------
//Func : is_cc10
//  in: none (the current device)
// out: true on compute capability 10.x (B200): with batch_invariant 0 a decode step's dense FFN (gate, up, down) runs on the
//      step's plan there (is_plan_down, is_plan_ffn)
//------------------------------------------------------------
bool is_cc10()
{
    static const bool on = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major == 10;
    }();
    return on;
}

//------------------------------------------------------------
//Func : has
//  in: w
// out: true when the model has the weight
//------------------------------------------------------------
bool has(const qml_runner_w_t & w)
{
    return w.data != nullptr;
}

//------------------------------------------------------------
//Func : mv_ok
//  in: w; K — values per row the decode path reads
// out: true when qml_tensor_matvec reads the weight's type with rows of K values
//------------------------------------------------------------
bool mv_ok(const qml_runner_w_t & w, uint32_t K)
{
    uint32_t bytes = 0, values = 0;
    return has(w) && w.ne0 == K && (qml_tensor_dequant_block(w.type, &bytes, &values) || qml_tensor_decode_block(w.type, &bytes, &values)) && K % 32 == 0 && K % values == 0;
}

//------------------------------------------------------------
//Func : gscale_of
//  in: y — layer
// out: its NVFP4 experts' global scales (qml_tensor_moe_dec_t.exp_gscale), or NULL
//------------------------------------------------------------
const float * gscale_of(const qml_runner_layer_t & y)
{
    return y.gscale_exps.data ? QML_PTR_CAST(const float *, y.gscale_exps.data) : nullptr;
}

//------------------------------------------------------------
//Func : f32_ok
//  in: w; n — values
// out: true when the weight is an fp32 vector of n values (norms, biases)
//------------------------------------------------------------
bool f32_ok(const qml_runner_w_t & w, uint32_t n)
{
    return has(w) && w.type == QML_TENSOR_T_F32 && w.ne0 == n;
}

//------------------------------------------------------------
//Func : head_mv_ok
//  in: w; K — values per row; n — rows per head; H — heads
// out: true when qml_tensor_head_mv reads the weight as [H][n][K]
//------------------------------------------------------------
bool head_mv_ok(const qml_runner_w_t & w, uint32_t K, uint32_t n, uint32_t H)
{
    return has(w) && w.ne0 == K && w.ne1 == n && w.ne2 == H && K % 32 == 0 && K <= 512 &&
           (w.type == QML_TENSOR_T_F32 || w.type == QML_TENSOR_T_F16 || w.type == QML_TENSOR_T_BF16 || w.type == QML_TENSOR_T_Q8_0);
}

//------------------------------------------------------------
//Type : ldims_t — one attention layer's shape
//------------------------------------------------------------
struct ldims_t
{
    uint32_t D, HKV, n_rot;      // head width, KV heads, rotated dims
    uint32_t HQD, KVD, QD, C;    // query width, K (= V) width, Q part (with the output gate), Q | K | V row of c (no V part
                                 //   without a V projection)
};

//------------------------------------------------------------
//Func : dims_of
//  in: m; y — an attention layer
// out: its shape (Gemma 4: the layer kind's own; otherwise the model's)
//------------------------------------------------------------
ldims_t dims_of(const qml_runner_model_t & m, const qml_runner_layer_t & y)
{
    ldims_t r;
    if (m.mla_lat)
    {
        // latent attention: qh and the attention input rows HQ x (latent | rope part); c holds Q | latent | rope part | Q's
        // low-rank rows, later each head's V (wv_b's output)
        r.D = m.D, r.HKV = m.HKV, r.n_rot = m.n_rot, r.HQD = m.HQ * r.D, r.KVD = r.D, r.QD = m.HQ * (m.mla_nope + m.n_rot);
        r.C = std::max(r.QD + r.D + (has(y.wq_a) ? y.wq_a.ne1 : 0u), m.HQ * m.mla_dv);
        r.C = (r.C + 3) / 4 * 4;
        return r;
    }
    r.D = y.D ? y.D : m.D, r.HKV = y.HKV ? y.HKV : m.HKV, r.n_rot = y.n_rot ? y.n_rot : m.n_rot;
    r.HQD = m.HQ * r.D, r.KVD = r.HKV * r.D, r.QD = (m.q_gate ? 2 : 1) * r.HQD;
    r.C = r.QD + (!has(y.wk) ? 0 : has(y.wv) ? 2 : 1) * r.KVD;   // shared KV layer (no wk): Q only
    return r;
}

//------------------------------------------------------------
//Func : dims_max
//  in: m
// out: the largest query width (HQD) and c row (C) over the attention layers, and the largest head width (D)
//------------------------------------------------------------
ldims_t dims_max(const qml_runner_model_t & m)
{
    ldims_t r{};
    for (uint32_t l = 0; l < m.n_layer; l++)
        if (!m.layers[l].rec)
        {
            const ldims_t a = dims_of(m, m.layers[l]);
            r.D = std::max(r.D, a.D), r.HQD = std::max(r.HQD, a.HQD), r.C = std::max(r.C, a.C);
        }
    return r;
}

//------------------------------------------------------------
//Func : why_set
//  in: why, len; text
// out: 0
//------------------------------------------------------------
int why_set(char * why, size_t len, const char * text)
{
    if (why && len)
        std::snprintf(why, len, "%s", text);
    return 0;
}

//------------------------------------------------------------
//Func : offsets
//byte offsets of the step table parts for S sequences
//  in: S; tok, rope, attn (out)
// out: total bytes (after the attention table: the steer rows [S], steer_sel_of; then the recurrent rows uint32 [S][2]: the
//      state row each sequence reads and the one it writes, at steer_sel_of + 4 S)
//------------------------------------------------------------
size_t offsets(uint32_t S, size_t & tok, size_t & rope, size_t & attn)
{
    tok = 0;
    rope = QML_CAST(size_t, S) * 4;
    attn = rope + QML_CAST(size_t, S) * 12;
    return attn + QML_CAST(size_t, S) * 20;
}

//------------------------------------------------------------
//Func : steer_sel_of
//  in: S; attn — offsets' attention table offset
// out: byte offset of the step table's steer rows (int32 [S]: 1 for a sequence with think_off, 0 otherwise)
//------------------------------------------------------------
size_t steer_sel_of(uint32_t S, size_t attn)
{
    return attn + QML_CAST(size_t, S) * 8;
}

//------------------------------------------------------------
//Func : rs_parts
//  in: m
// out: parts of n_slots rows each in the recurrent / n-gram state pools: 1 (no rs_half: a slot's row written in place), 2, or
//      3 with MTP layers and the step overlap (an MTP check queued ahead writes its two states where its slot does not read;
//      the exec makes the pools so); rs_rows + 1 with rows of one sequence in a step (rs_rows)
//------------------------------------------------------------
uint32_t rs_parts(const qml_runner_model_t & m)
{
    return !m.rs_half ? 1u : m.rs_rows ? m.rs_rows + 1 : m.mtp_layers && m.dec_overlap ? 3u : 2u;
}

//------------------------------------------------------------
//Func : rs_out
//  in: m; r — the part a slot's state is in (rs_half)
// out: the part a step writes the state after its row to (after the draft row in an MTP check)
//------------------------------------------------------------
uint32_t rs_out(const qml_runner_model_t & m, uint32_t r)
{
    const uint32_t P = rs_parts(m);
    if (m.rs_rows)
        return (r + 1) % P;
    return P == 3 ? (r + 2) % 3 : P == 2 ? 1u - r : r;
}

//------------------------------------------------------------
//Func : rs_mid
//  in: m; r — the part a slot's state is in (rs_half)
// out: the part an MTP check writes the state after the token row to (two parts: the one read)
//------------------------------------------------------------
uint32_t rs_mid(const qml_runner_model_t & m, uint32_t r)
{
    return rs_parts(m) == 3 && !m.rs_rows ? (r + 1) % 3 : r;
}

//------------------------------------------------------------
//Func : quantized
//  in: w
// out: true for a quantized type (int8 inputs: mixed precision), false for F32 / F16 / BF16 and for the Q8_0 rows of dense
//      matrices converted at load (QML_TENSOR_T_Q8_0R, read with fp32 rows: qml_tensor_matvec codes them itself)
//------------------------------------------------------------
bool quantized(const qml_runner_w_t & w)
{
    return w.type != QML_TENSOR_T_F32 && w.type != QML_TENSOR_T_F16 && w.type != QML_TENSOR_T_BF16 && w.type != QML_TENSOR_T_Q8_0R &&
           w.type != QML_TENSOR_T_E8FP4 && w.type != QML_TENSOR_T_NVFP4_LR;
}

//------------------------------------------------------------
//Func : float_exps
//expert layers whose weights are F16 / BF16 (no GGUF blocks for the int8 decode kernel): they run on the router and the
//weight-major expert block (qml_tensor_moe_small), which take SwiGLU without expert biases, softmax gating of either kind or
//sigmoid gating with a selection bias, an fp32 router, widths in 64-value tiles
//  in: m — model (its layer table)
// out: true when every expert layer is of that kind (false for a model without experts)
//------------------------------------------------------------
bool float_exps(const qml_runner_model_t & m)
{
    if (!m.n_expert || m.moe_act || m.top_k > 32)
        return false;
    for (uint32_t l = 0; l < m.n_layer; l++)
    {
        const qml_runner_layer_t & y = m.layers[l];
        if (!has(y.gate_exps))
            continue;
        const int t = y.gate_exps.type;
        if ((t != QML_TENSOR_T_F16 && t != QML_TENSOR_T_BF16) || !qml_tensor_moe_small_supported(t, y.up_exps.type, y.down_exps.type) ||
            has(y.gate_exps_b) || has(y.up_exps_b) || has(y.down_exps_b) || y.gate_inp.type != QML_TENSOR_T_F32 ||
            m.n_embd % 64 || y.gate_exps.ne1 % 64)
            return false;
    }
    return true;
}

//------------------------------------------------------------
//Func : mx_exps
//expert layers with MXFP8 weights (Raon-1 mini): decode steps and short prefill passes on the router and qml_tensor_moe_f16
//(SwiGLU or SiTU-GLU, no expert biases, an fp32 router), long passes on the one-call block (qml_tensor_moe_ffn)
//  in: m — model (its layer table)
// out: true when every expert layer is of that kind (false for a model without experts)
//------------------------------------------------------------
bool mx_exps(const qml_runner_model_t & m)
{
    if (!m.n_expert || (m.moe_act != 0 && m.moe_act != 3))
        return false;
    bool any = false;
    for (uint32_t l = 0; l < m.n_layer; l++)
    {
        const qml_runner_layer_t & y = m.layers[l];
        if (!has(y.gate_exps))
            continue;
        if (y.gate_exps.type != QML_TENSOR_T_MXFP8 || y.up_exps.type != QML_TENSOR_T_MXFP8 || y.down_exps.type != QML_TENSOR_T_MXFP8 ||
            has(y.gate_exps_b) || has(y.up_exps_b) || has(y.down_exps_b) || y.gate_inp.type != QML_TENSOR_T_F32 || m.n_embd % 32)
            return false;
        any = true;
    }
    return any;
}

//------------------------------------------------------------
//Func : mx_block
//the expert block of S normed rows with MXFP8 weights (mx_exps): the router into the decode buffers, then
//qml_tensor_moe_f16, h += the block
//  in: d; y — layer; x — normed rows (E apart); S — rows (at most the buffers' rows); h — residual rows (E apart)
// out: status
//------------------------------------------------------------
qml_tensor_status_t mx_block(qml_runner * d, const qml_runner_layer_t & y, const float * x, uint32_t S, float * h)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    qml_tensor_route_t ro{};
    ro.x = x, ro.x_rs = E, ro.T = S, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = m.top_k;
    ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->sm_ids, ro.weights = d->sm_w, ro.logits = d->sm_lg;
    ro.router_b = has(y.gate_inp_b) ? QML_PTR_CAST(const float *, y.gate_inp_b.data) : nullptr, ro.gating = m.gating;
    ro.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
    ro.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
    ro.n_expert_groups = m.n_expert_groups, ro.n_group_used = m.n_group_used;
    qml_tensor_moe_f16_t f{};
    f.E = E, f.F = y.gate_exps.ne1, f.top_k = m.top_k, f.S = S, f.w_type = y.gate_exps.type;
    f.gate = y.gate_exps.data, f.gate_nb1 = y.gate_exps.nb1, f.gate_nb2 = y.gate_exps.nb2;
    f.up = y.up_exps.data, f.up_nb1 = y.up_exps.nb1, f.up_nb2 = y.up_exps.nb2;
    f.down = y.down_exps.data, f.down_nb1 = y.down_exps.nb1, f.down_nb2 = y.down_exps.nb2;
    f.x = x, f.x_rs = E, f.ids = d->sm_ids, f.weights = d->sm_w, f.act = d->sm_act, f.h = h, f.h_rs = E;
    if (m.moe_act == 3)
        f.act_beta = m.act_beta, f.act_value_beta = m.act_value_beta;
    qml_tensor_status_t r = qml_tensor_route(&ro, d->st);
    return r == QML_TENSOR_OK ? qml_tensor_moe_f16(&f, d->st) : r;
}

//------------------------------------------------------------
//Func : F_max
//  in: m
// out: the widest expert width of the model's layers
//------------------------------------------------------------
uint32_t F_max(const qml_runner_model_t & m)
{
    uint32_t F = 0;
    for (uint32_t l = 0; l < m.n_layer; l++)
        F = std::max(F, has(m.layers[l].gate_exps) ? m.layers[l].gate_exps.ne1 : 0u);
    return F;
}

// F16 / BF16 experts: passes of up to this many rows on the weight-major block (each used expert's weights read once per
// 32 of its rows), longer ones on the one-call block (the used experts expanded once, GEMMs)
const uint32_t k_pf_small_rows = 256;

// BF16 experts with dec_bf16_mma: passes of up to this many rows take the short-pass block (the router as a decode step's):
// the mma.sync block up to k_pf_small_rows rows, past them the device's block where it has one (the same bits; H200
// matvec_check time_moe, Qwen3-30B-A3B's shape, ms per layer, mma block / sm90 wgmma block: 256 rows 0.344 / 0.346, 512
// 0.410 / 0.379, 1,024 0.581 / 0.441, 2,454 1.127 / 0.698, 4,096 1.696 / 0.889). The mma
// block's workspace for this many rows is made with the runner
const uint32_t k_pf_mma_rows = 4096;
// compute capability 10.x without batch invariance: the short-pass block up to this many rows, the one-call block past
// them (B200 Qwen4-35B-A3B, one prompt with one output token, ms until the reply, the short-pass block to 4,096 / 1,024 /
// 256 rows: 953 tokens 51.5 / 51.5 / 54.1, 1,889 tokens 72.8 / 68.3 / 70.0, 3,761 tokens 118.7 / 103.5 / 103.1)
const uint32_t k_pf_mma_rows_cc10 = 1024;

//------------------------------------------------------------
//Func : small_rows_of
//  in: m — model (dec_bf16_mma, batch_invariant)
// out: the most rows of a pass the short-pass expert block takes
//------------------------------------------------------------
uint32_t small_rows_of(const qml_runner_model_t & m)
{
    return m.dec_bf16_mma ? (is_cc10() && !m.batch_invariant ? k_pf_mma_rows_cc10 : k_pf_mma_rows) : k_pf_small_rows;
}

// dec_bf16_mma: the output layer of decode steps on a fixed cuBLASLt plan (H200 matvec_check time_gemm, us per call, mvb_k / plan:
// 151936 x 2048 at 1 / 8 / 32 / 64 rows 176 / 161, 185 / 161, 293 / 165, 580 / 173). The attention projections stay on mvb_k:
// on the plan they were faster from 32 rows (Q, K, V 12.8 / 8.1 us) but the step slower at 8 sequences with the row conversions
// and the residual add apart (engine 802 -> 750 tok/s)

// batch_invariant 0: decode steps of more than this many rows run a layer's BF16 Q, K, V (one weight) and attention output on
// the plan, up to it on mvb_k (H200 matvec_check time_dense_seq, us per layer at 8 / 12 / 16 / 32 / 64 rows, mvb_k / plan with
// its norm, row conversions and add: 19.4 / 27.0, 27.8 / 26.8, 28.2 / 27.0, 39.7 / 27.2, 55.6 / 26.4; Q, K and V as three
// GEMMs 37.5 at 32 rows)
constexpr uint32_t k_dec_plan_rows = 8;

//------------------------------------------------------------
//Func : dec_plan_rows
//  in: none (the current device)
// out: decode steps of more than this many rows take the plan paths: k_dec_plan_rows, on compute capability 10.x 4 (B200,
//      tok/s at 5 / 6 / 7 / 8 concurrent, more than 8 / more than 4: Llama-3.2-3B 1,690 / 1,964 / 2,138 / 2,395 and 1,848 /
//      2,242 / 2,565 / 2,900; Qwen3-30B-A3B at 6 / 8: 1,172 / 1,534 and 1,280 / 1,614; at 4 and below the matvec was faster:
//      Llama at 4 1,588 / 1,457 with every step on the plan)
//------------------------------------------------------------
uint32_t dec_plan_rows()
{
    return is_cc10() ? 4u : k_dec_plan_rows;
}

//------------------------------------------------------------
//Func : dec_plan_layer
//  in: y — layer
// out: true when the layer's Q, K, V and attention output may run on the plan (BF16 with packed rows the GEMM takes as
//      they are, no biases, no norm after the attention)
//------------------------------------------------------------
bool dec_plan_layer(const qml_runner_layer_t & y)
{
    for (const qml_runner_w_t * w : { &y.wq, &y.wk, &y.wv, &y.wo })
        if (!w->data || w->type != QML_TENSOR_T_BF16 || w->nb1 != QML_CAST(uint64_t, w->ne0) * 2 || w->ne0 % 8 || QML_PTR_CAST(uintptr_t, w->data) % 16)
            return false;
    return y.wk.ne0 == y.wq.ne0 && y.wv.ne0 == y.wq.ne0 && !y.bq.data && !y.bk.data && !y.bv.data && !y.bo.data && !y.attn_post_norm.data &&
           y.attn_norm.data;
}

//------------------------------------------------------------
//Func : fixed_dense
//  in: d — its model and device kind set
// out: true when batch_invariant 1 decode steps run their dense products on the device kind's kernel in one fixed order
//      (qml_tensor_dense_call_t.fixed_order): gated hyper-connections (Qwen4) on compute capability 10.x with dec_bf16_mma, BF16 experts
//      and hyper-connection weights; prompt passes then take the kernels of batch_invariant 0 in one form at any number of rows. A row's bits
//      are the same alone and beside any others (B200 Qwen4, 32 users: TENSOR-CORE-PLAN 6.225)
//------------------------------------------------------------
bool fixed_dense(const qml_runner * d)
{
    const qml_runner_model_t & m = d->m;
    for (uint32_t l = 0; l < m.n_layer; l++)
    {
        const qml_runner_layer_t & y = m.layers[l];
        for (const qml_runner_w_t * w : { &y.gate_exps, &y.up_exps, &y.down_exps, &y.mhc_attn.down, &y.mhc_ffn.down })
            if (w->data && w->type != QML_TENSOR_T_BF16)
                return false;
        // the prompt passes' expert flow (moe_run_long): experts in GPU memory, SwiGLU, its hidden sizes and widths
        if (has(y.gate_inp) && (!has(y.gate_exps) || has(y.gate_exps_b) || m.n_embd % 256 || y.gate_exps.ne1 % 128))
            return false;
    }
    if (m.expert_file || m.moe_act)
        return false;
    return is_cc10() && m.batch_invariant && m.dec_bf16_mma && m.mhc_n && m.mhc_rank && d->dev && d->dev->dense_supported && d->dev->dense &&
           d->dev->dense_set_supported && d->dev->dense_set;
}

//------------------------------------------------------------
//Func : run_dense
//a decode step's dense call on the step's plan, or on the device kind's dense kernel where it takes the call (batch_invariant
//0: sums in the kind's order; H200 Qwen4 at 32 rows, us alone, kind / plan: 8192 x 2048 10.4 / 15.6, 2048 x 4096 7.7 / 10.0)
//  in: d; c
// out: status
//------------------------------------------------------------
qml_tensor_status_t run_dense(qml_runner * d, const qml_tensor_dense_call_t & c)
{
    if ((!d->m.batch_invariant || c.fixed_order) && d->dev && d->dev->dense_supported && d->dev->dense && d->dev->dense_supported(&c))
        return d->dev->dense(&c, d->st);
    return qml_tensor_dense_matmul(d->dec_dense2 && d->st == d->st2 ? d->dec_dense2 : d->dec_dense, &c, d->st);
}

//------------------------------------------------------------
//Func : dec_call_of
//  in: as dec_mm (d: dec_fixed)
// out: dec_mm's call
//------------------------------------------------------------
qml_tensor_dense_call_t dec_call_of(const qml_runner * d, const qml_runner_w_t & w, const void * x, uint32_t x_rs, uint32_t S, float * out, uint32_t out_rs, int in_type,
                                    uint32_t op)
{
    qml_tensor_dense_call_t c{};
    c.w_type = w.type, c.w = w.data, c.w_nb1 = w.nb1, c.n = w.ne1, c.k = w.ne0, c.in = x, c.n_tokens = S;
    c.in_nb1 = QML_CAST(size_t, x_rs) * (in_type == QML_TENSOR_T_F32 ? 4 : 2);
    c.out = out, c.out_nb1 = QML_CAST(size_t, out_rs) * 4, c.in_type = in_type, c.op = op, c.fixed_order = d->dec_fixed ? 1u : 0u;
    return c;
}

//------------------------------------------------------------
//Func : dec_mm_set
//a decode step's dense calls on the same rows (Q, K, V; gate, up) in one launch of the device kind where it takes them
//(dense_set), else one by one (dec_mm)
//  in: d; w — n weights; x, x_rs — bf16 rows; S; out, out_rs — each call's output rows; n (<= 3)
// out: status
//------------------------------------------------------------
qml_tensor_status_t dec_mm_set(qml_runner * d, const qml_runner_w_t * const * w, const void * x, uint32_t x_rs, uint32_t S, float * const * out,
                               const uint32_t * out_rs, uint32_t n)
{
    qml_tensor_dense_call_t c[3];
    for (uint32_t j = 0; j < n; j++)
        c[j] = dec_call_of(d, *w[j], x, x_rs, S, out[j], out_rs[j], QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE);
    if ((!d->m.batch_invariant || d->dec_fixed) && d->dev && d->dev->dense_set_supported && d->dev->dense_set && d->dev->dense_set_supported(c, n))
        return d->dev->dense_set(c, n, d->st);
    for (uint32_t j = 0; j < n; j++)
    {
        const qml_tensor_status_t r = run_dense(d, c[j]);
        if (r != QML_TENSOR_OK)
            return r;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : dev_dense_takes
//  in: as dec_mm
// out: true when run_dense sends dec_mm's call to the device kind's dense kernel
//------------------------------------------------------------
bool dev_dense_takes(const qml_runner * d, const qml_runner_w_t & w, const void * x, uint32_t x_rs, uint32_t S, float * out, uint32_t out_rs,
                     int in_type, uint32_t op)
{
    if ((d->m.batch_invariant && !d->dec_fixed) || !d->dev || !d->dev->dense_supported || !d->dev->dense)
        return false;
    const qml_tensor_dense_call_t c = dec_call_of(d, w, x, x_rs, S, out, out_rs, in_type, op);
    return d->dev->dense_supported(&c) != 0;
}

//------------------------------------------------------------
//Func : dev_dense_set_takes
//  in: d; w0, w1 — two BF16 weights; x, x_rs, S — the step's bf16 rows; out0, rs0, out1, rs1 — each call's output rows
// out: true when dec_mm_set sends the two storing calls to the device kind as one launch (dense_set)
//------------------------------------------------------------
bool dev_dense_set_takes(const qml_runner * d, const qml_runner_w_t & w0, const qml_runner_w_t & w1, const void * x, uint32_t x_rs, uint32_t S,
                         float * out0, uint32_t rs0, float * out1, uint32_t rs1)
{
    if ((d->m.batch_invariant && !d->dec_fixed) || !d->dev || !d->dev->dense_set_supported || !d->dev->dense_set)
        return false;
    const qml_tensor_dense_call_t c[2] = { dec_call_of(d, w0, x, x_rs, S, out0, rs0, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE),
                                           dec_call_of(d, w1, x, x_rs, S, out1, rs1, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE) };
    return d->dev->dense_set_supported(c, 2) != 0;
}

//------------------------------------------------------------
//Func : dec_mm
//a decode step's BF16 weight times the step's rows on the fixed-algorithm plan (qml_tensor_dense_matmul, plans made with the
//runner), or on the device kind's dense kernel (run_dense): out[s] = W x[s]
//  in: d; w — BF16 weight; x, x_rs — bf16 rows (normed already; the weight's ne0 values a row, packed), or fp32 rows with in_type
//      QML_TENSOR_T_F32 (rounded to bf16 by the plan's row conversion); S; out, out_rs; in_type; op — QML_TENSOR_MV_STORE, or
//      QML_TENSOR_MV_ADD: out[s] += W x[s] (the GEMM adds: B200 Qwen4, the out projections' add kernel gone, decode step mean
//      at 8 / 32 / 64 concurrent 5.40 -> 5.33, 8.14 -> 8.05, 10.47 -> 10.40 ms)
// out: status
//------------------------------------------------------------
qml_tensor_status_t dec_mm(qml_runner * d, const qml_runner_w_t & w, const void * x, uint32_t x_rs, uint32_t S, float * out, uint32_t out_rs,
                           int in_type = QML_TENSOR_T_BF16, uint32_t op = QML_TENSOR_MV_STORE)
{
    return run_dense(d, dec_call_of(d, w, x, x_rs, S, out, out_rs, in_type, op));
}

// batch_invariant 0: decode steps of more than this many rows run a recurrent layer's BF16 Q | K | V on the plan, from the
// bf16 copy of h the hyper-connection site writes (qml_tensor_mhc_t.h_bf: no conversion kernel)
constexpr uint32_t k_rec_plan_rows = 16;

//------------------------------------------------------------
//Func : rec_plan_rows
//  in: none
// out: steps of more rows than this run a gated hyper-connection model's recurrent Q | K | V and attention Q | K | V | O on the
//      plan: k_rec_plan_rows, on compute capability 10.x every step (B200 Qwen4, decode step mean at 1 / 8 / 16 concurrent,
//      from 17 rows / every step: 4.30 / 4.16 ms, 5.62 / 5.55 ms, 6.87 / 6.47 ms)
//------------------------------------------------------------
uint32_t rec_plan_rows()
{
    return is_cc10() ? 0u : k_rec_plan_rows;
}
// batch_invariant 0: decode steps of more than this many rows take their router logits from the long passes' fp32 GEMM plan
// (H200 Qwen4, per-request decode tok/s at 8 concurrent, router kernel / GEMM: 146.3 / 152.0, with MTP (16 rows) 203 / 219)
constexpr uint32_t k_lg_gemm_rows = 7;
// steps of more than this many rows of a gated hyper-connection model: the router logits as a bf16 GEMM on the step's plans, from
// the bf16 rows the FFN site writes (qml_tensor_mhc_t.h_bf) and a bf16 copy of the router (qml_runner.lg_bf), in place of the
// fp32 GEMM (B200 Qwen4, decode step mean, fp32 / bf16: 8 concurrent 5.34 / 5.40 ms, 12 5.86 / 5.92, 16 6.44 / 6.36, 24 7.24 / 7.17,
// 32 8.05 / 7.95, 64 10.35 / 10.22; site end to the logits 6.9 -> 5.1 us)
constexpr uint32_t k_lg_bf_rows = 15;

// rows of one decode step at most for a model of gated hyper-connections and recurrent layers whose step takes more than
// QML_TENSOR_MV_MAX_S rows (step_seqs_of; its matvecs in pieces of that many rows: mv)
// (B200 Qwen4, tok/s with two steps of 64 rows / one of 128: 64 users with MTP 4,885 / 6,871, 128 users without 5,635 / 8,177)
constexpr uint32_t k_rec_step_rows = 128;

//------------------------------------------------------------
//Func : mv3
//qml_tensor_matvec3 of a step of any rows: pieces of QML_TENSOR_MV_MAX_S (k_rec_step_rows), each with the bits of its own call
//  in: p, n — the products (at most 3, the same rows); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t mv3(const qml_tensor_mv_t * p, uint32_t n, cudaStream_t st)
{
    if (n > 3 || p[0].S <= QML_TENSOR_MV_MAX_S)
        return qml_tensor_matvec3(p, n, st);
    qml_tensor_status_t r = QML_TENSOR_OK;
    for (uint32_t s0 = 0; r == QML_TENSOR_OK && s0 < p[0].S; s0 += QML_TENSOR_MV_MAX_S)
    {
        qml_tensor_mv_t q[3];
        for (uint32_t j = 0; j < n; j++)
            q[j] = p[j], q[j].S = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, p[j].S - s0), q[j].x = p[j].x + s0 * p[j].x_rs, q[j].out = p[j].out + s0 * p[j].out_rs;
        r = qml_tensor_matvec3(q, n, st);
    }
    return r;
}

//------------------------------------------------------------
//Func : is_plan_rec
//  in: d; y — recurrent layer; S — rows of the step
// out: true when its Q | K | V runs on the plan (gated hyper-connections, no norm before the projection)
//------------------------------------------------------------
bool is_plan_rec(const qml_runner * d, const qml_runner_layer_t & y, uint32_t S)
{
    const uint32_t E = d->m.n_embd;
    const qml_runner_w_t & w = y.ssm_qkv;
    return w.data && w.type == QML_TENSOR_T_BF16 && w.ne0 == E && w.nb1 == QML_CAST(uint64_t, E) * 2 && E % 8 == 0 && QML_PTR_CAST(uintptr_t, w.data) % 16 == 0 &&
           (!d->m.batch_invariant || d->dec_fixed) && !is_cc8() && d->dec_dense && S > rec_plan_rows() && S <= k_rec_step_rows && !d->m.rec.decay_rank && !has(y.attn_norm) && d->m.mhc_n &&
           d->m.dec_bf16_mma;
}

// compute capability 10.x, batch_invariant 0, a gated hyper-connection model: steps of more than this many rows run the products
// of the second stream (a recurrent layer's alpha and beta, the shared expert) as GEMMs of merged weights from h's bf16 copy, in
// place of mvb_k (its few blocks hold the recurrence back: B200 Qwen4 at 128 rows, 25 us a layer; the shared expert ended 19 us
// after the experts)
constexpr uint32_t k_st2_plan_rows = 32;

// steps of more than this many rows of a layer is_plan_rec takes: the output gate's product on the plan too, on the step's
// stream before the conv. On the second stream its mvb_k overlaps the recurrence, which then takes longer (B200 Qwen4, 64 rows,
// gdn_recur_w 47 us in the step against 28 alone). Decode step mean, second stream / plan: 64 concurrent 11.29 / 11.04 ms
// (4,689 / 4,781 tok/s), 32 concurrent 8.34 / 8.43 ms
constexpr uint32_t k_rec_z_plan_rows = 32;

//------------------------------------------------------------
//Func : is_plan_z
//  in: d; y — recurrent layer is_plan_rec takes; S — rows of the step
// out: true when its output gate's product runs on the plan from the same bf16 rows
//------------------------------------------------------------
bool is_plan_z(const qml_runner * d, const qml_runner_layer_t & y, uint32_t S)
{
    const uint32_t E = d->m.n_embd;
    const qml_runner_w_t & w = y.ssm_z;
    return S > k_rec_z_plan_rows && !d->dec_fixed && w.data && w.type == QML_TENSOR_T_BF16 && w.ne0 == E && w.nb1 == QML_CAST(uint64_t, E) * 2 &&
           QML_PTR_CAST(uintptr_t, w.data) % 16 == 0;
}

//------------------------------------------------------------
//Func : is_plan_lg
//  in: d; y, l — an expert layer and its index; S — rows of the step
// out: true when the step's router logits run as a bf16 GEMM on the plan (k_lg_bf_rows; the FFN site writes h as bf16 into d->x)
//------------------------------------------------------------
bool is_plan_lg(const qml_runner * d, const qml_runner_layer_t & y, uint32_t l, uint32_t S)
{
    return (d->dec_fixed || (!d->m.batch_invariant && d->pf_route && S > k_lg_bf_rows)) && d->dec_dense && l < d->lg_bf.size() && d->lg_bf[l] && S <= k_rec_step_rows && !has(y.ffn_norm) &&
           has(y.gate_exps) && d->sm_sum && !has(y.ffn_pre_norm_2);
}

//------------------------------------------------------------
//Func : is_plan_att
//  in: d; y — attention layer
// out: true when its BF16 Q, K and V (no norm before them, no biases; gated hyper-connections) can run as one weight on the
//      plan from the site's bf16 copy of h (steps of more than rec_plan_rows() rows, batch_invariant 0)
//------------------------------------------------------------
bool is_plan_att(const qml_runner * d, const qml_runner_layer_t & y)
{
    const uint32_t E = d->m.n_embd;
    for (const qml_runner_w_t * w : { &y.wq, &y.wk, &y.wv })
        if (!w->data || w->type != QML_TENSOR_T_BF16 || w->ne0 != E || w->nb1 != QML_CAST(uint64_t, E) * 2 || QML_PTR_CAST(uintptr_t, w->data) % 16)
            return false;
    return !y.rec && (!d->m.batch_invariant || d->dec_fixed) && !is_cc8() && d->m.mhc_n && !d->m.mla_lat && !has(y.attn_norm) && !has(y.bq) && !has(y.bk) && !has(y.bv) && d->m.dec_bf16_mma &&
           E % 8 == 0;
}

//------------------------------------------------------------
//Func : lg_fixed
//router logits of a prompt pass's T rows as bf16 GEMMs of k_pf_hc_rows rows at most on the one plan of pf_hc (dec_fixed): a row's
//logits do not depend on the rows beside it (B200, 8,192 rows: 105 us on the device kind's dense kernel, which splits K for few rows)
//  in: d; w — the layer's router as bf16 (lg_bf) [n_expert][E]; x — bf16 rows [T][E]; T; out — [T][n_expert]
// out: status
//------------------------------------------------------------
const uint32_t k_pf_hc_rows = 4096;      // rows a hyper-connection GEMM takes (qml_tensor_mhc.cu k_gemm_rows)
qml_tensor_status_t lg_fixed(qml_runner * d, const void * w, const void * x, uint32_t T, float * out)
{
    const uint32_t E = d->m.n_embd, N = d->m.n_expert;
    for (uint32_t off = 0; off < T; off += k_pf_hc_rows)
    {
        qml_tensor_dense_call_t c{};
        c.w_type = QML_TENSOR_T_BF16, c.w = w, c.w_nb1 = QML_CAST(size_t, E) * 2, c.n = N, c.k = E, c.in = QML_PTR_CAST(const char *, x) + QML_CAST(size_t, off) * E * 2;
        c.in_nb1 = QML_CAST(size_t, E) * 2, c.n_tokens = std::min(k_pf_hc_rows, T - off), c.out = out + QML_CAST(size_t, off) * N, c.out_nb1 = QML_CAST(size_t, N) * 4;
        c.in_type = QML_TENSOR_T_BF16;
        const qml_tensor_status_t r = qml_tensor_dense_matmul(d->pf_hc, &c, d->st);
        if (r != QML_TENSOR_OK)
            return r;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : pf_lg_fixed
//  in: d; y, l — an expert layer and its index
// out: true when the layer's prompt passes take their router logits from lg_fixed (dec_fixed; every number of rows alike)
//------------------------------------------------------------
bool pf_lg_fixed(const qml_runner * d, const qml_runner_layer_t & y, uint32_t l)
{
    return d->dec_fixed && d->pf_xb && l < d->lg_bf.size() && d->lg_bf[l] && has(y.gate_exps) && y.gate_exps.type == QML_TENSOR_T_BF16 && !has(y.ffn_pre_norm_2);
}

//------------------------------------------------------------
//Func : small_block
//router and the expert block of T normed rows (float_exps; BF16 on qml_tensor_moe_mma or, past k_pf_small_rows rows, on the
//device's block; else the weight-major block): sum[t] = the weighted experts of row t
//  in: d; y — the layer; x, x_rs — the normed rows; T (at most max(S, small_rows_of)); sum, sum_rs — output rows; lg_gemm — the
//      router logits by a GEMM; lg_bf — with lg_gemm: the router as bf16, the rows' bf16 copy in d->x (is_plan_lg)
// out: status
//------------------------------------------------------------
qml_tensor_status_t small_block(qml_runner * d, const qml_runner_layer_t & y, const float * x, uint32_t x_rs, uint32_t T, float * sum, uint32_t sum_rs,
                                const qml_tensor_mhc_t * mix = nullptr, const float * mix_add = nullptr, cudaEvent_t mix_wait = nullptr, bool lg_gemm = false,
                                const void * lg_bf = nullptr)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, K = m.top_k;
    qml_tensor_route_t ro{};
    ro.x = x, ro.x_rs = x_rs, ro.T = T, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = K;
    ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->sm_ids, ro.weights = d->sm_w, ro.logits = d->sm_lg;
    ro.router_b = has(y.gate_inp_b) ? QML_PTR_CAST(const float *, y.gate_inp_b.data) : nullptr, ro.gating = m.gating;
    ro.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
    ro.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
    ro.n_expert_groups = m.n_expert_groups, ro.n_group_used = m.n_group_used;
    // lg_gemm (batch_invariant 0, steps of more than k_lg_gemm_rows rows): the router logits as the long passes' fp32 GEMM
    // (pf_route, an algorithm per number of rows), the router kernel's top-k after it
    if (lg_gemm && lg_bf)
    {
        // is_plan_lg: the bf16 router times the rows' bf16 copy in d->x
        qml_tensor_dense_call_t c{};
        c.w_type = QML_TENSOR_T_BF16, c.w = lg_bf, c.w_nb1 = QML_CAST(size_t, E) * 2, c.n = m.n_expert, c.k = E, c.in = d->x, c.in_nb1 = QML_CAST(size_t, E) * 2;
        c.n_tokens = T, c.out = d->sm_lg, c.out_nb1 = QML_CAST(size_t, m.n_expert) * 4, c.in_type = QML_TENSOR_T_BF16;
        c.fixed_order = d->dec_fixed ? 1u : 0u;
        const qml_tensor_status_t g = run_dense(d, c);
        if (g != QML_TENSOR_OK)
            return g;
        ro.logits_ready = 1;
    }
    else if (lg_gemm)
    {
        const qml_tensor_status_t g = qml_tensor_gemm_run(d->pf_route, x, x_rs, y.gate_inp.data, d->sm_lg, m.n_expert, T, d->st);
        if (g != QML_TENSOR_OK)
            return g;
        ro.logits_ready = 1;
    }
    qml_tensor_status_t r = qml_tensor_route(&ro, d->st);
    if (r != QML_TENSOR_OK)
        return r;
    qml_tensor_moe_ffn_t f{};
    f.gate_type = y.gate_exps.type, f.up_type = y.up_exps.type, f.down_type = y.down_exps.type;
    f.exp_gscale = gscale_of(y);
    f.gate = y.gate_exps.data, f.up = y.up_exps.data, f.down = y.down_exps.data;
    f.gate_nb1 = y.gate_exps.nb1, f.up_nb1 = y.up_exps.nb1, f.down_nb1 = y.down_exps.nb1;
    f.hidden = E, f.width = y.gate_exps.ne1, f.n_expert = m.n_expert, f.in = x, f.in_nb2 = QML_CAST(size_t, x_rs) * 4;
    f.ids = d->sm_ids, f.ids_nb1 = QML_CAST(size_t, K) * 4, f.k_used = K, f.n_tokens = T;
    f.wsum = d->sm_w, f.wsum_nb1 = 4, f.wsum_nb2 = QML_CAST(size_t, K) * 4, f.sum = sum, f.sum_nb1 = QML_CAST(size_t, sum_rs) * 4;
    if (mix)
        f.mix_x = mix->x, f.mix_n = mix->n, f.mix_coef = mix->coef, f.mix_h = mix->h, f.mix_h_rs = mix->h_rs, f.mix_a = mix->a, f.mix_add = mix_add,
        f.mix_wait = mix_wait;
    if (!mix && d->sm_mma && T > k_pf_small_rows && d->pf_moe && d->dev && d->dev->moe_ffn && d->dev->moe_supported &&
        d->dev->moe_supported(f.gate_type, f.up_type, f.down_type, E, f.width, QML_DEVICE_QUANT_BF16))
    {
        // the device's block gives the mma.sync block's bits; without space for its workspace the mma.sync block takes the rows
        r = d->dev->moe_ffn(d->pf_moe, &f, QML_DEVICE_QUANT_BF16, d->st);
        if (r != QML_TENSOR_E_SPACE)
            return r;
    }
    if (d->sm_mma)
    {
        f.products = d->dev ? d->dev->moe_products : nullptr;
        return qml_tensor_moe_mma_ffn(d->sm_mma, &f, d->st);
    }
    return mix ? QML_TENSOR_E_ARG : qml_tensor_moe_small_ffn(d->small, &f, d->st);
}

//------------------------------------------------------------
//Func : quant
//the S input rows (K values, RMS-normed with norm when given) as int8 codes in d->xq / xd / xs
//  in: d; x, x_rs; S; K; norm — weight or NULL
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t quant(qml_runner * d, const float * x, uint64_t x_rs, uint32_t S, uint32_t K, const qml_runner_w_t * norm)
{
    qml_tensor_quant_t q{};
    q.x = x, q.x_rs = x_rs, q.S = S, q.K = K, q.norm_w = norm ? QML_PTR_CAST(const float *, norm->data) : nullptr, q.norm_eps = d->m.eps;
    q.q = d->xq, q.d = d->xd, q.s = d->xs;
    return qml_tensor_quant_rows(&q, d->st);
}

//------------------------------------------------------------
//Func : mvq
//a weight times the int8 rows in d->xq (quantized types), or times the fp32 rows x with the norm fused (other types)
//  in: d; w; x, x_rs — the fp32 rows the codes came from; S; out, out_rs; op; norm — the norm the codes include; bias,
//      w2 (or NULL); out_type — out's values (qml_tensor_mv_t.out_type)
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t mvq(qml_runner * d, const qml_runner_w_t & w, const float * x, uint64_t x_rs, uint32_t S, float * out, uint64_t out_rs, uint32_t op,
                    const qml_runner_w_t * norm, const qml_runner_w_t * bias = nullptr, const qml_runner_w_t * w2 = nullptr,
                    int out_type = QML_TENSOR_T_F32);

// batch invariance off: QML_TENSOR_T_Q8_0R weights on the BF16 tensor-core path from this many input rows (Mistral 5 with
// --image-dtype q8_0, B200, a step at 1 / 4 / 8 users: matvec_q8r_k 9.85 / 17.36 / 30.4 ms, the tensor cores from 2 rows
// 9.87 / 20.31 / 26.90 ms)
// (5 .. 7 rows cost matvec_q8r_k what 8 cost it, the tensor cores less than at 8: from 5 rows; 2 x H200, a step at 5 / 6 users
// 20.9 / 22.0 -> 18.7 / 19.9 ms)
constexpr uint32_t k_q8_mma_rows = 5;

//------------------------------------------------------------
//Func : mv
//one qml_tensor_matvec into rows of out
//  in: d — executor (stream); w; x, x_rs; S; out, out_rs; op; norm — RMS norm weight of the input rows (or NULL); bias,
//      w2 (or NULL); out_type — out's values (qml_tensor_mv_t.out_type)
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t mv(qml_runner * d, const qml_runner_w_t & w, const float * x, uint64_t x_rs, uint32_t S, float * out, uint64_t out_rs, uint32_t op,
                   const qml_runner_w_t * norm, const qml_runner_w_t * bias = nullptr, const qml_runner_w_t * w2 = nullptr,
                   int out_type = QML_TENSOR_T_F32)
{
    qml_tensor_mv_t p{};
    p.w_type = w.type, p.w = w.data, p.w2 = w2 ? w2->data : nullptr, p.nb1 = w.nb1, p.n_out = w.ne1, p.K = w.ne0, p.S = S;
    p.x = x, p.x_rs = x_rs, p.bias = bias && has(*bias) ? QML_PTR_CAST(const float *, bias->data) : nullptr, p.out = out, p.out_rs = out_rs, p.op = op;
    p.norm_w = norm ? QML_PTR_CAST(const float *, norm->data) : nullptr, p.norm_eps = d->m.eps;
    p.mma_min_s = d->m.dec_bf16_mma && w.type == QML_TENSOR_T_BF16 ? 1 : 0;   // every row count: batch invariant
    if (w.type == QML_TENSOR_T_Q8_0R && !d->m.batch_invariant)
        p.mma_min_s = k_q8_mma_rows;   // batch invariance off: Q8_0R from k_q8_mma_rows rows on tensor cores (fewer: matvec_q8r_k)
    p.out_type = out_type, p.act_beta = d->m.act_beta, p.act_value_beta = d->m.act_value_beta, p.any_order = d->m.batch_invariant ? 0u : 1u;
    if (S <= QML_TENSOR_MV_MAX_S)
        return qml_tensor_matvec(&p, d->st);
    // more rows than a matvec takes (k_rec_step_rows): pieces, each row's bits those of a call of its piece
    qml_tensor_status_t r = QML_TENSOR_OK;
    for (uint32_t s0 = 0; r == QML_TENSOR_OK && s0 < S; s0 += QML_TENSOR_MV_MAX_S)
    {
        p.S = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, S - s0), p.x = x + s0 * x_rs;
        p.out = QML_PTR_CAST(float *, QML_PTR_CAST(char *, out) + s0 * out_rs * (out_type == QML_TENSOR_T_BF16 ? 2 : 4));
        r = qml_tensor_matvec(&p, d->st);
    }
    return r;
}

//------------------------------------------------------------
//Func : mv_kind_takes
//  in: d; p — an int8-input matvec call
// out: true when the device kind's several-row kernel takes it (qml_device_ops_t.mvq_rows: the one-row kernel's bits) and
//      qml_tensor_matvec would give those bits too (not the int8 tensor-core path's own order)
//------------------------------------------------------------
bool mv_kind_takes(const qml_runner * d, const qml_tensor_mv_t & p)
{
    const bool own = p.mma_min_s && p.S >= p.mma_min_s && p.mma_order;
    return !own && p.xq && d->dev && d->dev->mvq_rows_supported && d->dev->mvq_rows && d->dev->mvq_rows_supported(&p);
}

qml_tensor_status_t mvq(qml_runner * d, const qml_runner_w_t & w, const float * x, uint64_t x_rs, uint32_t S, float * out, uint64_t out_rs, uint32_t op,
                    const qml_runner_w_t * norm, const qml_runner_w_t * bias, const qml_runner_w_t * w2, int out_type)
{
    if (!quantized(w))
        return mv(d, w, x, x_rs, S, out, out_rs, op, norm, bias, w2, out_type);
    qml_tensor_mv_t p{};
    p.w_type = w.type, p.w = w.data, p.w2 = w2 ? w2->data : nullptr, p.nb1 = w.nb1, p.n_out = w.ne1, p.K = w.ne0, p.S = S;
    p.bias = bias && has(*bias) ? QML_PTR_CAST(const float *, bias->data) : nullptr, p.out = out, p.out_rs = out_rs, p.op = op;
    p.xq = d->xq, p.xd = d->xd, p.xs = d->xs, p.mma_min_s = d->m.mv_mma_min_s, p.mma_order = d->m.mv_mma_order, p.out_type = out_type;
    p.act_beta = d->m.act_beta, p.act_value_beta = d->m.act_value_beta;
    return mv_kind_takes(d, p) ? d->dev->mvq_rows(&p, d->st) : qml_tensor_matvec(&p, d->st);
}

//------------------------------------------------------------
//Func : qkv_xr1
//Q, K and V of one input row (fp32 rows d->h, the attention norm fused) as mv would call them, in one qml_tensor_matvec3
//launch where it takes them (one-row kernel of F16 / BF16 weights); nothing launched otherwise
//  in: d; y — layer; E; QD, KVD, C — the rows' places in d->c; n — 2 (K = V) or 3
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (not taken, nothing launched: the caller's mv calls), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qkv_xr1(qml_runner * d, const qml_runner_layer_t & y, uint32_t E, uint32_t QD, uint32_t KVD, uint32_t C, uint32_t n)
{
    const qml_runner_w_t * ws[3] = { &y.wq, &y.wk, &y.wv }, * bs[3] = { &y.bq, &y.bk, &y.bv };
    const uint64_t at[3] = { 0, QD, QML_CAST(uint64_t, QD) + KVD };
    qml_tensor_mv_t p[3];
    for (uint32_t j = 0; j < n; j++)
    {
        const qml_runner_w_t & w = *ws[j];
        p[j] = {};
        p[j].w_type = w.type, p[j].w = w.data, p[j].nb1 = w.nb1, p[j].n_out = w.ne1, p[j].K = w.ne0, p[j].S = 1;
        p[j].x = d->h, p[j].x_rs = E, p[j].bias = has(*bs[j]) ? QML_PTR_CAST(const float *, bs[j]->data) : nullptr, p[j].out = d->c + at[j];
        p[j].out_rs = C, p[j].op = QML_TENSOR_MV_STORE, p[j].norm_w = QML_PTR_CAST(const float *, y.attn_norm.data), p[j].norm_eps = d->m.eps;   // as mv
        p[j].mma_min_s = d->m.dec_bf16_mma && w.type == QML_TENSOR_T_BF16 ? 1 : 0;
        p[j].out_type = QML_TENSOR_T_F32, p[j].any_order = d->m.batch_invariant ? 0u : 1u;
    }
    return qml_tensor_matvec3(p, n, d->st);
}

//------------------------------------------------------------
//Func : ew_add
//h += a per value (qml_tensor_eltwise)
//  in: h (in/out), h_rs; a, a_rs; rows; N; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t ew_add(float * h, uint64_t h_rs, const float * a, uint64_t a_rs, uint32_t rows, uint32_t N, cudaStream_t st)
{
    qml_tensor_eltwise_t ew{};
    ew.rows = rows, ew.N = N, ew.op = QML_TENSOR_EW_ADD, ew.f = QML_TENSOR_EW_F_NONE, ew.a = h, ew.a_rs = h_rs, ew.b = a, ew.b_rs = a_rs, ew.b_cs = 1;
    ew.out = h, ew.out_rs = h_rs;
    return qml_tensor_eltwise(&ew, st);
}

//------------------------------------------------------------
//Func : glu_op_of
//  in: m — model (ffn_act)
// out: the gated matvec op of its dense FFN and shared expert: SwiGLU, GELU (Gemma 3) or SiTU-GLU (Raon-1 mini)
//------------------------------------------------------------
uint32_t glu_op_of(const qml_runner_model_t & m)
{
    return m.ffn_act == 2 ? QML_TENSOR_MV_SITUGLU : m.ffn_act == 1 ? QML_TENSOR_MV_GEGLU : QML_TENSOR_MV_SWIGLU;
}

//------------------------------------------------------------
//Func : glu_ew_of
//the element-wise pass of a gated FFN's activation: out (the gate rows b) = f(b) * a (the up rows), GELU or SiTU-GLU
//(ffn_act 1 / 2; SwiGLU rows go through qml_tensor_swiglu_rows)
//  in: m; rows; N; up, up_rs; gate (in/out), gate_rs
// out: the call
//------------------------------------------------------------
qml_tensor_eltwise_t glu_ew_of(const qml_runner_model_t & m, uint32_t rows, uint32_t N, const float * up, uint64_t up_rs, float * gate, uint64_t gate_rs)
{
    qml_tensor_eltwise_t ew{};
    ew.rows = rows, ew.N = N, ew.op = QML_TENSOR_EW_MUL, ew.f = m.ffn_act == 2 ? QML_TENSOR_EW_F_SITU : QML_TENSOR_EW_F_GELU, ew.a = up, ew.a_rs = up_rs;
    ew.b = gate, ew.b_rs = gate_rs, ew.b_cs = 1, ew.out = gate, ew.out_rs = gate_rs, ew.act_beta = m.act_beta, ew.act_value_beta = m.act_value_beta;
    return ew;
}

//------------------------------------------------------------
//Func : steer_add
//h += layer l's steer vector times the sequence's factor on every row (Raon-1 mini reasoning-effort steering; nothing without
//one): a decode step takes each row's table row by the step table's steer rows (sel), a prefill pass adds row 0 to every row
//and row 1 to its think_off runs (pf_think_off)
//  in: d; l; h (in/out), h_rs; rows; sel — device int32 [rows] (decode), or NULL (prefill pass)
// out: status
//------------------------------------------------------------
qml_tensor_status_t steer_add(qml_runner * d, uint32_t l, float * h, uint64_t h_rs, uint32_t rows, const int32_t * sel)
{
    const float * tab = l < d->steer_rows.size() ? d->steer_rows[l] : nullptr;
    const uint32_t E = d->m.n_embd;
    if (!tab)
        return QML_TENSOR_OK;
    if (sel)
    {
        // the rows' vectors into x (scratch at this point of the step), then added
        qml_tensor_embed_t em{};
        em.table_type = QML_TENSOR_T_F32, em.table = tab, em.nb1 = QML_CAST(uint64_t, E) * 4, em.n_vocab = 2, em.E = E, em.n = rows, em.ids = sel;
        em.scale = 1.0f, em.out = d->x;
        const qml_tensor_status_t r = qml_tensor_embed_rows(&em, d->st);
        return r != QML_TENSOR_OK ? r : ew_add(h, h_rs, d->x, E, rows, E, d->st);
    }
    uint32_t at = 0;
    for (const std::pair<uint32_t, uint32_t> & run : d->pf_think_off)
    {
        qml_tensor_status_t r = QML_TENSOR_OK;
        if ((run.first > at && (r = ew_add(h + QML_CAST(size_t, at) * h_rs, h_rs, tab, 0, run.first - at, E, d->st)) != QML_TENSOR_OK) ||
            (r = ew_add(h + QML_CAST(size_t, run.first) * h_rs, h_rs, tab + E, 0, run.second, E, d->st)) != QML_TENSOR_OK)
            return r;
        at = run.first + run.second;
    }
    return at < rows ? ew_add(h + QML_CAST(size_t, at) * h_rs, h_rs, tab, 0, rows - at, E, d->st) : QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : steer_make
//the [2][E] tables of steer_add: each layer's steer vector (f32 [E] as loaded) times steer_alpha and times steer_alpha_off
//(the same fp32 products the vector would get scaled in place); none without a factor
//  in: d
// out: true when made (or none needed)
//------------------------------------------------------------
bool steer_make(qml_runner * d)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    d->steer_rows.assign(m.n_layer, nullptr);
    uint32_t n = 0;
    for (const qml_runner_layer_t & y : d->layers)
        n += has(y.steer) ? 1u : 0u;
    if (!n || !QML_FLOAT_NOT_EQ(m.steer_alpha, 0.0f))
        return true;
    std::vector<float> v(E), t(QML_CAST(size_t, n) * 2 * E);
    uint32_t k = 0;
    for (uint32_t l = 0; l < m.n_layer; l++)
    {
        if (!has(d->layers[l].steer))
            continue;
        if (cudaMemcpy(v.data(), d->layers[l].steer.data, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return cudaGetLastError(), false;
        const float off = QML_FLOAT_NOT_EQ(m.steer_alpha_off, 0.0f) ? m.steer_alpha_off : m.steer_alpha;
        for (uint32_t i = 0; i < E; i++)
            t[(2 * QML_CAST(size_t, k)) * E + i] = v[i] * m.steer_alpha, t[(2 * QML_CAST(size_t, k) + 1) * E + i] = v[i] * off;
        k++;
    }
    if (cudaMalloc(&d->steer_tab, t.size() * 4) != cudaSuccess || cudaMemcpy(d->steer_tab, t.data(), t.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return cudaGetLastError(), false;
    k = 0;
    for (uint32_t l = 0; l < m.n_layer; l++)
        if (has(d->layers[l].steer))
            d->steer_rows[l] = d->steer_tab + 2 * QML_CAST(size_t, k++) * E;
    return true;
}

//------------------------------------------------------------
//Func : sh_scale
//a shared expert's output rows times sigmoid of their gate value (model spec sigmoid_gate), in place
//  in: o — rows of N at o_rs; s — one value per row, s_rs apart; rows; N; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sh_scale(float * o, uint64_t o_rs, const float * s, uint32_t rows, uint32_t N, cudaStream_t st, uint64_t s_rs = 1)
{
    qml_tensor_eltwise_t ew{};
    ew.rows = rows, ew.N = N, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_SIGMOID, ew.a = o, ew.a_rs = o_rs, ew.b = s, ew.b_rs = s_rs, ew.b_cs = 0;
    ew.out = o, ew.out_rs = o_rs;
    return qml_tensor_eltwise(&ew, st);
}

//------------------------------------------------------------
//Func : shared_expert
//a decode step's shared expert into sh_o from h (not yet changed by the layer's experts): the FFN norm and int8 codes,
//gate and up with SwiGLU, down; with sigmoid_gate times sigmoid(x . sh_gate_inp) per row (llama.cpp qwen35moe)
//  in: d; y — the layer; S — rows; l — its index; x_bf — d->x holds h's bf16 copy
// out: QML_TENSOR_OK or the first failing kernel's status
//------------------------------------------------------------
qml_tensor_status_t shared_expert(qml_runner * d, const qml_runner_layer_t & y, uint32_t S, uint32_t l, bool x_bf)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, F = y.sh_gate.ne1;
    qml_tensor_status_t r;
    if (x_bf && (d->dec_fixed || (S > k_st2_plan_rows && d->dec_dense2)) && d->st == d->st2 && l < d->dec_sh.size() && d->dec_sh[l])
    {
        // (dec_fixed: at any number of rows, on the device kind's dense kernel in one fixed order: run_dense)
        // one GEMM for gate, up and the output's gate, the GLU as bf16 rows, the down GEMM, the output's gate (k_st2_plan_rows)
        const uint32_t W = 2 * F + 8;
        const qml_runner_w_t w{ QML_TENSOR_T_BF16, d->dec_sh[l], QML_CAST(uint64_t, E) * 2, 0, E, W, 1 };
        if ((r = dec_mm(d, w, d->x, E, S, d->sh_gu, W)) != QML_TENSOR_OK ||
            (r = qml_tensor_swiglu_rows(d->sh_gu, d->sh_gu + F, S, F, W, d->act, F, QML_TENSOR_T_BF16, d->st)) != QML_TENSOR_OK ||
            (r = dec_mm(d, y.sh_down, d->act, F, S, d->sh_o, E)) != QML_TENSOR_OK)
            return r;
        return sh_scale(d->sh_o, E, d->sh_gu + 2 * F, S, E, d->st, W);
    }
    if ((quantized(y.sh_gate) && (r = quant(d, d->h, E, S, E, &y.ffn_norm)) != QML_TENSOR_OK) ||   // codes only for quantized weights
        (r = mvq(d, y.sh_gate, d->h, E, S, d->act, F, m.ffn_act == 2 ? QML_TENSOR_MV_SITUGLU : QML_TENSOR_MV_SWIGLU, &y.ffn_norm, nullptr, &y.sh_up)) != QML_TENSOR_OK ||
        (m.shared_expert == 2 && (r = mvq(d, y.sh_gate_inp, d->h, E, S, d->sh_s, 1, QML_TENSOR_MV_STORE, &y.ffn_norm)) != QML_TENSOR_OK) ||
        (quantized(y.sh_down) && (r = quant(d, d->act, F, S, F, nullptr)) != QML_TENSOR_OK) ||
        (r = mvq(d, y.sh_down, d->act, F, S, d->sh_o, E, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
        return r;
    return m.shared_expert == 2 ? sh_scale(d->sh_o, E, d->sh_s, S, E, d->st) : QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : out_scale
//h *= the layer's output scale (Gemma 4 layer_output_scale: one value), as ggml_mul
//  in: d; y — the layer; rows
// out: status
//------------------------------------------------------------
qml_tensor_status_t out_scale(qml_runner * d, const qml_runner_layer_t & y, uint32_t rows)
{
    qml_tensor_eltwise_t ew{};
    ew.rows = rows, ew.N = d->m.n_embd, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_NONE, ew.a = d->h, ew.a_rs = d->m.n_embd;
    ew.b = y.out_scale.data, ew.b_rs = 0, ew.b_cs = 0, ew.out = d->h, ew.out_rs = d->m.n_embd;
    return qml_tensor_eltwise(&ew, d->st);
}

//------------------------------------------------------------
//Func : ple_mix
//the per-layer inputs of rows from their two parts (Gemma 4, llama.cpp project_per_layer_inputs): x = (RMS norm of each P part
//of x / sqrt(n_embd), weight ple_proj_norm, + e) / sqrt(2)
//  in: d; x (in/out) — the embedding rows through ple_model_proj [T][n_layer P]; e — the ple_tok_embd rows times sqrt(P); T
// out: status
//------------------------------------------------------------
qml_tensor_status_t ple_mix(qml_runner * d, float * x, const float * e, uint32_t T)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t P = m.n_embd_per_layer, N = m.n_layer * P;
    qml_tensor_eltwise_t ew{};
    ew.rows = T, ew.N = N, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_NONE, ew.a = x, ew.a_rs = N, ew.b = d->ple_c, ew.b_rs = 0, ew.b_cs = 0;
    ew.out = x, ew.out_rs = N;
    qml_tensor_status_t r;
    if ((r = qml_tensor_eltwise(&ew, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(x, P, T * m.n_layer, P, QML_PTR_CAST(const float *, m.ple_proj_norm.data), m.eps, x, P, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = ew_add(x, N, e, N, T, N, d->st)) != QML_TENSOR_OK)
        return r;
    ew.b = d->ple_c + 1;
    return qml_tensor_eltwise(&ew, d->st);
}

//------------------------------------------------------------
//Func : ple_add
//h += a layer's per-layer embedding part (Gemma 4): RMS norm (ple_post_norm) of ple_proj (gelu(ple_inp_gate h) times the
//layer's per-layer inputs)
//  in: d; y — the layer; l — its index; h — rows [T][n_embd] (in/out); in — the per-layer inputs [T][n_layer P]; g — [T][P] and
//      x — [T][n_embd] scratch; T; mm — matmul (w, in, K, out, out_rs)
// out: status
//------------------------------------------------------------
template <class MM>
qml_tensor_status_t ple_add(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, float * h, const float * in, float * g, float * x, uint32_t T, MM mm)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, P = m.n_embd_per_layer, N = m.n_layer * P;
    qml_tensor_eltwise_t ew{};
    ew.rows = T, ew.N = P, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_GELU, ew.a = in + QML_CAST(size_t, l) * P, ew.a_rs = N;
    ew.b = g, ew.b_rs = P, ew.b_cs = 1, ew.out = g, ew.out_rs = P;
    qml_tensor_status_t r;
    if ((r = mm(y.ple_inp_gate, h, E, g, P)) != QML_TENSOR_OK || (r = qml_tensor_eltwise(&ew, d->st)) != QML_TENSOR_OK ||
        (r = mm(y.ple_proj, g, P, x, E)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(x, E, T, E, QML_PTR_CAST(const float *, y.ple_post_norm.data), m.eps, x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    return ew_add(h, E, x, E, T, E, d->st);
}

//------------------------------------------------------------
//Func : ple_rows
//the embedding table's rows of the tokens times sqrt(P) (Gemma 4 per-layer embeddings)
//  in: d; tok — device ids; T; out — [T][n_layer P]
// out: status
//------------------------------------------------------------
qml_tensor_status_t ple_rows(qml_runner * d, const int32_t * tok, uint32_t T, float * out)
{
    const qml_runner_model_t & m = d->m;
    qml_tensor_embed_t em{};
    em.table_type = m.ple_tok_embd.type, em.table = m.ple_tok_embd.data, em.nb1 = m.ple_tok_embd.nb1, em.n_vocab = m.ple_tok_embd.ne1;
    em.E = m.n_layer * m.n_embd_per_layer, em.n = T, em.ids = tok, em.scale = sqrtf(QML_CAST(float, m.n_embd_per_layer)), em.out = out;
    return qml_tensor_embed_rows(&em, d->st);
}

//------------------------------------------------------------
//Func : mla_groups_of
//  in: m
// out: groups the latent attention runs its query heads in (the kernels take up to 32 per KV head): 1, or HQ / 32 rounded
//      up when that divides HQ (Raon-1 mini: 40 heads in 2 groups of 20); 0 when no grouping fits
//------------------------------------------------------------
uint32_t mla_groups_of(const qml_runner_model_t & m)
{
    if (!m.mla_lat || m.HQ <= 32)
        return 1;
    const uint32_t G = (m.HQ + 31) / 32;
    return m.HQ % G ? 0 : G;
}

//------------------------------------------------------------
//Func : head_mv
//one qml_tensor_head_mv: each head's own matrix of w ([H][n][K]) times that head's part of the rows
//  in: d; w; x, x_rs, x_hs; S; out, out_rs, out_hs
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t head_mv(qml_runner * d, const qml_runner_w_t & w, const float * x, uint64_t x_rs, uint64_t x_hs, uint32_t S, float * out, uint64_t out_rs,
                        uint64_t out_hs)
{
    qml_tensor_head_mv_t p{};
    p.w_type = w.type, p.w = w.data, p.nb1 = w.nb1, p.nb2 = w.nb2, p.H = w.ne2, p.n_out = w.ne1, p.K = w.ne0, p.S = S;
    p.x = x, p.x_rs = x_rs, p.x_hs = x_hs, p.out = out, p.out_rs = out_rs, p.out_hs = out_hs;
    return qml_tensor_head_mv(&p, d->st);
}

//------------------------------------------------------------
//Func : ple_width
//the n-gram embedding's width (per-layer embedding of kind QML_TENSOR_PLE_NGRAM): the tables' row values times the tables
//  in: m — the model
// out: the width, 0 for another kind
//------------------------------------------------------------
size_t ple_width(const qml_runner_model_t & m)
{
    if (m.ple_kind != QML_TENSOR_PLE_NGRAM)
        return 0;
    for (uint32_t l = 0; l < m.n_layer; l++)
        if (has(m.layers[l].ple_table))
            return QML_CAST(size_t, m.layers[l].ple_table.ne0) * (m.ple_ngram - 1) * m.ple_heads;
    return 0;
}

//------------------------------------------------------------
//Func : mhc_sizes
//the floats of each part of mhc_buf_t (x, coef, a, dec, gch, vs, ws, ple) for rows rows; 0 for a part the model does not use
//  in: m — the model; rows; sz (out) — [8]
// out: none
//------------------------------------------------------------
void mhc_sizes(const qml_runner_model_t & m, uint32_t rows, size_t sz[8])
{
    const size_t n = m.mhc_n, E = m.n_embd, HS = m.rec.decay_rank ? QML_CAST(size_t, m.rec.Hv) * m.rec.S : 0, PW = ple_width(m);
    sz[0] = rows * n * E, sz[1] = n ? rows * (2 * n + n * n) : 0, sz[2] = n ? rows * E : 0, sz[3] = QML_CAST(size_t, rows) * m.rec.decay_rank;
    sz[4] = rows * HS, sz[5] = HS ? QML_CAST(size_t, rows) * m.rec.Hv : 0;
    sz[6] = m.mhc_rank ? rows * (2 * n * E + m.mhc_rank + 4 * ((n + 3) / 4)) : 0;
    // (a GPU of a layer split without a table: the MTP layer's fp32 streams alone, mtp_fuse)
    sz[7] = PW ? rows * (PW + 5 * n * E + E) : m.ple_kind == QML_TENSOR_PLE_NGRAM && m.mtp_layers ? rows * n * E : 0;
}

//------------------------------------------------------------
//Func : alloc_mhc
//the buffers of mhc_buf_t for a pass of rows rows (freed first when held; a step's are parts of the step buffer, qml_runner_create)
//  in: m — the model; rows; b (in/out)
// out: true when allocated (or the model needs none)
//------------------------------------------------------------
bool alloc_mhc(const qml_runner_model_t & m, uint32_t rows, qml_runner::mhc_buf_t & b)
{
    cudaFree(b.mem);
    b = qml_runner::mhc_buf_t{};
    size_t sz[8];
    mhc_sizes(m, rows, sz);
    size_t total = 0;
    for (size_t v : sz)
        total += (v + 63) / 64 * 64;
    if (!total)
        return true;
    if (cudaMalloc(&b.mem, total * 4) != cudaSuccess)
        return b.mem = nullptr, false;
    float * at = QML_PTR_CAST(float *, b.mem);
    float ** part[8] = { &b.x, &b.coef, &b.a, &b.dec, &b.gch, &b.vs, &b.ws, &b.ple };
    for (int i = 0; i < 8; i++)
    {
        *part[i] = sz[i] ? at : nullptr;
        at += (sz[i] + 63) / 64 * 64;
    }
    return true;
}

//------------------------------------------------------------
//Func : x_bf
//  in: d; b — a step's or a pass's buffers
// out: true when b's streams hold bf16 values (hc_bf: the pass's)
//------------------------------------------------------------
bool x_bf(const qml_runner * d, const qml_runner::mhc_buf_t & b)
{
    return d->hc_bf && &b == &d->pf_mb;
}

//------------------------------------------------------------
//Func : mhc_of
//the qml_tensor_mhc call of a site over T rows
//  in: d; t — the site's weights (NULL: no selector, the mean of the streams / a plain add); b — the buffers; h — the branch
//      rows [T][E]; T
// out: the call
//------------------------------------------------------------
template <class SITE>
qml_tensor_mhc_t mhc_of(const qml_runner * d, const SITE * t, const qml_runner::mhc_buf_t & b, float * h, uint32_t T)
{
    const qml_runner_model_t & m = d->m;
    qml_tensor_mhc_t p{};
    p.n = m.mhc_n, p.E = m.n_embd, p.rows = T, p.x = b.x, p.coef = b.coef, p.h = h, p.h_rs = m.n_embd, p.a = b.a;
    p.x_type = x_bf(d, b) ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32;
    p.post_factor = m.mhc_post_factor, p.eps = m.mhc_eps;
    if (t)
    {
        p.w_type = t->w_pre.type, p.w_pre = t->w_pre.data, p.w_post = t->w_post.data, p.w_res = t->w_res.data;
        p.b_pre = QML_PTR_CAST(const float *, t->b_pre.data), p.b_post = QML_PTR_CAST(const float *, t->b_post.data);
        p.b_res = QML_PTR_CAST(const float *, t->b_res.data), p.s_pre = QML_PTR_CAST(const float *, t->s_pre.data);
        p.s_post = QML_PTR_CAST(const float *, t->s_post.data), p.s_res = QML_PTR_CAST(const float *, t->s_res.data);
        p.mix = QML_PTR_CAST(const float *, t->mix.data);
        if (m.mhc_rank)
        {
            // gated kind: the site's norm, low-rank gates and inject weights
            p.kind = QML_TENSOR_MHC_GATED, p.rank = m.mhc_rank, p.norm_w = QML_PTR_CAST(const float *, t->norm.data);
            p.w_down = t->down.data, p.w_up = t->up.data, p.w_inj = t->inj.data, p.ws = b.ws, p.w_pre = nullptr;
            p.dense = d->pf_hc, p.w_type = t->down.type, p.w_bf = d->hc_wbf;
            p.dot_warps = d->dev ? d->dev->mhc_dot_warps : 0;
            p.fixed_order = d->dec_fixed && &b == &d->pf_mb ? 1u : 0u;   // a prompt pass with batch_invariant 1
        }
    }
    return p;
}

qml_tensor_status_t pf_route(qml_runner * d, const qml_tensor_mhc_t * p);

//------------------------------------------------------------
//Func : mhc_final
//the gated kind's final read of the streams into h (the model's mhc_out; no inject, no write-back)
//  in: d; b; h — [T][E] (out); T
// out: status
//------------------------------------------------------------
qml_tensor_status_t mhc_final(qml_runner * d, const qml_runner::mhc_buf_t & b, float * h, uint32_t T, const qml_runner_w_t & norm,
                              const qml_runner_w_t & down, const qml_runner_w_t & up)
{
    const qml_runner_model_t & m = d->m;
    qml_tensor_mhc_t p = mhc_of<decltype(qml_runner_layer_t::mhc_attn)>(d, nullptr, b, h, T);
    p.kind = QML_TENSOR_MHC_GATED, p.rank = m.mhc_rank, p.norm_w = QML_PTR_CAST(const float *, norm.data);
    p.w_down = down.data, p.w_up = up.data, p.w_inj = nullptr, p.ws = b.ws;
    p.dense = d->pf_hc, p.w_type = down.type, p.w_bf = d->hc_wbf;
    p.fixed_order = d->dec_fixed && &b == &d->pf_mb ? 1u : 0u;       // (as mhc_of)
    return p.fixed_order ? pf_route(d, &p) : qml_tensor_mhc_route(&p, d->st);
}

//------------------------------------------------------------
//Func : x_f32
//the streams of T rows as fp32 rows (bf16 streams, hc_bf): out = 0 + streams
//  in: d; b — the buffers; T; out — [T][n E] (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t x_f32(qml_runner * d, const qml_runner::mhc_buf_t & b, uint32_t T, float * out)
{
    const uint32_t nE = d->m.mhc_n * d->m.n_embd;
    if (cudaMemsetAsync(out, 0, QML_CAST(size_t, T) * nE * 4, d->st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_eltwise_t ew{};
    ew.rows = T, ew.N = nE, ew.op = QML_TENSOR_EW_ADD, ew.f = QML_TENSOR_EW_F_NONE, ew.a = out, ew.a_rs = nE, ew.b = b.x, ew.b_rs = nE, ew.b_cs = 1;
    ew.b_type = QML_TENSOR_T_BF16, ew.out = out, ew.out_rs = nE;
    return qml_tensor_eltwise(&ew, d->st);
}

//------------------------------------------------------------
//Func : mtp_fuse
//the MTP layer's input streams in b.x from the stack's last streams (b.x) and the tokens just chosen: streams_i =
//fc_hidden(norm_hidden(streams))_i + fc_embd(norm_embd(embedding)) (vLLM qwen4_exp mtp.py, residual_linear_shared)
//  in: d; b — the buffers (b.x in / out, b.ws scratch); ids — device [T] token ids; e, e2 — scratch [T][E]; T
// out: status
//------------------------------------------------------------
qml_tensor_status_t mtp_fuse(qml_runner * d, const qml_runner::mhc_buf_t & b, const int32_t * ids, float * e, float * e2, uint32_t T)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, n = m.mhc_n, nE = n * E;
    const bool bf = x_bf(d, b);
    qml_tensor_embed_t em{};
    em.table_type = m.tok_embd.type, em.table = m.tok_embd.data, em.nb1 = m.tok_embd.nb1, em.n_vocab = m.tok_embd.ne1, em.E = E, em.n = T, em.ids = ids;
    em.scale = m.embd_scale > 0.0f ? m.embd_scale : 1.0f, em.out = e;
    qml_tensor_status_t r;
    if ((r = qml_tensor_embed_rows(&em, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(e, E, T, E, QML_PTR_CAST(const float *, m.mtp.norm_embd.data), m.eps, e, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (bf && (r = x_f32(d, b, T, b.ple)) != QML_TENSOR_OK) ||
        (r = qml_tensor_rmsnorm(bf ? b.ple : b.x, nE, T, nE, QML_PTR_CAST(const float *, m.mtp.norm_hidden.data), m.eps, b.ws, nE, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    float * xs = bf ? b.ple : b.x;                        // bf16 streams: the new streams in fp32 first (the per-layer embedding's buffer), stored below
    for (uint32_t r0 = 0; r0 < T; r0 += QML_TENSOR_MV_MAX_S)
        if ((r = mv(d, m.mtp.fc_embd, e + QML_CAST(size_t, r0) * E, E, std::min<uint32_t>(QML_TENSOR_MV_MAX_S, T - r0), e2 + QML_CAST(size_t, r0) * E, E,
                    QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
            return r;
    // fc_hidden on every stream row ([T n][E]), then the embedding's projection added to each stream
    for (uint32_t r0 = 0; r0 < T * n; r0 += QML_TENSOR_MV_MAX_S)
        if ((r = mv(d, m.mtp.fc_hidden, b.ws + QML_CAST(size_t, r0) * E, E, std::min<uint32_t>(QML_TENSOR_MV_MAX_S, T * n - r0), xs + QML_CAST(size_t, r0) * E, E,
                    QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
            return r;
    for (uint32_t i = 0; i < n; i++)
        if ((r = ew_add(xs + QML_CAST(size_t, i) * E, nE, e2, E, T, E, d->st)) != QML_TENSOR_OK)
            return r;
    return bf ? qml_tensor_dequant_bf16(QML_TENSOR_T_F32, xs, QML_CAST(size_t, nE) * 4, T, nE, b.x, d->st) : QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mtp_fuse_plain
//the MTP layer's input rows of a model without the gated multi-stream residual (m.mtp_norm_out): h = fc_hidden(norm_hidden(
//out_norm(h))) + fc_embd(norm_embd(embedding of ids)) (vLLM qwen3_next_mtp: fc(cat(e, h)) with the stack's normed output)
//  in: d; ids — device [T]; h (in / out) — [T][E]; e, t — scratch [T][E] (fp32); T; t2 — a prefill pass's scratch [T][E]
//      (the pass's matmuls, pf_mm), or NULL: a decode step's (matvecs on the step's int8 rows)
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_mm(qml_runner * d, const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t k, uint32_t T, float * out, uint32_t out_ld,
                      bool coded, int in_type, int out_type = QML_TENSOR_T_F32);
qml_tensor_status_t mtp_fuse_plain(qml_runner * d, const int32_t * ids, float * h, float * e, float * t, uint32_t T, float * t2 = nullptr)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    qml_tensor_embed_t em{};
    em.table_type = m.tok_embd.type, em.table = m.tok_embd.data, em.nb1 = m.tok_embd.nb1, em.n_vocab = m.tok_embd.ne1, em.E = E, em.n = T, em.ids = ids;
    em.scale = m.embd_scale > 0.0f ? m.embd_scale : 1.0f, em.out = e;
    qml_tensor_status_t r;
    if ((r = qml_tensor_embed_rows(&em, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(e, E, T, E, QML_PTR_CAST(const float *, m.mtp.norm_embd.data), m.eps, e, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(h, E, T, E, QML_PTR_CAST(const float *, m.out_norm.data), m.eps, t, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(t, E, T, E, QML_PTR_CAST(const float *, m.mtp.norm_hidden.data), m.eps, t, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    if (t2)
        return (r = pf_mm(d, m.mtp.fc_hidden, t, E, E, T, h, E, false, QML_TENSOR_T_F32)) != QML_TENSOR_OK ||
                       (r = pf_mm(d, m.mtp.fc_embd, e, E, E, T, t2, E, false, QML_TENSOR_T_F32)) != QML_TENSOR_OK
                   ? r
                   : ew_add(h, E, t2, E, T, E, d->st);
    for (uint32_t r0 = 0; r0 < T; r0 += QML_TENSOR_MV_MAX_S)
    {
        const uint32_t n = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, T - r0);
        const size_t o = QML_CAST(size_t, r0) * E;
        if ((quantized(m.mtp.fc_hidden) && (r = quant(d, t + o, E, n, E, nullptr)) != QML_TENSOR_OK) ||
            (r = mvq(d, m.mtp.fc_hidden, t + o, E, n, h + o, E, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK ||
            (quantized(m.mtp.fc_embd) && (r = quant(d, e + o, E, n, E, nullptr)) != QML_TENSOR_OK) ||
            (r = mvq(d, m.mtp.fc_embd, e + o, E, n, h + o, E, QML_TENSOR_MV_ADD, nullptr)) != QML_TENSOR_OK)
            return r;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : add_norm
//h += add (when given), then out = rmsnorm(h) x w; without w (a layer without its input norm: gated multi-stream residual) out
//= h in out's type
//  in: d; h, add (or NULL) — [T][E]; T; w; out; out_type — QML_TENSOR_T_F32 or QML_TENSOR_T_BF16
// out: status
//------------------------------------------------------------
qml_tensor_status_t add_norm(qml_runner * d, float * h, const float * add, uint32_t T, const qml_runner_w_t & w, void * out, int out_type)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    if (has(w))
        return qml_tensor_add_rmsnorm(h, E, add, E, T, E, QML_PTR_CAST(const float *, w.data), m.eps, out, E, out_type, d->st);
    qml_tensor_status_t r = add ? ew_add(h, E, add, E, T, E, d->st) : QML_TENSOR_OK;
    if (r != QML_TENSOR_OK)
        return r;
    if (out_type == QML_TENSOR_T_BF16)
        return qml_tensor_dequant_bf16(QML_TENSOR_T_F32, h, QML_CAST(size_t, E) * 4, T, E, out, d->st);
    return cudaMemcpyAsync(out, h, QML_CAST(size_t, T) * E * 4, cudaMemcpyDeviceToDevice, d->st) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : ple_ngram
//a per-layer embedding of kind QML_TENSOR_PLE_NGRAM added to every stream before the layer's attention site: the hashed tables' rows
//(with each slot's id history), key / value projections, the key and the streams normed per stream, the gate per stream, u
//normed per stream through the dilated conv (each slot's conv history) and SiLU; streams += u + conv
//  in: d; y — the layer; b — the buffers (streams b.x); tok — the rows' token ids (device); seqs, n_seqs — the sequences;
//      slot_dev, slot_ds — the device slot table of a captured step (or NULL); T — rows; mm — a BF16 weight times fp32 rows
//      (w, x, K, out, out_rs)
// out: status
//------------------------------------------------------------
constexpr uint64_t k_ple_cache_bytes = 1ull << 30;   // --expert-host hybrid: the n-gram row cache (qml_exec's budget counts it)

//------------------------------------------------------------
//Func : ple_file_open
//the file behind a mapped table (ple_table_host 2): its path and the table's offset in it from /proc/self/maps, opened read
//only (the descriptor names the row cache of qml_tensor_ple_host_t.fd)
//  in: table — the table's address in the mapping; out_off (out) — its byte offset in the file
// out: the descriptor, or -1
//------------------------------------------------------------
int ple_file_open(const void * table, uint64_t * out_off)
{
    const uintptr_t a = QML_PTR_CAST(uintptr_t, table);
    FILE * fp = fopen("/proc/self/maps", "r");
    if (!fp)
        return -1;
    char line[4096];
    int fd = -1;
    while (fd < 0 && fgets(line, sizeof line, fp))
    {
        unsigned long long lo = 0, hi = 0, foff = 0;
        char path[3072] = {};
        if (sscanf(line, "%llx-%llx %*s %llx %*s %*s %3071[^\n]", &lo, &hi, &foff, path) != 4 || a < lo || a >= hi || path[0] != '/')
            continue;
        *out_off = QML_CAST(uint64_t, foff) + (a - lo);
        fd = open(path, O_RDONLY);
    }
    fclose(fp);
    return fd;
}

//------------------------------------------------------------
//Func : ple_host_alloc
//pinned mapped buffers of a host gathering for rows rows (any old ones freed)
//  in: h (in/out); rows; nb1 — bytes a table row
// out: true when made
//------------------------------------------------------------
bool ple_host_alloc(qml_tensor_ple_host_t & h, uint64_t rows, uint64_t nb1)
{
    cudaFreeHost(h.ids);
    cudaFreeHost(h.rows);
    h.ids = h.ids_dev = nullptr, h.rows = h.rows_dev = nullptr, h.max_rows = 0;
    void * a = nullptr, * b = nullptr, * ad = nullptr, * bd = nullptr;
    if (cudaHostAlloc(&a, (rows + 1) * 8, cudaHostAllocMapped) != cudaSuccess || cudaHostAlloc(&b, rows * nb1, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&ad, a, 0) != cudaSuccess || cudaHostGetDevicePointer(&bd, b, 0) != cudaSuccess)
    {
        cudaGetLastError();
        cudaFreeHost(a);
        cudaFreeHost(b);
        return false;
    }
    h.ids = QML_PTR_CAST(int64_t *, a), h.ids_dev = QML_PTR_CAST(int64_t *, ad), h.rows = QML_PTR_CAST(uint8_t *, b), h.rows_dev = QML_PTR_CAST(uint8_t *, bd);
    h.table_nb1 = nb1, h.max_rows = rows;
    return true;
}

template <class MM>
qml_tensor_status_t ple_ngram(qml_runner * d, const qml_runner_layer_t & y, const qml_runner::mhc_buf_t & b, const int32_t * tok,
                              const qml_tensor_seq_t * seqs, uint32_t n_seqs, const uint32_t * slot_dev, uint32_t slot_ds, uint32_t T, MM mm,
                              const qml_tensor_seq_t * seqs_b = nullptr, uint32_t chain = 0)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t n = m.mhc_n, E = m.n_embd, nE = n * E, PW = QML_CAST(uint32_t, ple_width(m));
    const bool bf = x_bf(d, b);
    float * emb = b.ple, * key = emb + QML_CAST(size_t, T) * PW, * qry = key + QML_CAST(size_t, T) * nE, * val = qry + QML_CAST(size_t, T) * nE;
    float * u = val + QML_CAST(size_t, T) * E, * un = u + QML_CAST(size_t, T) * nE, * cv = un + QML_CAST(size_t, T) * nE;
    qml_tensor_ple_t p{};
    p.kind = QML_TENSOR_PLE_NGRAM, p.n_all = T, p.ngram = m.ple_ngram, p.heads = m.ple_heads, p.head_dim = QML_CAST(uint32_t, y.ple_table.ne0);
    const uint32_t st_rows = rs_parts(m) * m.n_slots;              // state rows (parts: rs_half)
    p.ids = tok, p.eos = m.ple_eos, p.hist = y.ple_hist, p.n_slots = st_rows, p.slot_dev = slot_dev, p.slot_dev_stride = slot_ds;
    p.slot_out_dev = slot_dev ? slot_dev + 1 : nullptr;
    p.mult = y.ple_mult, p.sizes = y.ple_sizes, p.offs = y.ple_offs, p.table = y.ple_table.data, p.table_type = y.ple_table.type;
    p.table_nb1 = y.ple_table.nb1, p.out = emb, p.chain = chain;
    if (y.ple_table_host)
    {
        // tables the GPU does not read: the host gathers the rows (a decode step's buffers, or the grown ones of a longer pass)
        const uint64_t rows = QML_CAST(uint64_t, T) * (m.ple_ngram - 1) * m.ple_heads;
        qml_tensor_ple_host_t * hb = rows <= d->ple_hd.max_rows ? &d->ple_hd : &d->ple_hp;
        if (rows > hb->max_rows && !ple_host_alloc(*hb, std::max<uint64_t>(rows, 2 * hb->max_rows), y.ple_table.nb1))
            return QML_TENSOR_E_SPACE;
        hb->table = QML_PTR_CAST(const uint8_t *, y.ple_table.data);
        p.host = hb, p.table = nullptr;
    }
    p.rows = T, p.n = n, p.E = E, p.key = key, p.query = qry, p.value = val, p.u = u;
    // per stream: the rows' i-th E values with the norm's i-th E weights
    auto norm = [&](const float * x, const qml_runner_w_t & w, float * out) {
        for (uint32_t i = 0; i < n; i++)
        {
            const qml_tensor_status_t q = qml_tensor_rmsnorm(x + QML_CAST(size_t, i) * E, nE, T, E, QML_PTR_CAST(const float *, w.data) + QML_CAST(size_t, i) * E,
                                                             m.eps, out + QML_CAST(size_t, i) * E, nE, QML_TENSOR_T_F32, d->st);
            if (q != QML_TENSOR_OK)
                return q;
        }
        return QML_TENSOR_OK;
    };
    qml_tensor_conv_t c{};
    c.ch = nE, c.K = QML_CAST(uint32_t, y.ple_conv.ne0), c.n_slots = st_rows, c.n_all = T, c.silu = 1, c.x = un, c.x_ts = nE;
    c.w = QML_PTR_CAST(const float *, y.ple_conv.data), c.state_in = y.ple_conv_state, c.state_out = y.ple_conv_state, c.out = cv, c.out_ts = nE;
    c.slot_dev = slot_dev, c.slot_dev_stride = slot_ds, c.dilation = m.ple_ngram, c.slot_out_dev = p.slot_out_dev, c.chain = chain;
    qml_tensor_status_t r;
    // MTP check (seqs_b: the draft rows of the same sequences after the token rows): the token rows' id history and conv
    // history into the draft rows' row read (rs_mid: two parts, the token rows' row read, in place), the draft rows' from there
    // into the row written (a dropped draft keeps the first)
    auto lookup = [&]() -> qml_tensor_status_t {
        if (!seqs_b)
            return qml_tensor_ple_lookup(&p, seqs, n_seqs, d->st);
        qml_tensor_ple_t pa = p, pb = p;
        pa.slot_out_dev = slot_dev + QML_CAST(size_t, slot_ds) * n_seqs, pb.slot_dev = pa.slot_out_dev, pb.slot_out_dev = pb.slot_dev + 1;
        const qml_tensor_status_t q = qml_tensor_ple_lookup(&pa, seqs, n_seqs, d->st);
        return q != QML_TENSOR_OK ? q : qml_tensor_ple_lookup(&pb, seqs_b, n_seqs, d->st);
    };
    // the conv of an MTP check: the token row then the draft row n_seqs rows on in one call (as the delta net's conv). Two calls
    // let the second read the history before its wait for the first (conv_step_k reads the history early, as an earlier
    // step's): replies differed run to run with PDL on, an id of another context drawn now and then (H200 Qwen4)
    auto conv = [&]() -> qml_tensor_status_t {
        if (!seqs_b)
            return qml_tensor_conv(&c, seqs, n_seqs, d->st);
        qml_tensor_conv_t ca = c;
        ca.state_mid = y.ple_conv_state, ca.tok_next = n_seqs, ca.slot_mid_dev = slot_dev + QML_CAST(size_t, slot_ds) * n_seqs;
        return qml_tensor_conv(&ca, seqs, n_seqs, d->st);
    };
    if ((r = lookup()) != QML_TENSOR_OK || (r = mm(y.ple_key, emb, PW, key, nE)) != QML_TENSOR_OK ||
        (r = mm(y.ple_value, emb, PW, val, E)) != QML_TENSOR_OK || (r = norm(key, y.ple_key_norm, key)) != QML_TENSOR_OK ||
        (bf && (r = x_f32(d, b, T, un)) != QML_TENSOR_OK) ||      // bf16 streams: read as fp32 (un is free until the conv norm)
        (r = norm(bf ? un : b.x, y.ple_query_norm, qry)) != QML_TENSOR_OK || (r = qml_tensor_ple_gate(&p, d->st)) != QML_TENSOR_OK ||
        (r = norm(u, y.ple_conv_norm, un)) != QML_TENSOR_OK || (r = conv()) != QML_TENSOR_OK)
        return r;
    if (!bf)
        return (r = ew_add(b.x, nE, u, nE, T, nE, d->st)) != QML_TENSOR_OK ? r : ew_add(b.x, nE, cv, nE, T, nE, d->st);
    // bf16 streams: cv = cv + u + streams in fp32, stored rounded
    qml_tensor_eltwise_t ew{};
    ew.rows = T, ew.N = nE, ew.op = QML_TENSOR_EW_ADD, ew.f = QML_TENSOR_EW_F_NONE, ew.a = cv, ew.a_rs = nE, ew.b = b.x, ew.b_rs = nE, ew.b_cs = 1;
    ew.b_type = QML_TENSOR_T_BF16, ew.out = cv, ew.out_rs = nE;
    if ((r = ew_add(cv, nE, u, nE, T, nE, d->st)) != QML_TENSOR_OK || (r = qml_tensor_eltwise(&ew, d->st)) != QML_TENSOR_OK)
        return r;
    return qml_tensor_dequant_bf16(QML_TENSOR_T_F32, cv, QML_CAST(size_t, nE) * 4, T, nE, b.x, d->st);
}

//------------------------------------------------------------
//Func : mhc_start
//every stream = the rows of h (the embeddings): the streams and the site input zeroed, then the plain add
//  in: d; b; h — [T][E]; T
// out: status
//------------------------------------------------------------
qml_tensor_status_t mhc_start(qml_runner * d, const qml_runner::mhc_buf_t & b, float * h, uint32_t T)
{
    const qml_runner_model_t & m = d->m;
    if (cudaMemsetAsync(b.x, 0, QML_CAST(size_t, T) * m.mhc_n * m.n_embd * 4, d->st) != cudaSuccess ||
        cudaMemsetAsync(b.a, 0, QML_CAST(size_t, T) * m.n_embd * 4, d->st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    const qml_tensor_mhc_t p = mhc_of<decltype(qml_runner_layer_t::mhc_attn)>(d, nullptr, b, h, T);
    return qml_tensor_mhc_mix(&p, d->st);
}

//------------------------------------------------------------
//Func : out_gate
//the attention output gate on T rows: o times sigmoid(g) in place (q_gate: g the f16 gate half of Q; Raon-1 latent attention:
//g the fp32 product of attn_gate)
//  in: d; o, o_rs — [T][N]; g, g_rs; g_f16 — 1: g is f16; N; T
// out: status
//------------------------------------------------------------
qml_tensor_status_t out_gate(qml_runner * d, float * o, uint64_t o_rs, const void * g, uint64_t g_rs, uint32_t g_f16, uint32_t N, uint32_t T)
{
    qml_tensor_eltwise_t ew{};
    ew.rows = T, ew.N = N, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_SIGMOID, ew.a = o, ew.a_rs = o_rs;
    ew.b = g, ew.b_rs = g_rs, ew.b_cs = 1, ew.b_type = g_f16 ? QML_TENSOR_T_F16 : QML_TENSOR_T_F32, ew.out = o, ew.out_rs = o_rs;
    return qml_tensor_eltwise(&ew, d->st);
}

//------------------------------------------------------------
//Func : mla_post_of
//the qml_tensor_mla_post call of a layer over T rows of c (Q | latent | rope part at row stride C), the absorbed Q in qa (row
//stride HQD)
//  in: d; y — the layer; T; c, C; qa, HQD; tok — the rows' slot, KV row, RoPE position; qh — the attention input
// out: the call
//------------------------------------------------------------
qml_tensor_mla_post_t mla_post_of(const qml_runner * d, const qml_runner_layer_t & y, uint32_t T, const float * c, uint32_t C, const float * qa, uint32_t HQD,
                              const int32_t * tok, void * qh)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t dk = m.mla_nope + m.n_rot;
    qml_tensor_mla_post_t a{};
    a.q = c, a.q_rs = C, a.q_hs = dk, a.q_pe = m.mla_nope, a.qa = qa, a.qa_rs = HQD, a.kv = c + QML_CAST(size_t, m.HQ) * dk, a.kv_rs = C;
    a.T = T, a.hq = m.HQ, a.lat = m.mla_lat, a.n_rot = m.n_rot, a.kv_norm = QML_PTR_CAST(const float *, y.kv_a_norm.data), a.eps = m.eps, a.neox = m.neox;
    a.theta_scale = m.theta_scale, a.freq_scale = m.freq_scale, a.freq_factors = y.rope_freqs, a.mscale = m.mscale, a.tok = tok, a.qh = qh;
    a.pool = m.pool, a.span = m.span, a.bpt = m.bpt, a.k_off = y.k_off, a.blk = m.blk, a.blk_per_slot = m.blk_per_slot;
    return a;
}

//------------------------------------------------------------
//Func : mla_dec
//a decode step's latent attention (llama.cpp deepseek2, MLA GGUF), h += its output: the attention norm and int8 codes once; Q
//(plain, or the low-rank rows, their norm and wq_b) and latent | rope part into c; each head's nope part through k_b into o;
//qml_tensor_mla_post (latent norm, RoPE, the K row to the pool, the attention input); attention with V the latent of the K row; each
//head's output through v_b into c; wo added to h
//  in: d; y — the layer; S; rope — the step's RoPE table; attn — its attention table; rows — the attention launch's rows
//      (gkey_of)
// out: QML_TENSOR_OK or the first failing kernel's status (d->rec_line set)
//------------------------------------------------------------
qml_tensor_status_t mla_dec(qml_runner * d, const qml_runner_layer_t & y, uint32_t S, const int32_t * rope, const uint32_t * attn, uint32_t rows)
{
    const qml_runner_model_t & m = d->m;
    const ldims_t ad = dims_of(m, y);
    const uint32_t E = m.n_embd, C = ad.C, lat = m.mla_lat, VD = m.HQ * m.mla_dv;
    float * q = d->c, * kv = d->c + ad.QD, * ql = kv + ad.D;
    qml_tensor_status_t r;
    if ((r = quant(d, d->h, E, S, E, &y.attn_norm)) != QML_TENSOR_OK ||
        (r = mvq(d, has(y.wq) ? y.wq : y.wq_a, d->h, E, S, has(y.wq) ? q : ql, C, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
        (r = mvq(d, y.wkv_a, d->h, E, S, kv, C, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (!has(y.wq) && ((quantized(y.wq_b) && (r = quant(d, ql, C, S, y.wq_a.ne1, &y.q_a_norm)) != QML_TENSOR_OK) ||
                       (r = mvq(d, y.wq_b, ql, C, S, q, C, QML_TENSOR_MV_STORE, &y.q_a_norm)) != QML_TENSOR_OK))
        return d->rec_line = __LINE__, r;
    const qml_tensor_mla_post_t a = mla_post_of(d, y, S, d->c, C, d->o, ad.HQD, rope, d->qh);
    if ((r = head_mv(d, y.wk_b, q, C, m.mla_nope + m.n_rot, S, d->o, ad.HQD, lat)) != QML_TENSOR_OK || (r = qml_tensor_mla_post(&a, d->st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    qml_attention_t at{};
    at.HQ = m.HQ, at.HKV = ad.HKV, at.D = ad.D, at.Dv = lat, at.n_all = S, at.n_slots = m.n_slots, at.scale = m.kq_scale, at.q = d->qh;
    at.pool = m.pool, at.pool_bytes = m.pool_bytes, at.span = m.span, at.bpt = m.bpt, at.k_off = y.k_off, at.v_off = y.k_off;
    at.out = d->o, at.out_f32 = 1, at.blk = m.blk, at.blk_per_slot = m.blk_per_slot;
    const uint32_t G = mla_groups_of(m), HG = m.HQ / G;
    for (uint32_t g = 0; G > 1 && g < G; g++)
    {
        // more heads than the kernel takes: each group's Q out of qh, its attention, its heads' v_b into their columns of c
        const size_t qb = QML_CAST(size_t, ad.D) * 2;
        qml_attention_t ag = at;
        ag.HQ = HG, ag.q = d->mla_gq, ag.out = d->mla_go;
        qml_runner_w_t vb = y.wv_b;
        vb.data = QML_PTR_CAST(const char *, y.wv_b.data) + QML_CAST(size_t, g) * HG * y.wv_b.nb2, vb.ne2 = HG;
        if (cudaMemcpy2DAsync(d->mla_gq, HG * qb, QML_PTR_CAST(const char *, d->qh) + QML_CAST(size_t, g) * HG * qb, QML_CAST(size_t, m.HQ) * qb, HG * qb, S,
                              cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
            return d->rec_line = __LINE__, QML_TENSOR_E_CUDA;
        if ((r = qml_attention_run_dev(&ag, S, attn, rows, d->attn_ws, d->attn_ws_bytes, d->st)) != QML_TENSOR_OK ||
            (r = head_mv(d, vb, d->mla_go, QML_CAST(uint64_t, HG) * lat, lat, S, d->c + QML_CAST(size_t, g) * HG * m.mla_dv, VD, m.mla_dv)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    if ((G == 1 && ((r = qml_attention_run_dev(&at, S, attn, rows, d->attn_ws, d->attn_ws_bytes, d->st)) != QML_TENSOR_OK ||
                    (r = head_mv(d, y.wv_b, d->o, QML_CAST(uint64_t, m.HQ) * lat, lat, S, d->c, VD, m.mla_dv)) != QML_TENSOR_OK)) ||
        (has(y.attn_gate) && ((quantized(y.attn_gate) && (r = quant(d, d->h, E, S, E, &y.attn_norm)) != QML_TENSOR_OK) ||   // xq holds q_a's rows
                              (r = mvq(d, y.attn_gate, d->h, E, S, d->o, VD, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                              (r = out_gate(d, d->c, VD, d->o, VD, 0, VD, S)) != QML_TENSOR_OK)) ||
        (quantized(y.wo) && (r = quant(d, d->c, VD, S, VD, nullptr)) != QML_TENSOR_OK) ||
        (r = mvq(d, y.wo, d->c, VD, S, d->h, E, QML_TENSOR_MV_ADD, nullptr)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : xlend_map
//physical memory for a pool's range [off, off + bytes) of the virtual range, mapped read / write on the device (and on the
//--expert-peer GPU, whose copies write into the pools)
//  in: x — the lending state; p — pool; off, bytes; h (out) — the handle
// out: true when mapped
//------------------------------------------------------------
bool xlend_map(qml_runner::xlend_t & x, int p, size_t off, size_t bytes, CUmemGenericAllocationHandle & h)
{
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof prop);
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED, prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE, prop.location.id = x.dev;
    if (cuMemCreate(&h, bytes, &prop, 0) != CUDA_SUCCESS)
        return h = 0, false;
    CUmemAccessDesc a[2];
    memset(a, 0, sizeof a);
    a[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE, a[0].location.id = x.dev, a[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    a[1] = a[0], a[1].location.id = x.peer;                 // --expert-peer: its copies come from the other GPU over NVLink
    if (cuMemMap(x.va[p] + off, bytes, 0, h, 0) != CUDA_SUCCESS)
    {
        cuMemRelease(h);
        return h = 0, false;
    }
    if (cuMemSetAccess(x.va[p] + off, bytes, a, x.peer >= 0 ? 2 : 1) != CUDA_SUCCESS)
    {
        cuMemUnmap(x.va[p] + off, bytes);
        cuMemRelease(h);
        return h = 0, false;
    }
    return true;
}

//------------------------------------------------------------
//Func : xlend_close
//the pools' virtual memory freed (none: nothing)
//  in: d
// out: none
//------------------------------------------------------------
void xlend_close(qml_runner * d)
{
    qml_runner::xlend_t & x = d->xc_lend;
    for (int p = 0; p < 3 && x.on; p++)
    {
        if (x.hh[p])
            cuMemUnmap(x.va[p], x.head[p]), cuMemRelease(x.hh[p]);
        if (x.ht[p])
            cuMemUnmap(x.va[p] + x.head[p], x.tail[p]), cuMemRelease(x.ht[p]);
        if (x.va[p])
            cuMemAddressFree(x.va[p], x.bytes[p]);
    }
    x = qml_runner::xlend_t{};
}

//------------------------------------------------------------
//Func : file_call_experts
//--expert-host with the experts in the model file: the most experts one call reads, each in a device cache slot of its own. A
//layer's n_expert; Mistral 5 calls its experts in pieces of as many rows as the slots serve (latent_moe_rows), k_wide_file_rows
//at least (RTX 3080 10 GB, Mistral 5 Nano: 380 slots beside the pass buffers, 512 experts a layer)
//  in: m
// out: experts
//------------------------------------------------------------
constexpr uint32_t k_wide_file_rows = 16;
uint32_t file_call_experts(const qml_runner_model_t & m)
{
    return m.wide_n ? std::min(m.n_expert, k_wide_file_rows * m.top_k) : m.n_expert;
}

//------------------------------------------------------------
//Func : xlend_open
//the cache's pools in virtual memory: per pool one range of all slots, the physical memory of the slots kept and of the last
//ones (at least lend bytes over the three pools; their first slot such that every pool's split falls on the allocation
//granularity, where such a slot exists) apart, so the last can be unmapped
//  in: d; slots; g0, u0, d0 — bytes of a slot in each pool; lend
// out: true when made (false: none, the caller allocates the pools as one)
//------------------------------------------------------------
bool xlend_open(qml_runner * d, uint32_t slots, uint64_t g0, uint64_t u0, uint64_t d0, uint64_t lend)
{
    qml_runner::xlend_t & x = d->xc_lend;
    int dev = 0;
    cudaGetDevice(&dev);
    x.dev = dev, x.peer = d->m.expert_peer && QML_CAST(int, d->m.expert_peer) - 1 != dev ? QML_CAST(int, d->m.expert_peer) - 1 : -1;
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof prop);
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED, prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE, prop.location.id = dev;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !gran)
        return false;
    const uint64_t nb[3] = { g0, u0, d0 };
    // the slot step at which every pool's split is a multiple of the granularity (a pool of no bytes, act 4's gate: none)
    uint64_t step = 1;
    for (uint64_t b : nb)
    {
        if (!b)
            continue;
        const uint64_t a = gran / std::gcd<uint64_t>(b, gran);
        step = step / std::gcd(step, a) * a;
    }
    // (a lend larger than the cache takes all of it but the first step of slots: the rest of what the borrower needs comes from
    // the memory kept free beside the cache; RTX 4070 Laptop: 1,024-row pass buffers of 3.11 GiB, a cache of 2.89 GiB)
    const uint64_t n = std::min<uint64_t>((lend + g0 + u0 + d0 - 1) / (g0 + u0 + d0), slots > step ? slots - step : 0);
    uint32_t keep = n ? QML_CAST(uint32_t, (slots - n) / step * step) : 0;
    if (!keep)
    {
        // no such split below slots (Cascade-3 Q4_0's rows: its step is above the cache's slots): each pool's kept part is rounded
        // up to the granularity instead, and the last slots are lent with a granule a pool more. A slot across the split is a lent
        // one: not used while lent, empty after
        const uint64_t want = (lend + 3 * gran + g0 + u0 + d0 - 1) / (g0 + u0 + d0);
        // a lend larger than the cache takes all but the slots one step needs (with experts in the model file: a layer's), as
        // above, when the memory kept free beside the cache holds the rest of it (RTX 4070 Laptop, Cascade-3 Q4_0: pass buffers
        // of 5.03 GiB, a cache of 4.14 GiB; without this no cache was left)
        const uint64_t least = std::max<uint64_t>(QML_CAST(uint64_t, d->max_seqs) * d->m.top_k, d->m.expert_file ? file_call_experts(d->m) + 1ull : 0ull);
        if (slots > want + least)
            keep = QML_CAST(uint32_t, slots - want);
        else if (slots > least && lend + 3 * gran <= (slots - least) * (g0 + u0 + d0) + d->m.expert_keep_bytes)
            keep = QML_CAST(uint32_t, least);
    }
    // (experts in the model file: a pass, too, needs a slot for every expert of a call)
    if (!keep || keep >= slots || (d->m.expert_file && keep <= file_call_experts(d->m)))
        return false;
    x.keep = keep, x.on = true;
    for (int p = 0; p < 3; p++)
    {
        if (!nb[p])
            continue;                                           // no rows of this kind (Amazon Ergo's gate): no range
        x.head[p] = QML_CAST(size_t, (keep * nb[p] + gran - 1) / gran * gran);
        x.tail[p] = QML_CAST(size_t, (slots * nb[p] + gran - 1) / gran * gran) - x.head[p];
        x.bytes[p] = x.head[p] + x.tail[p];
        if (cuMemAddressReserve(&x.va[p], x.bytes[p], gran, 0, 0) != CUDA_SUCCESS || !xlend_map(x, p, 0, x.head[p], x.hh[p]) ||
            !xlend_map(x, p, x.head[p], x.tail[p], x.ht[p]))
        {
            xlend_close(d);
            return false;
        }
    }
    return true;
}

//------------------------------------------------------------
//Func : graphs_drop
//every step graph destroyed (made again on the next steps)
//  in: d
// out: none
//------------------------------------------------------------
void graphs_drop(qml_runner * d)
{
    for (auto & g : d->graphs)
        cudaGraphExecDestroy(g.second.exec);
    d->graphs.clear();
}

//------------------------------------------------------------
//Func : xcache_open
//the expert cache of --expert-host (the free device memory less m.expert_keep_bytes): one set of slots for all MoE layers, as many as the bytes hold
//(a slot holds the largest layer's gate, up and down rows: mixed quantization), at least the experts of one call of every
//row; one table [layers][experts], one LRU order (a layer whose routing spreads more takes more slots; RTX 4090
//Qwen3.5-35B-A3B Q8_0, 110 slots a layer: decode 14.70 -> 12.91 ms/token, 8 users 157 -> 189 tok/s against slots of each
//layer's own). Table and slot keys -1 (no expert cached), stamps 0
//A GPU that shares its memory with the CPU (the device's host_shared: Jetson AGX Orin, Thor) gets no cache: the host arena is the
//same DRAM and the GPU reads it as fast as its own allocations (Orin 163 vs 165 GB/s), so a copy into the cache only reads
//and writes it once more (89 GB/s). The experts are read in place, as when no slot fits (Qwen4-35B-A3B UD-Q4_K_XL, Orin
//32 GB: decode 25.6 -> 33.8 tok/s, the same answers)
//  in: d; beside — device bytes left free besides (0; the pass buffers that cannot be lent)
// out: false when the device memory could not be had (none asked: true)
//------------------------------------------------------------
bool xcache_open(qml_runner * d, uint64_t beside = 0)
{
    const qml_runner_model_t & m = d->m;
    if (!m.expert_keep_bytes || !m.n_expert)
        return true;
    if (d->dev && d->dev->host_shared)                      // the device's value (Jetson AGX Orin, Thor)
    {
        qml_log(QML_LOG_INFO, "runner", "--expert-host: the GPU shares memory with the CPU; no expert cache, experts read in host memory");
        return true;
    }
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess)
        return false;
    // with expert_keep_rows the pass buffers are held already: expert_keep_bytes is what grows past them; without, less what is held
    const uint64_t keep = beside + (m.expert_keep_rows ? m.expert_keep_bytes : m.expert_keep_bytes > d->xc_held ? m.expert_keep_bytes - d->xc_held : 0);
    const uint64_t budget = fr > keep ? fr - keep : 0;                                          // the cache's bytes
    const auto al = [](uint64_t b) { return (b + 255) / 256 * 256; };
    const auto a16 = [](uint64_t b) { return (b + 15) / 16 * 16; };
    uint64_t g0 = 0, u0 = 0, d0 = 0;                                     // the largest layer's rows (16-byte multiples)
    uint32_t n_layers = 0;
    // the layers whose experts are in the host arena: a layer kept on the GPU (exec: host memory too small for all experts) has
    // no cache entries
    const auto cached = [&](const qml_runner_layer_t & y) {
        const uint8_t * a = QML_PTR_CAST(const uint8_t *, y.up_exps.data);
        return (has(y.gate_exps) || m.wide_n) && has(y.up_exps) && has(y.down_exps) &&   // (Mistral 5: no gate rows)
               (m.expert_file || !m.host_arena_dev || (a >= m.host_arena_dev && a < m.host_arena_dev + m.host_arena_bytes));
    };
    for (const qml_runner_layer_t & y : d->layers)
        if (cached(y))
        {
            g0 = m.moe_act == 4 ? 0 : std::max(g0, a16(QML_CAST(uint64_t, y.gate_exps.ne1) * y.gate_exps.nb1));   // act 4: no gate rows
            u0 = std::max(u0, a16(QML_CAST(uint64_t, y.up_exps.ne1) * y.up_exps.nb1));
            d0 = std::max(d0, a16(QML_CAST(uint64_t, y.down_exps.ne1) * y.down_exps.nb1));
            n_layers++;
        }
    if (!n_layers)
        return true;
    if (m.expert_ram_slots)
    {
        // exclusive tiers: RAM slot r of a kind at r times the layer's nb2, the same for every layer (as the pools' slots)
        const char * no = m.expert_cpu ? "--expert-cpu" : m.expert_peer ? "--expert-peer" : (m.expert_lend_bytes || d->xc_pass_bytes) ? "lendable slots"
                        : (m.layer_first || m.layer_end) ? "--gpus" : nullptr;
        for (const qml_runner_layer_t & y : d->layers)
            if (!no && cached(y) && ((m.moe_act != 4 && y.gate_exps.nb2 != g0) || y.up_exps.nb2 != u0 || y.down_exps.nb2 != d0 ||
                                     a16(QML_CAST(uint64_t, y.up_exps.ne1) * y.up_exps.nb1) != u0 || a16(QML_CAST(uint64_t, y.down_exps.ne1) * y.down_exps.nb1) != d0))
                no = "experts of different sizes";
        if (no)
        {
            qml_log(QML_LOG_ERROR, "runner", "--expert-host: the experts do not fit in host memory, and the GPU / RAM tiers do not run with %s", no);
            return false;
        }
    }
    const size_t L = d->layers.size();
    // [slots] gate rows, up rows, down rows; table [layers][n_expert]; slot keys, stamps (+ the count)
    const uint64_t one = g0 + u0 + d0, tab = al(QML_CAST(uint64_t, L) * m.n_expert * 4);
    uint64_t slots = budget > tab ? (budget - tab) / (one + 8) : 0;
    while (slots && al(slots * g0) + al(slots * u0) + al(slots * d0) + tab + 2 * al((slots + 1) * 4) > budget)
        slots--;
    slots = std::min<uint64_t>(slots, QML_CAST(uint64_t, n_layers) * m.n_expert);
    if (m.expert_file && slots <= file_call_experts(m))
    {
        // experts in the model file: every expert a call uses needs a slot (the device cannot read the file's mapping)
        qml_log(QML_LOG_ERROR, "runner", "--expert-host: experts in the model file need more device cache slots than the %u experts of a call "
                "(%llu slots in %.2f GiB)", file_call_experts(m), QML_CAST(unsigned long long, slots), QML_CAST(double, budget) / 1073741824.0);
        return false;
    }
    if (slots < QML_CAST(uint64_t, d->max_seqs) * m.top_k + (m.expert_ram_slots ? 4 : 0))
    {
        if (m.expert_ram_slots)
        {
            qml_log(QML_LOG_ERROR, "runner", "--expert-host: no device memory for the GPU tier (%llu slots)", QML_CAST(unsigned long long, slots));
            return false;
        }
        qml_log(QML_LOG_WARN, "runner", "--expert-host: %.2f GiB of device memory hold no cache (%llu slots); every expert is read over PCIe",
                QML_CAST(double, budget) / 1073741824.0, QML_CAST(unsigned long long, slots));
        return true;
    }
    uint64_t bytes = al(slots * g0) + al(slots * u0) + al(slots * d0) + tab + 2 * al((slots + 1) * 4);
    uint8_t * pg = nullptr, * pu = nullptr, * pd = nullptr;
    int32_t * table = nullptr;
    const bool lendable = (m.expert_lend_bytes || d->xc_pass_bytes) && xlend_open(d, QML_CAST(uint32_t, slots), g0, u0, d0, m.expert_lend_bytes + d->xc_pass_bytes);
    if (!lendable && d->xc_pass_bytes)
    {
        // too few slots to split on the allocation granularity: the pass buffers keep memory of their own beside a smaller
        // cache (given to the cache, no pass could borrow it back: RTX 3080, Cascade-3 Q4_0, 4 slots, every request HTTP 500)
        const uint64_t pass = d->xc_pass_bytes;
        d->xc_pass_bytes = 0;
        qml_log(QML_LOG_INFO, "runner", "--expert-host lend: %llu slots cannot be split; %.2f GiB kept beside the cache for the prefill buffers",
                QML_CAST(unsigned long long, slots), QML_CAST(double, pass) / 1073741824.0);
        return xcache_open(d, beside + pass);
    }
    if (lendable)
    {
        // the pools in virtual memory (their last slots lendable), the tables apart
        pg = QML_PTR_CAST(uint8_t *, d->xc_lend.va[0]), pu = QML_PTR_CAST(uint8_t *, d->xc_lend.va[1]), pd = QML_PTR_CAST(uint8_t *, d->xc_lend.va[2]);
        if (!pg)
            pg = pu;                                            // no gate rows (act 4): the gate pool is the up pool (never read)
        bytes = tab + 2 * al((slots + 1) * 4);
        if (cudaMalloc(&d->xc_mem, bytes) != cudaSuccess)
        {
            cudaGetLastError();
            d->xc_mem = nullptr;
            return false;
        }
        table = QML_PTR_CAST(int32_t *, d->xc_mem);
        bytes += d->xc_lend.bytes[0] + d->xc_lend.bytes[1] + d->xc_lend.bytes[2];
    }
    else
    {
        if (cudaMalloc(&d->xc_mem, bytes) != cudaSuccess)
        {
            cudaGetLastError();
            d->xc_mem = nullptr;
            return false;
        }
        pg = QML_PTR_CAST(uint8_t *, d->xc_mem), pu = pg + al(slots * g0), pd = pu + al(slots * u0);
        table = QML_PTR_CAST(int32_t *, pd + al(slots * d0));
    }
    int32_t * keys = QML_PTR_CAST(int32_t *, QML_PTR_CAST(uint8_t *, table) + tab);
    uint32_t * stamp = QML_PTR_CAST(uint32_t *, QML_PTR_CAST(uint8_t *, keys) + al((slots + 1) * 4));
    if (cudaMemset(table, 0xff, QML_CAST(size_t, L) * m.n_expert * 4) != cudaSuccess || cudaMemset(keys, 0xff, QML_CAST(size_t, slots + 1) * 4) != cudaSuccess ||
        cudaMemset(stamp, 0, QML_CAST(size_t, slots + 1) * 4) != cudaSuccess)
        return false;
    d->xc.assign(L, {});
    for (size_t l = 0; l < L; l++)
    {
        const qml_runner_layer_t & y = d->layers[l];
        if (!cached(y))
            continue;
        qml_runner::xcache_t & c = d->xc[l];
        c.key0 = QML_CAST(uint32_t, l * m.n_expert), c.slot = table + c.key0, c.expert = keys, c.stamp = stamp, c.gate = pg, c.up = pu, c.down = pd;
    }
    d->xc_slots = d->xc_active = QML_CAST(uint32_t, slots), d->xc_nb2[0] = g0, d->xc_nb2[1] = u0, d->xc_nb2[2] = d0;
    if (m.expert_ram_slots)
    {
        // exclusive tiers: the last n pool slots and the last n RAM slots spare (n = 32, at most a quarter of either), the spare
        // pool slots stamped never to be evicted; the table filled by qml_runner_expert_put
        const uint32_t ns = std::min<uint32_t>({ 32u, QML_CAST(uint32_t, slots) / 4, m.expert_ram_slots / 4 });
        std::vector<int32_t> sp(1 + 2 * QML_CAST(size_t, ns));
        sp[0] = QML_CAST(int32_t, ns);
        for (uint32_t i = 0; i < ns; i++)
            sp[1 + i] = QML_CAST(int32_t, slots - ns + i), sp[1 + ns + i] = QML_CAST(int32_t, m.expert_ram_slots - ns + i);
        if (!ns || cudaMalloc(&d->xc_spare, sp.size() * 4) != cudaSuccess ||
            cudaMemcpy(d->xc_spare, sp.data(), sp.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(stamp + slots - ns, 0xff, QML_CAST(size_t, ns) * 4) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        d->xc_nspare = ns;
        d->xc_where.assign(L * m.n_expert, -1);
        qml_log(QML_LOG_INFO, "runner", "--expert-host: GPU / RAM tiers: %llu device slots and %u RAM slots (%u of each spare for the swaps)",
                QML_CAST(unsigned long long, slots), m.expert_ram_slots, ns);
    }
    if (d->xc_lend.on)
        qml_log(QML_LOG_INFO, "runner", "--expert-host: the cache's last %u slots (%.2f GiB) can be lent", d->xc_slots - d->xc_lend.keep,
                QML_CAST(double, d->xc_lend.tail[0] + d->xc_lend.tail[1] + d->xc_lend.tail[2]) / 1073741824.0);
    if (m.expert_file)
    {
        // experts in the model file: the copy list's host copy ([0] the count, expert / slot pairs) and the stage, pinned and
        // mapped: m.expert_file slots of one expert (a layer's n_expert at least: one call's; fewer than asked for when the
        // host cannot pin them), which keep the experts read last; per cached layer its experts' file addresses and row bytes
        const uint64_t one_b = g0 + u0 + d0;
        uint64_t ns = std::min<uint64_t>(std::max(m.expert_file, m.n_expert), QML_CAST(uint64_t, n_layers) * m.n_expert);
        void * lh = nullptr, * sh = nullptr, * sd = nullptr;
        while (cudaHostAlloc(&sh, ns * one_b, cudaHostAllocMapped) != cudaSuccess && ns > m.n_expert)
            cudaGetLastError(), sh = nullptr, ns = std::max<uint64_t>(ns / 2, m.n_expert);
        const uint64_t stage = ns * one_b;
        if (!sh || cudaHostAlloc(&lh, (1 + 4 * QML_CAST(size_t, m.n_expert)) * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostGetDevicePointer(&sd, sh, 0) != cudaSuccess)
        {
            cudaGetLastError();
            cudaFreeHost(lh);
            cudaFreeHost(sh);
            qml_log(QML_LOG_ERROR, "runner", "--expert-host: no pinned host memory for the experts' stage (%.2f GB)", QML_CAST(double, stage) / 1e9);
            return false;
        }
        d->xf_list = QML_PTR_CAST(int32_t *, lh), d->xf_stage = QML_PTR_CAST(uint8_t *, sh), d->xf_stage_dev = QML_PTR_CAST(uint8_t *, sd);
        // the copying threads: half the CPUs, at most k_xf_threads (with the caller), none on a single CPU
        constexpr uint32_t k_xf_threads = 8;
        const uint32_t hc = std::max<uint32_t>(1, std::thread::hardware_concurrency());
        d->xf_pool = xpool_open(std::min<uint32_t>(k_xf_threads, std::max<uint32_t>(hc / 2, 1)) - 1);
        d->xf_held.slot_bytes = one_b, d->xf_held.slot.assign(L * m.n_expert, -1), d->xf_held.key.assign(ns, -1), d->xf_held.stamp.assign(ns, 0);
        d->xf_held.pass.assign(ns, 0), d->xf_held.n_use.assign(L * m.n_expert, 0), d->xf_held.n_step = d->max_seqs * m.top_k;
        d->xf_held.pool.assign(slots, -1), d->xf_held.on_gpu.assign(L * m.n_expert, 0);
        d->xf.assign(2 * L, {});
        d->xf_next.assign(d->m.n_slots, 0);
        for (size_t l = 0; l < L; l++)
        {
            const qml_runner_layer_t & y = d->layers[l];
            if (!cached(y))
                continue;
            qml_runner::xfetch_t & f = d->xf[l];
            f.gate = m.moe_act == 4 ? nullptr : QML_PTR_CAST(const uint8_t *, y.gate_exps.data);
            f.up = QML_PTR_CAST(const uint8_t *, y.up_exps.data), f.down = QML_PTR_CAST(const uint8_t *, y.down_exps.data);
            f.gate_nb2 = y.gate_exps.nb2, f.up_nb2 = y.up_exps.nb2, f.down_nb2 = y.down_exps.nb2;
            f.g = m.moe_act == 4 ? 0 : QML_CAST(uint64_t, y.gate_exps.ne1) * y.gate_exps.nb1;
            f.u = QML_CAST(uint64_t, y.up_exps.ne1) * y.up_exps.nb1, f.dn = QML_CAST(uint64_t, y.down_exps.ne1) * y.down_exps.nb1;
            f.list = d->xf_list, f.stage = d->xf_stage, f.held = &d->xf_held, f.key0 = QML_CAST(uint32_t, l * m.n_expert), f.pool = d->xf_pool;
            f.o_up = g0, f.o_down = g0 + u0;
            f.n_all = QML_CAST(uint32_t, L);
            d->xf[L + l] = f, d->xf[L + l].pass = true;
        }
        for (size_t l = d->xf.size(), nx = l; l-- > 0;)                  // (the two halves of d->xf hold the same layers)
        {
            if (l + 1 == L)
                nx = d->xf.size();
            if (d->xf[l].up)
                d->xf[l].next = nx < d->xf.size() ? &d->xf[nx] : nullptr, nx = l;
        }
        qml_log(QML_LOG_INFO, "runner", "--expert-host: experts in the model file: %llu of them kept in pinned host memory (%.2f GB); "
                "the device cache gets every expert a call uses from there", QML_CAST(unsigned long long, ns), QML_CAST(double, stage) / 1e9);
    }
    qml_log(QML_LOG_INFO, "runner", "--expert-host: device cache of %u experts shared by %u layers (%.1f of %u a layer, %.2f GiB, LRU); the rest read "
            "from %s", d->xc_slots, n_layers, QML_CAST(double, slots) / n_layers, m.n_expert, QML_CAST(double, bytes) / 1073741824.0,
            m.expert_file ? "the model file" : "host memory");
    return true;
}

//------------------------------------------------------------
//Func : xfetch_run
//m.expert_file: the experts of one cache step's copy list into the stage, and the list's entries for copy_k: the stage slot the
//expert is read from, its device cache slot, the stage slot the expert that leaves the device cache is written to (-1: none).
//An expert the stage holds stays where it is; the others are read from the model file: their pages are asked for first
//(MADV_WILLNEED: the kernel reads them ahead), then the pool's threads and this one copy them (several page faults, so several
//disk reads, at once). A stage slot is taken first from the experts the device cache holds too, then from the ones used least
//recently, so that the two together hold as many experts as they can. A prompt over several passes goes through all layers again
//and again and uses more experts than both hold: least recent first would drop each one before the next pass needs it, so its
//calls (f.pass) take the slots such a pass read into last and leave the others; a prompt of one pass has no next pass and takes
//slots as a step does, unless it is long enough to take a layer's rows in several calls: it uses most of the experts, and least
//recent first would drop what its later layers need (on a short prompt too the rule costs the answer: RTX 3080, Qwen4-35B-A3B
//Q8_0 138.7 -> 149.6 ms/token). While such a pass computes a layer the
//disk would wait: a thread reads the next layer's experts that neither holds into the page cache, the most asked for first
//(RTX 3080, Qwen4-35B-A3B UD-Q4_K_XL, a pass of 3,621 tokens: 18.9 s in fetches at the disk's rate, 8.8 s between them).
//Runs on the host in stream order (cudaLaunchHostFunc): no CUDA calls, and the copies of earlier fetches
//are done.
//RTX 4090 with an RTX 3080's cache, host budget and page cache (2.5 GB), Qwen4-35B-A3B Q8_0, two runs each: a prompt of 3,692
//tokens 48.0 -> 36.0 s to the first token (100 -> 64 GB read), short questions' decode 83 ms/token as before (86 with the
//rule on every prompt). Cascade-3 Q4_0, no disk reads: every expert copied into a stage of one call's experts 42.1 ms/token,
//the stage keeping experts 31.3, the evicted ones back into it 33.7 with a sixth of the file reads, the prefill buffers lent
//to the device cache 25.0
//  in: v — the layer's qml_runner::xfetch_t
// out: none
//------------------------------------------------------------
void xfetch_run(void * v)
{
    const qml_runner::xfetch_t & f = *QML_PTR_CAST(const qml_runner::xfetch_t *, v);
    qml_runner::xstage_t & h = *f.held;
    const uint32_t n = QML_CAST(uint32_t, std::max<int32_t>(f.list[0], 0)), ns = QML_CAST(uint32_t, h.key.size());
    if (!n)
        return;
    if (n > ns)
    {
        qml_log(QML_LOG_ERROR, "runner", "--expert-host: %u experts of one call do not fit the stage's %u slots", n, ns);
        return;
    }
    h.clock++, h.todo.clear(), h.n_ask += n;
    // again: another call of the same layer in this forward (more experts than a step asks for: not the next step's)
    const bool same = f.key0 == h.last, again = same && n > h.n_step, was = h.big;
    if (h.last == UINT32_MAX || f.key0 < h.last)
        h.big = false;
    h.last = f.key0, h.big = h.big || again;
    const bool first = !same || (again && !was);                            // the layer's first fetch, or the one that shows a long pass
    const bool pass = f.pass || h.big;
    // a slot for expert key: not one this fetch uses (-1: every slot is)
    // back: for an expert that leaves the device cache; in a pass only in the place of one held twice or read by a pass
    const auto take = [&](int32_t key, bool back) {
        constexpr uint64_t k_only = 1ull << 60;                       // held here only; twice that: and not read by a pass
        uint64_t best = UINT64_MAX;
        uint32_t s = 0;
        for (uint32_t i = 0; i < ns; i++)
            if (h.stamp[i] != h.clock)
            {
                uint64_t r = h.stamp[i];
                if (h.key[i] >= 0 && !h.on_gpu[QML_CAST(size_t, h.key[i])])
                    r = !pass ? k_only + r : h.pass[i] ? 2 * k_only - r : 2 * k_only + r;
                if (r < best)
                    best = r, s = i;
            }
        if (best == UINT64_MAX || (back && pass && best >= 2 * k_only))
            return -1;
        h.pass[s] = pass && !back;
        if (h.key[s] >= 0)
            h.slot[QML_CAST(size_t, h.key[s])] = -1;
        h.key[s] = key, h.stamp[s] = h.clock, h.slot[QML_CAST(size_t, key)] = QML_CAST(int32_t, s);
        return QML_CAST(int32_t, s);
    };
    // the device cache after this step: the experts that leave it, then the ones that come
    std::vector<int32_t> ex(n), at(n), old(n);
    for (uint32_t k = 0; k < n; k++)
    {
        ex[k] = f.list[1 + 2 * k], at[k] = f.list[2 + 2 * k], old[k] = h.pool[QML_CAST(size_t, at[k])];
        if (old[k] >= 0)
            h.on_gpu[QML_CAST(size_t, old[k])] = 0;
    }
    for (uint32_t k = 0; k < n; k++)
    {
        const int32_t key = QML_CAST(int32_t, f.key0) + ex[k], s = h.slot[QML_CAST(size_t, key)];
        h.pool[QML_CAST(size_t, at[k])] = key, h.on_gpu[QML_CAST(size_t, key)] = 1, h.n_use[QML_CAST(size_t, key)]++;
        if (s >= 0)
            h.stamp[QML_CAST(size_t, s)] = h.clock;
    }
    for (uint32_t k = 0; k < n; k++)
    {
        const int32_t key = QML_CAST(int32_t, f.key0) + ex[k];
        int32_t s = h.slot[QML_CAST(size_t, key)];
        if (s < 0)
            s = take(key, false), h.todo.push_back({ QML_CAST(uint32_t, ex[k]), QML_CAST(uint32_t, s) });   // (n <= ns: one is free)
        f.list[1 + 4 * k] = s, f.list[2 + 4 * k] = at[k], f.list[3 + 4 * k] = -1, f.list[4 + 4 * k] = 0;
    }
    for (uint32_t k = 0; k < n; k++)
        if (old[k] >= 0 && h.slot[QML_CAST(size_t, old[k])] < 0)
            f.list[3 + 4 * k] = take(old[k], true);
    if (!h.todo.empty())
    {
        h.n_read += h.todo.size();
        if (f.pool)
            f.pool->ra_pause(true);
        for (const auto & t : h.todo)
            qml_runner::xpool_t::ahead(f.gate ? f.gate + t.first * f.gate_nb2 : nullptr, f.g), qml_runner::xpool_t::ahead(f.up + t.first * f.up_nb2, f.u),
                qml_runner::xpool_t::ahead(f.down + t.first * f.down_nb2, f.dn);
        if (f.pool && h.todo.size() > 1)
            f.pool->run(f, QML_CAST(uint32_t, h.todo.size()));
        else
            for (uint32_t k = 0; k < h.todo.size(); k++)
                xfetch_one(f, k);
        if (f.pool)
            f.pool->ra_pause(false);
    }
    if (!f.pool || !(first || !pass))
        return;
    // the next layer's experts to read ahead (a forward that is no such pass: none)
    std::vector<qml_runner::xpool_t::range_t> l;
    const qml_runner::xfetch_t * x = pass ? f.next : nullptr;
    if (x)
    {
        const uint32_t ne = QML_CAST(uint32_t, h.slot.size() / f.n_all);
        std::vector<uint32_t> e;
        for (uint32_t i = 0; i < ne; i++)
            if (h.slot[QML_CAST(size_t, x->key0) + i] < 0 && !h.on_gpu[QML_CAST(size_t, x->key0) + i])
                e.push_back(i);
        std::stable_sort(e.begin(), e.end(), [&](uint32_t a, uint32_t b) { return h.n_use[QML_CAST(size_t, x->key0) + a] > h.n_use[QML_CAST(size_t, x->key0) + b]; });
        for (const uint32_t i : e)
            l.push_back({ x->gate ? x->gate + i * x->gate_nb2 : nullptr, x->g }), l.push_back({ x->up + i * x->up_nb2, x->u }),
                l.push_back({ x->down + i * x->down_nb2, x->dn });
    }
    f.pool->ra_set(l);
}

//------------------------------------------------------------
//Func : cpu_open
//--expert-host-cpu (m.expert_cpu, with the expert cache): per MoE layer the CPU's view of its experts (host addresses in the host
//arena, host copies of the biases; types the workers decode), the job board in mapped host memory for decode calls of up to
//64 tokens (and max_seqs), and the workers. A call copies at most two of the experts the cache lacks into it (cpu_swap; the
//side swaps of the DeepSeek-V4.1 executor: 2 was best at 1 to 8 users with CPU experts)
//  in: d
// out: false when the board could not be had (no CPU path: true)
//------------------------------------------------------------
bool cpu_open(qml_runner * d)
{
    const qml_runner_model_t & m = d->m;
    if (!m.expert_cpu || d->xc.empty() || !m.host_arena || !m.host_arena_dev)
        return true;
    const uint32_t E = m.n_embd;
    const auto in_arena = [&](const void * p) {
        const uint8_t * a = QML_PTR_CAST(const uint8_t *, p);
        return a >= m.host_arena_dev && a < m.host_arena_dev + m.host_arena_bytes;
    };
    const auto host_of = [&](const void * p) { return m.host_arena + (QML_PTR_CAST(const uint8_t *, p) - m.host_arena_dev); };
    const auto host_copy = [](const qml_runner_w_t & w, size_t n, std::vector<float> & out) {
        out.clear();
        if (!w.data)
            return true;
        out.resize(n);
        return cudaMemcpy(out.data(), w.data, n * 4, cudaMemcpyDefault) == cudaSuccess;
    };
    std::vector<cpu_layer_t> L(d->layers.size());
    d->cpu_on.assign(d->layers.size(), false);
    uint32_t n_on = 0;
    for (size_t l = 0; l < d->layers.size(); l++)
    {
        const qml_runner_layer_t & y = d->layers[l];
        if (l >= d->xc.size() || !d->xc[l].slot || !in_arena(y.gate_exps.data) || !in_arena(y.up_exps.data) || !in_arena(y.down_exps.data) ||
            !cpu_type_ok(y.gate_exps.type) || y.up_exps.type != y.gate_exps.type || !cpu_type_ok(y.down_exps.type) || E % 32 || y.gate_exps.ne1 % 32)
            continue;
        cpu_layer_t & c = L[l];
        c.gate = host_of(y.gate_exps.data), c.up = host_of(y.up_exps.data), c.down = host_of(y.down_exps.data);
        c.gate_nb1 = y.gate_exps.nb1, c.gate_nb2 = y.gate_exps.nb2, c.up_nb1 = y.up_exps.nb1, c.up_nb2 = y.up_exps.nb2;
        c.down_nb1 = y.down_exps.nb1, c.down_nb2 = y.down_exps.nb2;
        c.gate_type = y.gate_exps.type, c.up_type = y.up_exps.type, c.down_type = y.down_exps.type, c.F = y.gate_exps.ne1;
        c.act = m.moe_act, c.alpha = m.act_alpha, c.limit = m.act_limit, c.beta = m.act_beta, c.value_beta = m.act_value_beta;
        if (!host_copy(y.gate_exps_b, QML_CAST(size_t, m.n_expert) * c.F, c.gate_b) || !host_copy(y.up_exps_b, QML_CAST(size_t, m.n_expert) * c.F, c.up_b) ||
            !host_copy(y.down_exps_b, QML_CAST(size_t, m.n_expert) * E, c.down_b))
            return false;
        c.on = true, d->cpu_on[l] = true, n_on++;
    }
    if (!n_on)
    {
        qml_log(QML_LOG_WARN, "runner", "--expert-host-cpu: no MoE layer whose expert types the CPU workers decode; off");
        return true;
    }
    const auto al = [](uint64_t b) { return (b + 255) / 256 * 256; };
    d->cpu_rows = std::min<uint32_t>(64, std::max<uint32_t>(1, d->max_seqs)), d->cpu_pairs = d->cpu_rows * m.top_k, d->cpu_emax = (E + 15) / 16 * 16;
    qml_tensor_cpu_job_t hd{};
    hd.rows_max = d->cpu_rows, hd.pairs_max = d->cpu_pairs, hd.e_max = d->cpu_emax;
    hd.o_pair = al(sizeof(qml_tensor_cpu_job_t)), hd.o_xq = hd.o_pair + al(QML_CAST(uint64_t, d->cpu_pairs) * 4);
    hd.o_xd = hd.o_xq + al(QML_CAST(uint64_t, d->cpu_rows) * d->cpu_emax), hd.o_xs = hd.o_xd + al(QML_CAST(uint64_t, d->cpu_rows) * (d->cpu_emax / 32) * 4);
    hd.o_y = hd.o_xs + al(QML_CAST(uint64_t, d->cpu_rows) * (d->cpu_emax / 32) * 4);
    const uint64_t bytes = hd.o_y + al(QML_CAST(uint64_t, d->cpu_pairs) * d->cpu_emax * 4);
    void * h = nullptr, * dv = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&dv, h, 0) != cudaSuccess)
    {
        cudaGetLastError();
        cudaFreeHost(h);
        return false;
    }
    memset(h, 0, bytes);
    memcpy(h, &hd, sizeof hd);
    d->cpu_job_h = QML_PTR_CAST(qml_tensor_cpu_job_t *, h), d->cpu_job_d = QML_PTR_CAST(qml_tensor_cpu_job_t *, dv);
    int dev = 0;
    cudaGetDevice(&dev);
    d->cpu_pool = cpu_pool_start(d->cpu_job_h, m.n_expert, E, std::move(L), m.expert_cpu, dev);
    if (!d->cpu_pool)
        return false;
    qml_log(QML_LOG_INFO, "runner", "--expert-host-cpu: %u of %zu layers, decode calls of up to %u tokens; at most 2 uncached experts a call copied into "
            "the cache, the rest computed by the CPU", n_on, d->layers.size(), d->cpu_rows);
    return true;
}

//------------------------------------------------------------
//Func : cpu_close
//  in: d
// out: none (the workers stopped, the board freed)
//------------------------------------------------------------
void cpu_close(qml_runner * d)
{
    cpu_pool_stop(d->cpu_pool);
    d->cpu_pool = nullptr;
    cudaFreeHost(d->cpu_job_h);
    d->cpu_job_h = d->cpu_job_d = nullptr;
}

//------------------------------------------------------------
//Func : xcache_set
//a decode-kernel call of layer l on the expert cache (none: unchanged)
//  in: d; l — layer index; e (in/out) — the call
// out: none
//------------------------------------------------------------
void xcache_set(const qml_runner * d, size_t l, qml_tensor_moe_dec_t & e)
{
    if (l >= d->xc.size() || !d->xc[l].slot)
        return;
    const qml_runner::xcache_t & c = d->xc[l];
    e.cache_slot = c.slot, e.cache_expert = c.expert, e.cache_stamp = c.stamp, e.cache_gate = c.gate, e.cache_up = c.up, e.cache_down = c.down;
    e.n_cache = d->xc_active, e.cache_key0 = c.key0;
    e.cache_gate_nb2 = d->xc_nb2[0], e.cache_up_nb2 = d->xc_nb2[1], e.cache_down_nb2 = d->xc_nb2[2];
    if (e.act == 4)                                             // no gate rows: the gate pool is the up pool (never read)
        e.cache_gate = e.cache_up, e.cache_gate_nb2 = e.cache_up_nb2;
    if (d->cpu_pool && l < d->cpu_on.size() && d->cpu_on[l])
        e.cpu_job = d->cpu_job_d, e.cpu_swap = 2, e.cpu_rows_max = d->cpu_rows, e.cpu_pairs_max = d->cpu_pairs, e.cpu_e_max = d->cpu_emax;
    if (d->xc_spare)
        e.cache_ram = 1, e.cache_spare = d->xc_spare;
    if (d->xf_stage && l < d->xf.size() / 2)
    {
        const size_t at = l + (d->xf_split && e.S > d->max_seqs ? d->xf.size() / 2 : 0);   // (a step has max_seqs rows at most)
        e.cache_fetch = xfetch_run, e.cache_fetch_ctx = QML_CONST_CAST(qml_runner::xfetch_t *, &d->xf[at]), e.cache_fetch_list = d->xf_list;
        e.cache_fetch_stage = d->xf_stage_dev, e.cache_fetch_nb = d->xf_held.slot_bytes;
    }
}

//------------------------------------------------------------
//Func : xexp_ok
//whether the one-call block expands experts of a type: qml_tensor_dequant_experts_block's types (qml_tensor_dequant_block's
//and IQ3_XXS, IQ4_XS; also without the expert cache: RTX 4090 Qwen3.5-35B-A3B Q3_K_M took the decode kernel's
//64-row pieces past 33 rows)
//  in: d; type
// out: true when it does
//------------------------------------------------------------
bool xexp_ok(const qml_runner * d, int type)
{
    (void)d;
    return qml_tensor_dequant_experts_block(type, nullptr, nullptr) != 0;
}

//------------------------------------------------------------
//Func : xcache_set_ffn
//an expanded one-call block call (qml_tensor_moe_ffn) of layer l reading the cached experts from the cache (none: unchanged)
//  in: d; l — layer index; f (in/out) — the call
// out: none
//------------------------------------------------------------
void xcache_set_ffn(const qml_runner * d, size_t l, qml_tensor_moe_ffn_t & f)
{
    if (l >= d->xc.size() || !d->xc[l].slot)
        return;
    const qml_runner::xcache_t & c = d->xc[l];
    f.cache_slot = c.slot, f.cache_gate = c.gate, f.cache_up = c.up, f.cache_down = c.down;
    f.cache_gate_nb2 = d->xc_nb2[0], f.cache_up_nb2 = d->xc_nb2[1], f.cache_down_nb2 = d->xc_nb2[2];
    f.cache_ram = d->xc_spare ? 1 : 0;
}

//------------------------------------------------------------
//Func : g4_moe_dec
//the experts of Gemma 4 rows by the decode kernel from the caller's router logits: sum = 0, then sum += the block (GELU gate,
//each selected expert's weight times its down_exps_s)
//  in: d; y; l; x, x_rs — the expert rows; S (<= QML_TENSOR_MV_MAX_S); lg — [S][n_expert] logits; sum, sum_rs (out); ws,
//      ws_bytes; em_min_s
// out: status
//------------------------------------------------------------
qml_tensor_status_t g4_moe_dec(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, const float * x, uint64_t x_rs, uint32_t S, const float * lg,
                           float * sum, uint64_t sum_rs, void * ws, size_t ws_bytes, uint32_t em_min_s)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    if (cudaMemset2DAsync(sum, sum_rs * 4, 0, QML_CAST(size_t, E) * 4, S, d->st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_moe_dec_t e{};
    e.E = E, e.F = y.gate_exps.ne1, e.n_expert = m.n_expert, e.top_k = m.top_k, e.S = S, e.gating = m.gating, e.norm_topk = m.norm_topk;
    e.w_scale = m.w_scale, e.router = QML_PTR_CAST(const float *, y.gate_inp.data);
    e.gate_type = y.gate_exps.type, e.up_type = y.up_exps.type, e.down_type = y.down_exps.type;
    e.exp_gscale = gscale_of(y);
    e.gate = y.gate_exps.data, e.gate_nb1 = y.gate_exps.nb1, e.gate_nb2 = y.gate_exps.nb2;
    e.up = y.up_exps.data, e.up_nb1 = y.up_exps.nb1, e.up_nb2 = y.up_exps.nb2;
    e.down = y.down_exps.data, e.down_nb1 = y.down_exps.nb1, e.down_nb2 = y.down_exps.nb2;
    e.x = x, e.x_rs = x_rs, e.h = sum, e.h_rs = sum_rs, e.ws = ws, e.ws_bytes = ws_bytes, e.norm_w = nullptr, e.norm_eps = m.eps;
    e.em_min_s = em_min_s, e.act = m.moe_act, e.logits = lg;
    xcache_set(d, l, e);
    e.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
    e.n_expert_groups = m.n_expert_groups, e.n_group_used = m.n_group_used;
    e.down_pipe_sms = d->pipe_sms;
    return qml_tensor_moe_decode(&e, d->st);
}

//------------------------------------------------------------
//Func : is_plan_down
//whether a decode step's dense down projection runs on the step's plan (batch_invariant 0, compute capability 8.x / 9.x / 10.x, more than
//k_dec_plan_rows rows, BF16 weight): the weights of few row blocks leave the matvec's second wave nearly empty there (RTX 4090,
//2560 x 9728 at 16 / 32 rows: matvec 103.4 / 130.0 us, plan 88.1 / 82.9; 8 rows 91.1 / 88.1)
//  in: d; y; S
// out: true for the plan
//------------------------------------------------------------
bool is_plan_down(const qml_runner * d, const qml_runner_layer_t & y, uint32_t S)
{
    return !d->m.batch_invariant && d->dec_dense && (is_cc8() || is_cc9() || is_cc10()) && S > dec_plan_rows() && y.w_down.type == QML_TENSOR_T_BF16 &&
           y.w_down.nb1 == QML_CAST(uint64_t, y.w_down.ne0) * 2 && y.w_down.ne0 % 8 == 0;
}

//------------------------------------------------------------
//Func : is_plan_ffn
//whether a decode step's dense FFN runs gate and up on the step's plan too (is_plan_down on compute capability 9.x / 10.x, SiLU or
//GELU gate, BF16 gate and up with packed rows the GEMM takes as they are, a norm before them): the norm's rows as bf16, two GEMMs,
//qml_tensor_swiglu_rows with bf16 rows (GELU: the element-wise product, then its rows as bf16), down
//  in: d; y; S
// out: true for the plan
//------------------------------------------------------------
bool is_plan_ffn(const qml_runner * d, const qml_runner_layer_t & y, uint32_t S)
{
    const uint32_t E = d->m.n_embd;
    for (const qml_runner_w_t * w : { &y.w_gate, &y.w_up })
        if (!w->data || w->type != QML_TENSOR_T_BF16 || w->ne0 != E || w->nb1 != QML_CAST(uint64_t, E) * 2 || QML_PTR_CAST(uintptr_t, w->data) % 16)
            return false;
    return (is_cc9() || is_cc10()) && is_plan_down(d, y, S) && d->m.ffn_act <= 1 && d->m.dec_bf16_mma && d->act2 && has(y.ffn_norm) && y.w_up.ne1 == y.w_gate.ne1 &&
           E % 8 == 0 && d->ff % 4 == 0;
}

//------------------------------------------------------------
//Func : plan_down
//a decode step's down projection on the step's plan (is_plan_down): the activation rows (d->ff apart) into x, then added to
//out for QML_TENSOR_MV_ADD
//  in: d; y; S; out — rows of n_embd; op — QML_TENSOR_MV_STORE or ADD; in_type — the activation rows' values: QML_TENSOR_T_F32,
//      or QML_TENSOR_T_BF16 (the gated matvec's out_type); in_rs — the rows' stride in values of in_type (0: d->ff); in — the
//      rows (NULL: d->act)
// out: status
//------------------------------------------------------------
qml_tensor_status_t plan_down(qml_runner * d, const qml_runner_layer_t & y, uint32_t S, float * out, uint32_t op, int in_type, uint32_t in_rs = 0,
                              const void * in = nullptr)
{
    const uint32_t E = d->m.n_embd;
    float * dst = op == QML_TENSOR_MV_ADD ? d->x : out;
    qml_tensor_dense_call_t c{};
    c.w_type = y.w_down.type, c.w = y.w_down.data, c.w_nb1 = y.w_down.nb1, c.n = y.w_down.ne1, c.k = y.w_down.ne0, c.in = in ? in : d->act;
    c.in_nb1 = QML_CAST(size_t, in_rs ? in_rs : d->ff) * (in_type == QML_TENSOR_T_BF16 ? 2 : 4), c.n_tokens = S, c.out = dst, c.out_nb1 = QML_CAST(size_t, E) * 4, c.in_type = in_type;
    qml_tensor_status_t r = run_dense(d, c);
    if (r == QML_TENSOR_OK && op == QML_TENSOR_MV_ADD)
        r = ew_add(out, E, d->x, E, S, E, d->st);
    return r;
}

//------------------------------------------------------------
//Func : dense_ffn
//a decode step's dense FFN of the ffn_norm rows of h: gate and up (the spec's activation: SiLU, or GELU with ffn_act) as one
//gated matvec, or as two calls and an element-wise product (GELU on int8-input weights, or gate and up of different types:
//the two calls keep their paths and bits, as), then down into out; h's int8 codes only for quantized gate
//weights (the matvec reads h with the norm otherwise)
//  in: d; y; S; out — rows of n_embd at that stride; op — QML_TENSOR_MV_STORE or ADD for the down rows; xin — the ffn_norm rows
//      of h as bf16 (n_embd apart) when the caller wrote them (is_plan_ffn only), or NULL
// out: status
//------------------------------------------------------------
qml_tensor_status_t dense_ffn(qml_runner * d, const qml_runner_layer_t & y, uint32_t S, float * out, uint32_t op, const void * xin = nullptr)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, F = y.w_gate.ne1;   // the layer's own width F, rows d->ff apart (Gemma 4 E2B / E4B layers differ)
    const bool fused = !m.ffn_act || (!quantized(y.w_gate) && y.w_up.type == y.w_gate.type && y.w_up.nb1 == y.w_gate.nb1);
    qml_tensor_status_t r = QML_TENSOR_OK;
    if (quantized(y.w_gate) && (r = quant(d, d->h, E, S, E, &y.ffn_norm)) != QML_TENSOR_OK)
        return r;
    if (is_plan_ffn(d, y, S))
    {
        // gate and up on the plan from the norm's bf16 rows, SwiGLU's rows as bf16 over the first half of each gate row
        // (2 * d->ff bf16 values apart), down from them
        const void * xn = xin ? xin : d->x;
        if ((!xin && (r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.ffn_norm.data), m.eps, d->x, E, QML_TENSOR_T_BF16, d->st)) != QML_TENSOR_OK) ||
            (r = dec_mm_set(d, std::array<const qml_runner_w_t *, 2>{ &y.w_gate, &y.w_up }.data(), xn, E, S,
                            std::array<float *, 2>{ d->act, d->act2 }.data(), std::array<uint32_t, 2>{ d->ff, d->ff }.data(), 2)) != QML_TENSOR_OK)
            return r;
        if (m.ffn_act == 1)
        {
            // GELU gate (Gemma 3 / 4): gelu(g) * u as bf16 rows [S][F] into o when they fit there (its rows of HQD floats; the
            // attention output and the FFN norm's rows are read by then), else as fp32 over the gate rows, then those rows as bf16
            // over the up rows: the same values (the fp32 product rounded once), one launch less. Down from them (the gated
            // matvec before read gate and up 16 rows a block: H200 Gemma 4 31B 32 rows 2 x 109 us, the weights near 2 TB/s)
            qml_tensor_eltwise_t ew = glu_ew_of(m, S, F, d->act2, d->ff, d->act, d->ff);
            if (QML_CAST(uint64_t, F) <= 2ull * dims_max(m).HQD)
            {
                ew.out = QML_PTR_CAST(float *, d->o), ew.out_rs = F, ew.out_type = QML_TENSOR_T_BF16;
                if ((r = qml_tensor_eltwise(&ew, d->st)) != QML_TENSOR_OK)
                    return r;
                return plan_down(d, y, S, out, op, QML_TENSOR_T_BF16, F, d->o);
            }
            if ((r = qml_tensor_eltwise(&ew, d->st)) != QML_TENSOR_OK ||
                (r = qml_tensor_dequant_bf16(QML_TENSOR_T_F32, d->act, QML_CAST(size_t, d->ff) * 4, S, F, d->act2, d->st)) != QML_TENSOR_OK)
                return r;
            return plan_down(d, y, S, out, op, QML_TENSOR_T_BF16, F, d->act2);
        }
        if ((r = qml_tensor_swiglu_rows(d->act, d->act2, S, F, d->ff, nullptr, 0, QML_TENSOR_T_BF16, d->st)) != QML_TENSOR_OK)
            return r;
        return plan_down(d, y, S, out, op, QML_TENSOR_T_BF16, 2 * d->ff);
    }
    // the gated matvec on tensor cores before the plan's down: its rows as bf16 (d->ff bf16 values apart), the values the plan
    // made of the fp32 rows (the same bits, no conversion before down; SGLang / vLLM act_and_mul)
    const bool act_bf = fused && is_plan_down(d, y, S) && y.w_gate.type == QML_TENSOR_T_BF16 && m.dec_bf16_mma && d->ff % 8 == 0;
    if (fused)
        r = mvq(d, y.w_gate, d->h, E, S, d->act, d->ff, glu_op_of(m), &y.ffn_norm, nullptr,
                &y.w_up, act_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32);
    else
    {
        const qml_tensor_eltwise_t ew = glu_ew_of(m, S, F, d->act2, d->ff, d->act, d->ff);
        if ((r = mvq(d, y.w_gate, d->h, E, S, d->act, d->ff, QML_TENSOR_MV_STORE, &y.ffn_norm)) == QML_TENSOR_OK &&
            (r = mvq(d, y.w_up, d->h, E, S, d->act2, d->ff, QML_TENSOR_MV_STORE, &y.ffn_norm)) == QML_TENSOR_OK)
            r = qml_tensor_eltwise(&ew, d->st);
    }
    if (r != QML_TENSOR_OK || (quantized(y.w_down) && (r = quant(d, d->act, d->ff, S, F, nullptr)) != QML_TENSOR_OK))
        return r;
    if (is_plan_down(d, y, S))
        return plan_down(d, y, S, out, op, act_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32);
    return mvq(d, y.w_down, d->act, d->ff, S, out, E, op, nullptr);
}

//------------------------------------------------------------
//Func : g4_ffn
//a decode step's Gemma 4 layer FFN with experts (qml_runner_layer_t.ffn_pre_norm_2): the dense FFN of the ffn_norm rows (GELU
//gate) into x, normed by ffn_post_norm_1; the router logits of h (the matvec's RMS norm with gate_inp_s / sqrt(E)); the experts
//of the ffn_pre_norm_2 rows into g4_y, normed by ffn_post_norm_2; their sum normed by ffn_post_norm; h += it (llama.cpp gemma4)
//  in: d; y; l — layer; S
// out: status
//------------------------------------------------------------
qml_tensor_status_t g4_ffn(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, uint32_t S)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    qml_runner_w_t rs = y.gate_inp_s;
    rs.data = d->g4_rs[l];
    qml_tensor_status_t r;
    if ((r = dense_ffn(d, y, S, d->x, QML_TENSOR_MV_STORE)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->x, E, S, E, QML_PTR_CAST(const float *, y.ffn_post_norm_1.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = mv(d, y.gate_inp, d->h, E, S, d->g4_lg, m.n_expert, QML_TENSOR_MV_STORE, &rs)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.ffn_pre_norm_2.data), m.eps, d->g4_x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = g4_moe_dec(d, y, l, d->g4_x, E, S, d->g4_lg, d->g4_y, E, d->moe_ws, d->moe_ws_bytes, m.moe_em_min_s)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->g4_y, E, S, E, QML_PTR_CAST(const float *, y.ffn_post_norm_2.data), m.eps, d->g4_y, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = ew_add(d->g4_y, E, d->x, E, S, E, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->g4_y, E, S, E, QML_PTR_CAST(const float *, y.ffn_post_norm.data), m.eps, d->g4_y, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    return ew_add(d->h, E, d->g4_y, E, S, E, d->st);
}

//------------------------------------------------------------
//Func : ergo_scale
//Amazon Ergo: h[t][i] *= c[i], the residual's share of the blend (qml_runner_layer_t res_attn / res_ffn after the fold)
//  in: h (in/out) — rows of E; c — f32 [E]; rows; E; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t ergo_scale(float * h, const qml_runner_w_t & c, uint32_t rows, uint32_t E, cudaStream_t st)
{
    qml_tensor_eltwise_t ew{};
    ew.rows = rows, ew.N = E, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_NONE, ew.a = h, ew.a_rs = E;
    ew.b = c.data, ew.b_rs = 0, ew.b_cs = 1, ew.out = h, ew.out_rs = E;
    return qml_tensor_eltwise(&ew, st);
}

//------------------------------------------------------------
//Func : ergo_relu2
//Amazon Ergo: x = max(x, 0) * x in place (ReLU^2: the eltwise op MUL of x with relu(x))
//  in: x (in/out) — rows of N values ld apart; rows; N; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t ergo_relu2(float * x, uint64_t ld, uint32_t rows, uint32_t N, cudaStream_t st)
{
    qml_tensor_eltwise_t ew{};
    ew.rows = rows, ew.N = N, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_RELU, ew.a = x, ew.a_rs = ld;
    ew.b = x, ew.b_rs = ld, ew.b_cs = 1, ew.out = x, ew.out_rs = ld;
    return qml_tensor_eltwise(&ew, st);
}

//------------------------------------------------------------
//Func : ergo_mlp
//a decode step's Amazon Ergo MLP without a gate (the dense first layer, the shared expert): down(relu(up x)^2)
//  in: d; up, down — weights; x — the normed rows [S][E]; S; out (out) — [S][E]
// out: status
//------------------------------------------------------------
qml_tensor_status_t ergo_mlp(qml_runner * d, const qml_runner_w_t & up, const qml_runner_w_t & down, const float * x, uint32_t S, float * out)
{
    const uint32_t E = d->m.n_embd, F = up.ne1;
    qml_tensor_status_t r;
    // ReLU^2 in the up matvec's store where it takes it (one row: QML_TENSOR_MV_RELU2, the same bits), else the element-wise pass
    if ((r = mv(d, up, x, E, S, d->act, d->ff, QML_TENSOR_MV_RELU2, nullptr)) == QML_TENSOR_E_ARG &&
        ((r = mv(d, up, x, E, S, d->act, d->ff, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK ||
         (r = ergo_relu2(d->act, d->ff, S, F, d->st)) != QML_TENSOR_OK))
        return r;
    if (r != QML_TENSOR_OK)
        return r;
    return mv(d, down, d->act, d->ff, S, out, E, QML_TENSOR_MV_STORE, nullptr);
}

//------------------------------------------------------------
//Func : peer_open
//--expert-peer (m.expert_peer, with the expert cache): the board, the other GPU's stream and the two events
//  in: d — runner (its device current)
// out: false when they cannot be made (true when off)
//------------------------------------------------------------
bool peer_open(qml_runner * d)
{
    if (!d->m.expert_peer || d->xc.empty() || d->cpu_job_d)
        return true;
    int dev = 0;
    const int pd = QML_CAST(int, d->m.expert_peer) - 1;
    if (cudaGetDevice(&dev) != cudaSuccess || pd == dev || cudaMalloc(&d->peer_board, QML_TENSOR_MOE_PEER_WORDS * 4) != cudaSuccess ||
        cudaMemset(d->peer_board, 0, QML_TENSOR_MOE_PEER_WORDS * 4) != cudaSuccess || cudaEventCreateWithFlags(&d->peer_fork, cudaEventDisableTiming) != cudaSuccess)
        return false;
    bool ok = cudaSetDevice(pd) == cudaSuccess && cudaStreamCreateWithFlags(&d->peer_st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&d->peer_join, cudaEventDisableTiming) == cudaSuccess;
    cudaSetDevice(dev);
    d->peer_dev = pd;
    if (ok)
        qml_log(QML_LOG_INFO, "runner", "--expert-peer: GPU %d copies half of GPU %d's expert cache copies over its own PCIe", pd, dev);
    return ok && cudaDeviceSynchronize() == cudaSuccess;
}

//------------------------------------------------------------
//Func : copy_open
//the stream and events of qml_tensor_moe_decode_split for the expert cache (not with the RAM tier or the CPU experts: their
//calls run on one stream)
//  in: d — runner (its device current)
// out: false when they cannot be made (true when not needed)
//------------------------------------------------------------
bool copy_open(qml_runner * d)
{
    if (d->xc.empty() || d->cpu_job_d || d->xc_spare)
        return true;
    return cudaStreamCreateWithFlags(&d->cp_st, cudaStreamNonBlocking) == cudaSuccess &&
           cudaEventCreateWithFlags(&d->cp_fork, cudaEventDisableTiming) == cudaSuccess &&
           cudaEventCreateWithFlags(&d->cp_join, cudaEventDisableTiming) == cudaSuccess;
}

//------------------------------------------------------------
//Func : moe_dec
//one decode-kernel call: with the copy stream (copy_open) the cache's copies beside the cached experts' pairs
//(qml_tensor_moe_decode_split), else qml_tensor_moe_decode
//  in: d; e
// out: status
//------------------------------------------------------------
qml_tensor_status_t moe_dec(qml_runner * d, const qml_tensor_moe_dec_t & e)
{
    qml_tensor_moe_dec_t c = e;
    c.down_pipe_sms = d->pipe_sms;                                   // the device's value (down_pipe_k)
    return d->cp_st && c.cache_slot ? qml_tensor_moe_decode_split(&c, d->st, d->cp_st, d->cp_fork, d->cp_join) : qml_tensor_moe_decode(&c, d->st);
}

//------------------------------------------------------------
//Func : moe_run
//qml_tensor_moe_decode of a decode step (moe_dec); with --expert-peer and the cache the other GPU's half of the copies beside it
//(its stream joined to the step after the event before the call, the step going on after its copies: one graph branch)
//  in: d; e — the call (peer_board set here)
// out: status
//------------------------------------------------------------
qml_tensor_status_t moe_run(qml_runner * d, qml_tensor_moe_dec_t & e)
{
    if (!d->peer_board || !e.cache_slot || e.cpu_job)
        return moe_dec(d, e);
    e.peer_board = d->peer_board;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaEventRecord(d->peer_fork, d->st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_status_t r = moe_dec(d, e);
    if (r != QML_TENSOR_OK)
        return r;
    if (cudaSetDevice(d->peer_dev) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    if (cudaStreamWaitEvent(d->peer_st, d->peer_fork, 0) != cudaSuccess)
        r = QML_TENSOR_E_CUDA;
    if (r == QML_TENSOR_OK)
        r = qml_tensor_moe_peer_copy(&e, d->peer_st);
    if (r == QML_TENSOR_OK && cudaEventRecord(d->peer_join, d->peer_st) != cudaSuccess)
        r = QML_TENSOR_E_CUDA;
    cudaSetDevice(dev);
    if (r == QML_TENSOR_OK && cudaStreamWaitEvent(d->st, d->peer_join, 0) != cudaSuccess)
        r = QML_TENSOR_E_CUDA;
    return r;
}

//------------------------------------------------------------
//Func : ergo_moe
//the routed experts of Amazon Ergo rows by the decode kernel: sum = 0, then sum += each selected expert's ReLU^2 output
//RMS-normed by its own weight (exp_out_norm), times its routing weight (sigmoid scores renormalized, times w_scale; the
//selection with exp_probs_b); the router from x itself (norm_w NULL: x normed already)
//  in: d; y; l; x — [S][E] normed rows; S (<= QML_TENSOR_MV_MAX_S); sum (out) — [S][E]; ws, ws_bytes; em_min_s
// out: status
//------------------------------------------------------------
qml_tensor_status_t ergo_moe(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, const float * x, uint32_t S, float * sum, void * ws, size_t ws_bytes,
                         uint32_t em_min_s)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    if (cudaMemsetAsync(sum, 0, QML_CAST(size_t, S) * E * 4, d->st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_moe_dec_t e{};
    e.E = E, e.F = y.up_exps.ne1, e.n_expert = m.n_expert, e.top_k = m.top_k, e.S = S, e.gating = m.gating, e.norm_topk = m.norm_topk;
    e.w_scale = m.w_scale, e.router = QML_PTR_CAST(const float *, y.gate_inp.data);
    e.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
    e.gate_type = y.up_exps.type, e.up_type = y.up_exps.type, e.down_type = y.down_exps.type;
    e.gate = y.up_exps.data, e.gate_nb1 = y.up_exps.nb1, e.gate_nb2 = y.up_exps.nb2;   // act 4: no gate rows (never read)
    e.up = y.up_exps.data, e.up_nb1 = y.up_exps.nb1, e.up_nb2 = y.up_exps.nb2;
    e.down = y.down_exps.data, e.down_nb1 = y.down_exps.nb1, e.down_nb2 = y.down_exps.nb2;
    e.x = x, e.x_rs = E, e.h = sum, e.h_rs = E, e.ws = ws, e.ws_bytes = ws_bytes, e.norm_w = nullptr, e.norm_eps = m.eps;
    e.em_min_s = em_min_s, e.act = 4, e.logits = nullptr;
    e.exp_out_norm = QML_PTR_CAST(const float *, y.exp_out_norm.data);
    e.n_expert_groups = m.n_expert_groups, e.n_group_used = m.n_group_used;
    xcache_set(d, l, e);
    return moe_run(d, e);
}

//------------------------------------------------------------
//Func : ergo_ffn
//a decode step's Amazon Ergo FFN (qml_runner_model_t.ergo): the ffn_norm rows; the dense first layer's MLP, or the shared
//expert normed by ffn_post_norm_1 plus the routed experts (ergo_moe); the sum normed by ffn_post_norm (sigmoid(w) folded in),
//h = h * res_ffn + it (the residual blend, res_ffn = sqrt(1 - sigmoid(w)^2))
//  in: d; y; l; S
// out: status
//------------------------------------------------------------
qml_tensor_status_t ergo_ffn(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, uint32_t S)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    float * xn = d->g4_x, * ys = d->g4_y;
    qml_tensor_status_t r;
    const bool xn_done = d->ergo_xn;                                   // the attention's blend wrote it (qml_tensor_norm_blend)
    d->ergo_xn = false;
    if (!xn_done && (r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.ffn_norm.data), m.eps, xn, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    const bool sh = has(y.up_exps);                                    // the shared expert's output in x (normed by ffn_post_norm_1)
    if (!sh)
        r = ergo_mlp(d, y.w_up, y.w_down, xn, S, ys);
    else if ((r = ergo_mlp(d, y.sh_up, y.sh_down, xn, S, d->x)) == QML_TENSOR_OK)
        r = ergo_moe(d, y, l, xn, S, ys, d->moe_ws, d->moe_ws_bytes, m.moe_em_min_s);
    if (r != QML_TENSOR_OK)
        return r;
    // the shared expert's norm and sum, the norm and the blend in one launch (qml_tensor_norm_blend: the same bits as the calls
    // below; ergo_moe does not read x, so its norm may follow it)
    r = qml_tensor_norm_blend(ys, E, QML_PTR_CAST(const float *, y.ffn_post_norm.data), d->h, E, QML_PTR_CAST(const float *, y.res_ffn.data), S, E, m.eps,
                              nullptr, nullptr, 0, sh ? d->x : nullptr, E, QML_PTR_CAST(const float *, y.ffn_post_norm_1.data), d->st);
    if (r != QML_TENSOR_E_ARG)
        return r;
    if (sh && ((r = qml_tensor_rmsnorm(d->x, E, S, E, QML_PTR_CAST(const float *, y.ffn_post_norm_1.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
               (r = ew_add(ys, E, d->x, E, S, E, d->st)) != QML_TENSOR_OK))
        return r;
    if ((r = qml_tensor_rmsnorm(ys, E, S, E, QML_PTR_CAST(const float *, y.ffn_post_norm.data), m.eps, ys, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = ergo_scale(d->h, y.res_ffn, S, E, d->st)) != QML_TENSOR_OK)
        return r;
    return ew_add(d->h, E, ys, E, S, E, d->st);
}

//------------------------------------------------------------
//Func : end_of
//the layer after this runner's last (qml_runner_model_t.layer_end, 0 = n_layer)
//  in: m
// out: layer index
//------------------------------------------------------------
uint32_t end_of(const qml_runner_model_t & m)
{
    return m.layer_end ? m.layer_end : m.n_layer;
}

//------------------------------------------------------------
//Func : hand_row
//qml_serve --gpus: the fp32 values of a row handed from one GPU to the next: the hidden row, or every stream of it (Mistral
//5's wide residual, the multi-stream residual)
//  in: m
// out: values
//------------------------------------------------------------
size_t hand_row(const qml_runner_model_t & m)
{
    return QML_CAST(size_t, m.n_embd) * (m.wide_n ? m.wide_n : m.mhc_n ? m.mhc_n : 1);
}

//------------------------------------------------------------
//Func : hand_copy
//qml_serve --gpus: this runner's input rows from the GPU before (qml_runner_hand_in) into dst on d->st, after their event
//  in: d; dst — rows of hand_row values; rows; bf — 1: the values are bf16 (a prefill pass's streams, hc_bf)
// out: status
//------------------------------------------------------------
qml_tensor_status_t hand_copy(qml_runner * d, float * dst, uint32_t rows, bool bf = false)
{
    int dev = 0;
    if (!d->in_h || cudaGetDevice(&dev) != cudaSuccess || (d->in_ev && cudaStreamWaitEvent(d->st, d->in_ev, 0) != cudaSuccess) ||
        cudaMemcpyPeerAsync(dst, dev, d->in_h, d->in_h_dev, QML_CAST(size_t, rows) * hand_row(d->m) * (bf ? 2 : 4), d->st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Type : step_t — the decode step's state an attention body reads and writes (record / layer_at): the step's tables,
//the status, the pending adds, and the layer's site and plan choices
//------------------------------------------------------------
struct step_t
{
    qml_runner *                      d = nullptr;
    uint32_t                          S = 0, V = 0, rows = 0, st_rows = 0;
    std::vector<qml_tensor_seq_t> &   rseq;
    const uint32_t *                  rr = nullptr;
    const int32_t *                   tok = nullptr, * rope = nullptr;
    const uint32_t *                  attn = nullptr;
    qml_tensor_status_t &             r;
    bool &                            pend;
    const qml_runner_layer_t *&       post_y;
    std::function<qml_tensor_status_t(const float *, void *)> post_flush;
    // the layer's (set by layer_at before the call)
    bool *                            ffn_in_o = nullptr;
    qml_tensor_mhc_t *                site = nullptr;
    bool                              rec_plan = false, att_plan = false, dec_plan = false, fold = false;
    // the FFN's (set by layer_at before the FFN call)
    const void *                      lg_bf = nullptr;              // is_plan_lg: the layer's bf16 router rows
    bool                              shx = false, fmix = false;    // a shared expert; the FFN site's mix in the experts' sum
    bool *                            shb = nullptr;                // the shared expert on the second stream (BF16 expert block)
    // the mix's (set by layer_at before the mix calls)
    const void **                     lg_bf_at = nullptr;           // the layer's lg_bf, which the FFN site sets
    uint32_t *                        n_mr = nullptr;               // FFN sites of the step that mixed inside their route
    bool                              madd = false;                 // the experts' sum and the shared expert's output added by the mix
};

//------------------------------------------------------------
//Type : pass_t — the prefill pass's state an attention body reads and writes (pf_record / pf_layer): the pass's rows and
//sequences, the status, and the layer's norm choices
//------------------------------------------------------------
struct pass_t
{
    qml_runner *                                     d = nullptr;
    uint32_t                                         T = 0, n_seqs = 0, st_rows = 0;
    const qml_tensor_seq_pos_t *                     seqs = nullptr;
    const std::vector<qml_tensor_seq_pos_t> *        causal = nullptr;
    const std::vector<qml_tensor_seq_pos_t> &        full;
    std::vector<qml_tensor_seq_t> &                  rseq;
    std::vector<qml_tensor_seq_pos_t> &              gseq;
    const std::vector<qml_tensor_seq_pos_t> &        short_seqs, & short_c, & long_seqs, & long_c;   // pf_attn_split's lists
    bool                                             sdpa_long = false, sdpa_long_c = false;
    const int32_t *                                  tok = nullptr, * rope = nullptr;
    qml_tensor_status_t &                            r;
    const int32_t *                                  hw = nullptr;   // image rows' h / w positions (M-RoPE), or none
    // the layer's (set by pf_layer before the call)
    bool                                             x_bf = false, post_ffn_norm = false;
    // the FFN's: the pass's choices (set once) and the layer's (set by pf_layer before the FFN call)
    bool                                             block_exps = false, dmoe = false, route_gemm = false, block_moe = false;
    bool *                                           pend = nullptr;           // pf_t not yet added to pf_h
    const qml_runner_layer_t **                      pf_post = nullptr;        // a post norm left to the next layer's start
    uint32_t                                         ds_max = 0;
    const float *                                    fx = nullptr;             // the FFN's input rows (pf_x, or pf_h without the norm)
    bool                                             ffn_bf = false, ex_bf = false, xb_on = false, short_block = false;
    // the mix's: the pass's (set once) and the layer's (set by pf_layer before the mix calls)
    qml_tensor_mhc_t *                               site = nullptr;
    std::function<qml_tensor_status_t(uint32_t)>     close_site;               // the site of layer k closed (pf_record's)
    bool                                             x_by_site = false, fx_h = false;
    bool *                                           xb_by_site = nullptr;
};

//------------------------------------------------------------
//Type : qml_runner_attn_ops_t — the ops of an attention kind
//------------------------------------------------------------
struct qml_runner_attn_ops_t
{
    qml_tensor_status_t (*step)(step_t & c, uint32_t l);   // the decode step's attention of layer l
    qml_tensor_status_t (*pass)(pass_t & c, uint32_t l);   // the prefill pass's attention of layer l
};

//------------------------------------------------------------
//Func : attn_gdn_step
//the decode step's gated delta net of layer l (qml_runner_attn_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_gdn_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S, V = c.V, rows = c.rows;
    [[maybe_unused]] const uint32_t Sv = m.rec.S, DI = m.rec.Hv * Sv, CH = DI + 2 * m.rec.Hk * Sv;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    [[maybe_unused]] const uint32_t * rr = c.rr;
    [[maybe_unused]] const int32_t * tok = c.tok, * rope = c.rope;
    [[maybe_unused]] const uint32_t * attn = c.attn;
    [[maybe_unused]] const uint32_t st_rows = c.st_rows;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] bool & pend = c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& post_y = c.post_y;
    [[maybe_unused]] const std::function<qml_tensor_status_t(const float *, void *)> & post_flush = c.post_flush;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & ffn_in_o = *c.ffn_in_o;
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const bool rec_plan = c.rec_plan, att_plan = c.att_plan, dec_plan = c.dec_plan, fold = c.fold;
            // gated delta net (llama.cpp qwen35 build_layer_attn_linear): the norm and int8 codes once, the four projections,
            // the causal conv with the slot's history and SiLU, L2-normed Q / K, the gates, the delta net from the slot's
            // state, the gated RMS norm, the output projection added to h
            const float * xn = d->h;
            const bool out_plan = rec_plan && y.ssm_out.type == QML_TENSOR_T_BF16 && y.ssm_out.ne0 == DI && y.ssm_out.ne1 == E &&
                                  y.ssm_out.nb1 == QML_CAST(uint64_t, DI) * 2 && DI % 8 == 0 && QML_PTR_CAST(uintptr_t, y.ssm_out.data) % 16 == 0;
            // int8 codes of the input only when a projection that reads them is quantized
            const bool q8 = quantized(y.ssm_qkv) || quantized(y.ssm_z) || quantized(y.ssm_alpha) || quantized(y.ssm_beta) ||
                            (has(y.ssm_write) && quantized(y.ssm_write)) || (has(y.ssm_decay_a) && quantized(y.ssm_decay_a));
            if (q8 && (r = quant(d, d->h, E, S, E, &y.attn_norm)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            const bool z_plan = rec_plan && is_plan_z(d, y, S);
            bool ab2 = false;                                 // alpha and beta ran on the second stream (rec_plan)
            bool z_set = false;                               // the output gate's product ran in Q | K | V's launch (rec_plan)
            const bool bf3 = !q8 && m.dec_bf16_mma && y.ssm_qkv.type == QML_TENSOR_T_BF16 && has(y.ssm_alpha) && has(y.ssm_beta) &&
                             y.ssm_alpha.type == QML_TENSOR_T_BF16 && y.ssm_beta.type == QML_TENSOR_T_BF16;
            if (m.rec.decay_rank)
            {
                // a decay per key channel (Raon-1 RDA): Q | K | V, the output gate, the write gate and beta ([write | beta]
                // rows), then the decay's input through its two projections (the second from fp32 rows of its own)
                if ((r = mvq(d, y.ssm_qkv, xn, E, S, d->r_qkv, CH, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                    (r = mvq(d, y.ssm_z, xn, E, S, d->r_z, DI, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                    (r = mvq(d, y.ssm_write, xn, E, S, d->r_ab, 2 * m.rec.Hv, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                    (r = mvq(d, y.ssm_beta, xn, E, S, d->r_ab + m.rec.Hv, 2 * m.rec.Hv, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                    (r = mvq(d, y.ssm_decay_a, xn, E, S, d->mb.dec, m.rec.decay_rank, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                    (quantized(y.ssm_decay_b) && (r = quant(d, d->mb.dec, m.rec.decay_rank, S, m.rec.decay_rank, nullptr)) != QML_TENSOR_OK) ||
                    (r = mvq(d, y.ssm_decay_b, d->mb.dec, m.rec.decay_rank, S, d->mb.gch, QML_CAST(uint64_t, m.rec.Hv) * Sv, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
                    return d->rec_line = __LINE__, r;
            }
            else
            {
            if (bf3)
            {
                // BF16: Q | K | V, alpha and beta in one launch on bf16 tensor cores (each part the bits of its own call)
                const qml_runner_w_t * ws[3] = { &y.ssm_qkv, &y.ssm_alpha, &y.ssm_beta };
                float * outs[3] = { d->r_qkv, d->r_ab, d->r_ab + m.rec.Hv };
                const uint64_t rs[3] = { CH, 2ull * m.rec.Hv, 2ull * m.rec.Hv };
                qml_tensor_mv_t p[3];
                for (int j = 0; j < 3; j++)
                {
                    p[j] = {};
                    p[j].w_type = QML_TENSOR_T_BF16, p[j].w = ws[j]->data, p[j].nb1 = ws[j]->nb1, p[j].n_out = ws[j]->ne1, p[j].K = ws[j]->ne0, p[j].S = S;
                    p[j].x = xn, p[j].x_rs = E, p[j].out = outs[j], p[j].out_rs = rs[j], p[j].op = QML_TENSOR_MV_STORE, p[j].mma_min_s = 1;
                    p[j].norm_w = has(y.attn_norm) ? QML_PTR_CAST(const float *, y.attn_norm.data) : nullptr, p[j].norm_eps = m.eps;
                }
                if (rec_plan)
                {
                    // Q | K | V on the plan from h as bf16 (the site wrote it); alpha and beta (few rows) in one launch on the
                    // second stream beside it, joined before the gates read them (ev_ab)
                    ab2 = d->st2 && d->ev_ab && cudaEventRecord(d->ev_fork, d->st) == cudaSuccess && cudaStreamWaitEvent(d->st2, d->ev_fork, 0) == cudaSuccess;
                    const auto ab_of = [&]() -> qml_tensor_status_t
                    {
                        if (!ab2 || S <= k_st2_plan_rows || !d->dec_dense2 || l >= d->dec_ab.size() || !d->dec_ab[l])
                            return mv3(p + 1, 2, ab2 ? d->st2 : d->st);
                        const qml_runner_w_t w{ QML_TENSOR_T_BF16, d->dec_ab[l], QML_CAST(uint64_t, E) * 2, 0, E, 2 * m.rec.Hv, 1 };
                        cudaStream_t keep = d->st;
                        d->st = d->st2;
                        const qml_tensor_status_t g = dec_mm(d, w, d->x, E, S, d->r_ab, 2 * m.rec.Hv);
                        d->st = keep;
                        return g;
                    };
                    if ((r = ab_of()) != QML_TENSOR_OK || (ab2 && cudaEventRecord(d->ev_ab, d->st2) != cudaSuccess) ||
                        (r = !z_plan && dev_dense_set_takes(d, y.ssm_qkv, y.ssm_z, d->x, E, S, d->r_qkv, QML_CAST(uint32_t, CH), d->r_z, DI) && (z_set = true)
                                 // Q | K | V and the output gate in one launch of the device kind (B200 Qwen4, 32 rows: the gate's
                                 // product on the second stream ran beside the recurrence and slowed it, 26.2 -> 20.4 us)
                                 ? dec_mm_set(d, std::array<const qml_runner_w_t *, 2>{ &y.ssm_qkv, &y.ssm_z }.data(), d->x, E, S,
                                              std::array<float *, 2>{ d->r_qkv, d->r_z }.data(),
                                              std::array<uint32_t, 2>{ QML_CAST(uint32_t, CH), QML_CAST(uint32_t, DI) }.data(), 2)
                                 : dec_mm(d, y.ssm_qkv, d->x, E, S, d->r_qkv, QML_CAST(uint32_t, CH))) != QML_TENSOR_OK)
                        return d->rec_line = __LINE__, r != QML_TENSOR_OK ? r : QML_TENSOR_E_CUDA;
                }
                else if ((r = mv3(p, 3, d->st)) != QML_TENSOR_OK)
                    return d->rec_line = __LINE__, r;
            }
            else if (quantized(y.ssm_qkv) && quantized(y.ssm_alpha) && quantized(y.ssm_beta))
            {
                // Q | K | V, alpha and beta in one launch (the gates' 48-row products alone used a few blocks each)
                const qml_runner_w_t * ws[3] = { &y.ssm_qkv, &y.ssm_alpha, &y.ssm_beta };
                float * outs[3] = { d->r_qkv, d->r_ab, d->r_ab + m.rec.Hv };
                const uint64_t rs[3] = { CH, 2ull * m.rec.Hv, 2ull * m.rec.Hv };
                qml_tensor_mv_t p[3];
                for (int j = 0; j < 3; j++)
                {
                    p[j] = {};
                    p[j].w_type = ws[j]->type, p[j].w = ws[j]->data, p[j].nb1 = ws[j]->nb1, p[j].n_out = ws[j]->ne1, p[j].K = ws[j]->ne0, p[j].S = S;
                    p[j].out = outs[j], p[j].out_rs = rs[j], p[j].op = QML_TENSOR_MV_STORE;
                    p[j].xq = d->xq, p[j].xd = d->xd, p[j].xs = d->xs, p[j].mma_min_s = m.mv_mma_min_s, p[j].mma_order = m.mv_mma_order;
                }
                if ((r = qml_tensor_matvec3(p, 3, d->st)) != QML_TENSOR_OK)
                    return d->rec_line = __LINE__, r;
            }
            else if ((r = mvq(d, y.ssm_qkv, xn, E, S, d->r_qkv, CH, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                     (r = mvq(d, y.ssm_alpha, xn, E, S, d->r_ab, 2 * m.rec.Hv, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
                     (r = mvq(d, y.ssm_beta, xn, E, S, d->r_ab + m.rec.Hv, 2 * m.rec.Hv, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            // the output gate's product on the second stream (it reads the same int8 codes, which nothing below overwrites
            // before the join), joined before the gated norm: ggml's graph ran such products side by side (H200
            // Qwen3.5-27B: 2.9 ms of kernels per step overlapped)
            if (!z_set)
            {
                // (z_plan: on the plan, on the step's stream; z_dev: the device kind's dense kernel from h as bf16, on the second
                // stream)
                const bool z_dev = rec_plan && !z_plan && dev_dense_takes(d, y.ssm_z, d->x, E, S, d->r_z, DI, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE);
                const bool br = !z_plan && d->st2 && cudaEventRecord(d->ev_fork, d->st) == cudaSuccess &&
                                cudaStreamWaitEvent(d->st2, d->ev_fork, 0) == cudaSuccess;
                cudaStream_t keep = d->st;
                if (br)
                    d->st = d->st2;
                r = z_plan || z_dev ? dec_mm(d, y.ssm_z, d->x, E, S, d->r_z, DI)
                                    : mvq(d, y.ssm_z, xn, E, S, d->r_z, DI, QML_TENSOR_MV_STORE, &y.attn_norm);
                d->st = keep;
                if (r != QML_TENSOR_OK || (br && cudaEventRecord(d->ev_join, d->st2) != cudaSuccess))
                    return d->rec_line = __LINE__, r != QML_TENSOR_OK ? r : QML_TENSOR_E_CUDA;
            }
            }
            // sequences of several rows (a drafter's check, qml_runner_model_t.rs_rows): the state after each row kept
            const uint32_t n_run = QML_CAST(uint32_t, rseq.size()), chain = !V && n_run < S ? 1u : 0u;
            const bool ch = m.rec.decay_rank != 0;
            qml_tensor_conv_t cv{};
            cv.ch = CH, cv.K = m.rec.K, cv.n_slots = st_rows, cv.n_all = S, cv.silu = 1, cv.x = d->r_qkv, cv.x_ts = CH;
            cv.w = QML_PTR_CAST(const float *, y.ssm_conv1d.data), cv.state_in = y.conv_state, cv.state_out = y.conv_state, cv.out = d->r_conv, cv.out_ts = CH;
            cv.slot_dev = rr, cv.slot_out_dev = rr + 1, cv.slot_dev_stride = 2;
            // Q and K L2-normed in the conv's kernel (heads of 128 channels, the same sums as qml_tensor_l2norm)
            const bool l2f = Sv == 128;
            if (l2f)
                cv.l2_heads = m.rec.Hk, cv.l2_eps = m.eps, cv.l2_q = d->r_q, cv.l2_k = d->r_k;
            if (V)
            {
                // the token row then the draft row V rows on in one call: the history after the token at the row read
                cv.state_mid = y.conv_state, cv.tok_next = V, cv.slot_mid_dev = rr + 2 * QML_CAST(size_t, V);   // the draft rows' read rows
                if ((r = qml_tensor_conv(&cv, rseq.data(), V, d->st)) != QML_TENSOR_OK)
                    return d->rec_line = __LINE__, r;
            }
            cv.chain = chain;
            if ((!V && (r = qml_tensor_conv(&cv, rseq.data(), n_run, d->st)) != QML_TENSOR_OK) ||
                (!l2f && (r = qml_tensor_l2norm(d->r_conv, CH, S, m.rec.Hk, Sv, m.eps, d->r_q, d->st)) != QML_TENSOR_OK) ||
                (!l2f && (r = qml_tensor_l2norm(d->r_conv + QML_CAST(size_t, m.rec.Hk) * Sv, CH, S, m.rec.Hk, Sv, m.eps, d->r_k, d->st)) != QML_TENSOR_OK) ||
                (ab2 && cudaStreamWaitEvent(d->st, d->ev_ab, 0) != cudaSuccess && (r = QML_TENSOR_E_CUDA) != QML_TENSOR_OK) ||
                (r = qml_tensor_gdn_gates(ch ? d->mb.gch : d->r_ab, d->r_ab + m.rec.Hv, 2 * m.rec.Hv, QML_PTR_CAST(const float *, y.ssm_dt_b.data),
                                      QML_PTR_CAST(const float *, y.ssm_a.data), S, m.rec.Hv, ch ? Sv : 0u, m.rec.floor, ch ? d->r_ab : nullptr,
                                      ch ? d->mb.gch : d->r_g, d->r_b, ch ? d->mb.vs : nullptr, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            qml_tensor_gdn_t g{};
            g.Hk = m.rec.Hk, g.Hv = m.rec.Hv, g.Sk = g.Sv = Sv, g.head_map = m.rec.head_map, g.n_slots = st_rows, g.n_all = S;
            g.q = d->r_q, g.q_ts = QML_CAST(uint64_t, m.rec.Hk) * Sv, g.k = d->r_k, g.k_ts = QML_CAST(uint64_t, m.rec.Hk) * Sv;
            g.v = d->r_conv + QML_CAST(size_t, 2) * m.rec.Hk * Sv, g.v_ts = CH, g.g = d->r_g, g.beta = d->r_b;
            g.state_in = y.ssm_state, g.state_out = y.ssm_state, g.state_type = QML_TENSOR_T_BF16, g.out = d->r_o, g.slot_dev = rr, g.slot_out_dev = rr + 1;
            g.slot_dev_stride = 2;
            // the recurrence with whole columns a load (other bits; a sequence's own blocks, so none of another's: dec_fixed too)
            g.any_order = m.batch_invariant && !d->dec_fixed ? 0u : 1u;
            if (ch)
                g.g = d->mb.gch, g.g_ch = 1, g.v_scale = d->mb.vs;
            if (V)
            {
                g.state_mid = y.ssm_state, g.tok_next = V;           // as the conv: one call, the state after the token at the draft row's read row
                g.slot_mid_dev = rr + 2 * QML_CAST(size_t, V);
                if ((r = qml_tensor_gdn_recurrent(&g, rseq.data(), V, d->st)) != QML_TENSOR_OK)
                    return d->rec_line = __LINE__, r;
            }
            g.chain = chain;
            if ((!V && (r = qml_tensor_gdn_recurrent(&g, rseq.data(), n_run, d->st)) != QML_TENSOR_OK) ||
                (d->st2 && !ch && !z_plan && !z_set && cudaStreamWaitEvent(d->st, d->ev_join, 0) != cudaSuccess && (r = QML_TENSOR_E_CUDA) != QML_TENSOR_OK) ||
                (r = qml_tensor_gated_rmsnorm(d->r_o, d->r_z, S * m.rec.Hv, Sv, QML_PTR_CAST(const float *, y.ssm_norm.data), m.eps, ch || m.rec.gate_sigmoid ? 1 : 0, d->r_on,
                                              out_plan ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            // the output projection added to h; on the plan (rec_plan): from the normed rows as bf16, the GEMM adds to h
            if (out_plan ? (r = dec_mm(d, y.ssm_out, d->r_on, DI, S, d->h, E, QML_TENSOR_T_BF16, QML_TENSOR_MV_ADD)) != QML_TENSOR_OK
                         : (quantized(y.ssm_out) && (r = quant(d, d->r_on, DI, S, DI, nullptr)) != QML_TENSOR_OK) ||
                           (r = mvq(d, y.ssm_out, d->r_on, DI, S, d->h, E, QML_TENSOR_MV_ADD, nullptr)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : attn_mla_step
//the decode step's latent attention of layer l (qml_runner_attn_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_mla_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S, V = c.V, rows = c.rows;
    [[maybe_unused]] const uint32_t Sv = m.rec.S, DI = m.rec.Hv * Sv, CH = DI + 2 * m.rec.Hk * Sv;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    [[maybe_unused]] const uint32_t * rr = c.rr;
    [[maybe_unused]] const int32_t * tok = c.tok, * rope = c.rope;
    [[maybe_unused]] const uint32_t * attn = c.attn;
    [[maybe_unused]] const uint32_t st_rows = c.st_rows;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] bool & pend = c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& post_y = c.post_y;
    [[maybe_unused]] const std::function<qml_tensor_status_t(const float *, void *)> & post_flush = c.post_flush;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & ffn_in_o = *c.ffn_in_o;
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const bool rec_plan = c.rec_plan, att_plan = c.att_plan, dec_plan = c.dec_plan, fold = c.fold;
            if ((r = mla_dec(d, y, S, rope, attn, rows)) != QML_TENSOR_OK)
                return r;
    return QML_TENSOR_OK;
}

constexpr uint32_t k_idx_wat = 1024;       // Mistral 5's indexer: up to 8 query heads of 128 values, the heads' weights from here in a row

//------------------------------------------------------------
//Func : idx_pool_of
//  in: d; y — an attention layer with an indexer
// out: where its keys are (qml_tensor_idx_t)
//------------------------------------------------------------
qml_tensor_idx_t idx_pool_of(const qml_runner * d, const qml_runner_layer_t & y)
{
    const qml_runner_model_t & m = d->m;
    qml_tensor_idx_t p{};
    p.pool = m.pool, p.span = m.span, p.bpt = m.bpt, p.idx_off = y.idx_off, p.blk = m.blk, p.blk_per_slot = m.blk_per_slot;
    p.heads = y.idx_weights.ne1, p.dim = y.idx_k.ne1;
    return p;
}

//------------------------------------------------------------
//Func : idx_rows
//Mistral 5's indexer for R rows (docs/MODEL-MISTRAL5.md): every row's key into its token row, and with q the query heads and their
//weights. The rows' buffers of w that hold nothing while an attention runs: u, u2, xf
//  in: d; y; w; x — [R][E]: the attention norm's rows (w.xn may hold them); R; mm; tok — device [R][3]: slot, KV row; q — w.u2 = [R][E]: the query
//      heads, from value k_idx_wat on their weights (a context past m.idx_topk rows)
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t idx_rows(qml_runner * d, const qml_runner_layer_t & y, wide_rows_t & w, const float * x, uint32_t R,
                             const std::function<qml_tensor_status_t(const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t k, float * out, uint32_t out_ld)> & mm,
                             const int32_t * tok, bool q)
{
    constexpr float k_eps = 1e-6f;                                    // of both layer norms (the reference's nn.LayerNorm(eps=1e-6))
    const uint32_t E = d->m.n_embd;
    const qml_tensor_idx_t p = idx_pool_of(d, y);
    qml_tensor_status_t r;
    if ((r = mm(y.idx_k, x, E, E, w.xf, E)) != QML_TENSOR_OK ||
        (r = qml_tensor_idx_put(&p, w.xf, E, R, QML_PTR_CAST(const float *, y.idx_k_norm.data), QML_PTR_CAST(const float *, y.idx_k_norm_b.data), k_eps, tok, d->st)) !=
            QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (q && ((r = qml_tensor_add_layernorm(x, nullptr, nullptr, nullptr, R, E, QML_PTR_CAST(const float *, y.idx_in_norm.data),
                                            QML_PTR_CAST(const float *, y.idx_in_norm_b.data), k_eps, w.u, nullptr, d->st)) != QML_TENSOR_OK ||
              (r = mm(y.idx_q_b, w.u, E, E, w.u2, E)) != QML_TENSOR_OK || (r = mm(y.idx_weights, x, E, E, w.u2 + k_idx_wat, E)) != QML_TENSOR_OK))
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : idx_attn
//the attention of n query rows over the m.idx_topk KV rows their indexer scores highest (every row of a shorter context: the same
//bits as without a table)
//  in: d; y; w; row — the first row's place in idx_rows' buffers; at — the layer's call (its q, out and n_all the n rows'); n — at most
//      d->idx_cap; dev — device [n][2]: slot, last KV row; rows — KV rows the launch covers
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t idx_attn(qml_runner * d, const qml_runner_layer_t & y, const wide_rows_t & w, uint32_t row, qml_attention_t at, uint32_t n,
                             const uint32_t * dev, uint32_t rows)
{
    const qml_runner_model_t & m = d->m;
    const qml_tensor_idx_t p = idx_pool_of(d, y);
    const size_t at0 = QML_CAST(size_t, row) * m.n_embd;
    qml_tensor_status_t r;
    if (!d->idx_scores || n > d->idx_cap)
        return d->rec_line = __LINE__, QML_TENSOR_E_ARG;
    at.n_all = n, at.sel = d->idx_sel, at.n_sel = m.idx_topk;
    if ((r = qml_tensor_idx_score(&p, w.u2 + at0, m.n_embd, w.u2 + at0 + k_idx_wat, m.n_embd, n, dev, rows, d->idx_scores, m.max_rows, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_idx_topk(d->idx_scores, m.max_rows, n, dev, m.idx_topk, d->idx_sel, d->idx_dsel, d->st)) != QML_TENSOR_OK ||
        (r = qml_attention_run_dev(&at, n, d->idx_dsel, m.idx_topk, d->idx_ws, d->idx_ws_bytes, d->st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : e8_step_ok
//  in: m — model; y — layer
// out: true when qml_tensor_e8fp4_step takes the layer: every matrix SubFP4 but K and V in Q8_0, both post norms, no biases
//------------------------------------------------------------
bool e8_step_ok(const qml_runner_model_t & m, const qml_runner_layer_t & y)
{
    for (const qml_runner_w_t * w : { &y.wq, &y.wo, &y.w_gate, &y.w_up, &y.w_down })
        if (w->type != QML_TENSOR_T_E8FP4)
            return false;
    return y.wk.type == QML_TENSOR_T_Q8_0 && y.wv.type == QML_TENSOR_T_Q8_0 && y.wk.ne1 == y.wv.ne1 && y.wk.nb1 == y.wv.nb1 && has(y.attn_norm) &&
           has(y.attn_post_norm) && has(y.ffn_norm) && has(y.ffn_post_norm) && !has(y.bq) && !has(y.bk) && !has(y.bv) && !has(y.bo) &&
           !m.ffn_act && !has(y.res_attn) && !has(y.steer) && !has(y.ple_inp_gate);
}

//------------------------------------------------------------
//Func : e8_push
//  in: d; p — a SubFP4 product; S — the step's rows
// out: none (e8_wait)
//------------------------------------------------------------
void e8_push(qml_runner * d, qml_tensor_e8fp4_step_t p, uint32_t S)
{
    p.S = S, p.work = d->e8_work, p.work_rs = d->e8_work_rs;
    d->e8_wait.push_back(p);
}

//------------------------------------------------------------
//Func : e8_flush
//  in: d
// out: status; the SubFP4 products waiting (e8_wait) launched
//------------------------------------------------------------
qml_tensor_status_t e8_flush(qml_runner * d)
{
    const qml_tensor_status_t r = d->e8_wait.empty() ? QML_TENSOR_OK : qml_tensor_e8fp4_step(d->e8_wait.data(), QML_CAST(uint32_t, d->e8_wait.size()), d->st);
    d->e8_wait.clear();
    return r;
}

//------------------------------------------------------------
//Func : attn_std_step
//the decode step's attention of layer l (qml_runner_attn_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_std_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S, V = c.V, rows = c.rows;
    [[maybe_unused]] const uint32_t Sv = m.rec.S, DI = m.rec.Hv * Sv, CH = DI + 2 * m.rec.Hk * Sv;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    [[maybe_unused]] const uint32_t * rr = c.rr;
    [[maybe_unused]] const int32_t * tok = c.tok, * rope = c.rope;
    [[maybe_unused]] const uint32_t * attn = c.attn;
    [[maybe_unused]] const uint32_t st_rows = c.st_rows;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] bool & pend = c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& post_y = c.post_y;
    [[maybe_unused]] const std::function<qml_tensor_status_t(const float *, void *)> & post_flush = c.post_flush;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & ffn_in_o = *c.ffn_in_o;
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const bool rec_plan = c.rec_plan, att_plan = c.att_plan, dec_plan = c.dec_plan, fold = c.fold;
        // attention (the layer's own shape: Gemma 4's layer kinds); without a V projection V is the K projection (rk.v_is_k)
        // the attention norm and int8 codes once, then Q / K / V on them
        const ldims_t ad = dims_of(m, y);
        // a shared KV layer (no wk): Q only, the K / V an earlier layer wrote
        const bool kv = has(y.wk);
        const uint32_t HQD = ad.HQD, KVD = ad.KVD, QD = ad.QD, C = ad.C, nqkv = !kv ? 1 : has(y.wv) ? 3 : 2;
        // batch_invariant 0, more than dec_plan_rows rows, a layer without the packed Q | K | V copy (Gemma 4: a norm after the
        // attention, K = V on its global layers): the norm's rows as bf16 once, then Q, K and V each on the device kind's dense
        // kernel where it takes them (the matvec read the weights 16 rows a block: H200 Gemma 4 31B at 64 rows 143 us a call)
        auto bf_packed = [](const qml_runner_w_t & w) {
            return w.type == QML_TENSOR_T_BF16 && w.nb1 == QML_CAST(uint64_t, w.ne0) * 2 && w.ne0 % 8 == 0 && QML_PTR_CAST(uintptr_t, w.data) % 16 == 0;
        };
        const bool att_dense = !dec_plan && !att_plan && !pend && !m.batch_invariant && (is_cc9() || is_cc10()) && S > dec_plan_rows() && S <= 64 &&
                               has(y.attn_norm) && kv && !has(y.bq) && !has(y.bk) && !has(y.bv) && bf_packed(y.wq) && bf_packed(y.wk) &&
                               (!has(y.wv) || bf_packed(y.wv)) &&
                               dev_dense_takes(d, y.wq, d->x, E, S, d->c, C, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE) &&
                               dev_dense_takes(d, y.wk, d->x, E, S, d->c + QD, C, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE) &&
                               (!has(y.wv) || dev_dense_takes(d, y.wv, d->x, E, S, d->c + QD + KVD, C, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE));
        // the FFN output of the layer before (post_y): normed, added to h, scaled; with att_dense the attention norm of h in the same
        // launch, its bf16 rows into o (free until the attention writes it)
        const bool xn_o = post_y && att_dense && HQD >= E;
        if (post_y && (r = post_flush(xn_o ? QML_PTR_CAST(const float *, y.attn_norm.data) : nullptr, xn_o ? d->o : nullptr)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        // SubFP4 weights (e8_step_ok): the norm, Q | gate, K and V, in one launch (one row) with the products since the last layer's
        // attention
        const bool e8 = kv && has(y.wv) && !pend && e8_step_ok(m, y);
        if (e8)
        {
            qml_tensor_e8fp4_step_t p{};
            p.w = y.wq.data, p.n_out = y.wq.ne1, p.K = y.wq.ne0, p.nb1 = y.wq.nb1, p.x = d->h, p.eps = m.eps;
            p.norm_w = QML_PTR_CAST(const float *, y.attn_norm.data), p.out = d->c;
            if (l > m.layer_first && e8_step_ok(m, d->layers[l - 1]))
                p.ms_w = d->layers[l - 1].w_down.data, p.ms_K = d->layers[l - 1].w_down.ne0;
            p.q8[0] = y.wk.data, p.q8[1] = y.wv.data, p.q8_nb1 = y.wk.nb1, p.q8_rows = y.wk.ne1, p.q8_out[0] = d->c + QD, p.q8_out[1] = d->c + QD + KVD;
            p.x_rs = E, p.out_rs = C;
            e8_push(d, p, S);
            if ((r = e8_flush(d)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        // int8 codes of the normed rows for the quantized projections (none of them: the fp32 rows alone)
        else
        if ((quantized(y.wq) || (kv && quantized(y.wk)) || (has(y.wv) && quantized(y.wv))) && (r = quant(d, d->h, E, S, E, &y.attn_norm)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        if (e8)
            ;
        else if (quantized(y.wq) && (!kv || quantized(y.wk)) && (!has(y.wv) || quantized(y.wv)))
        {
            // Q, K and V in one launch (qml_tensor_matvec3: the same bits as three calls)
            const qml_runner_w_t * ws[3] = { &y.wq, &y.wk, &y.wv }, * bs[3] = { &y.bq, &y.bk, &y.bv };
            const uint64_t at[3] = { 0, QD, QML_CAST(uint64_t, QD) + KVD };
            qml_tensor_mv_t p[3];
            for (uint32_t j = 0; j < nqkv; j++)
            {
                p[j] = {};
                p[j].w_type = ws[j]->type, p[j].w = ws[j]->data, p[j].nb1 = ws[j]->nb1, p[j].n_out = ws[j]->ne1, p[j].K = ws[j]->ne0, p[j].S = S;
                p[j].bias = has(*bs[j]) ? QML_PTR_CAST(const float *, bs[j]->data) : nullptr, p[j].out = d->c + at[j], p[j].out_rs = C, p[j].op = QML_TENSOR_MV_STORE;
                p[j].xq = d->xq, p[j].xd = d->xd, p[j].xs = d->xs, p[j].mma_min_s = d->m.mv_mma_min_s, p[j].mma_order = d->m.mv_mma_order;
            }
            // every part the device kind's several-row kernel's (mv_kind_takes): one launch each, the same bits
            bool kind = true;
            for (uint32_t j = 0; j < nqkv; j++)
                kind = kind && mv_kind_takes(d, p[j]);
            for (uint32_t j = 0; j < nqkv && kind; j++)
                if ((r = d->dev->mvq_rows(&p[j], d->st)) != QML_TENSOR_OK)
                    return d->rec_line = __LINE__, r;
            if (!kind && (r = qml_tensor_matvec3(p, nqkv, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if (dec_plan)
        {
            // batch_invariant 0: Q, K and V as one weight on the plan, the norm apart (its rows written as the plan's bf16 rows)
            const qml_runner_w_t w{ QML_TENSOR_T_BF16, d->dec_qkv[l], QML_CAST(uint64_t, E) * 2, 0, E, y.wq.ne1 + y.wk.ne1 + y.wv.ne1, 1 };
            const float * nw = QML_PTR_CAST(const float *, y.attn_norm.data);
            if ((r = pend ? qml_tensor_add_rmsnorm(d->h, E, d->sm_sum, E, S, E, nw, m.eps, d->x, E, QML_TENSOR_T_BF16, d->st)
                          : qml_tensor_rmsnorm(d->h, E, S, E, nw, m.eps, d->x, E, QML_TENSOR_T_BF16, d->st)) != QML_TENSOR_OK ||
                (r = dec_mm(d, w, d->x, E, S, d->c, C)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            pend = false;
        }
        else if (att_dense)
        {
            const void * xa = xn_o ? QML_CAST(const void *, d->o) : QML_CAST(const void *, d->x);
            if ((!xn_o &&
                 (r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.attn_norm.data), m.eps, d->x, E, QML_TENSOR_T_BF16, d->st)) != QML_TENSOR_OK) ||
                (r = dec_mm_set(d, std::array<const qml_runner_w_t *, 3>{ &y.wq, &y.wk, &y.wv }.data(), xa, E, S,
                                std::array<float *, 3>{ d->c, d->c + QD, d->c + QD + KVD }.data(), std::array<uint32_t, 3>{ C, C, C }.data(),
                                has(y.wv) ? 3u : 2u)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if (att_plan)
        {
            // batch_invariant 0, no norm: Q, K and V as one weight on the plan from h as bf16 (the site wrote it)
            const qml_runner_w_t w{ QML_TENSOR_T_BF16, d->dec_qkv[l], QML_CAST(uint64_t, E) * 2, 0, E, y.wq.ne1 + y.wk.ne1 + y.wv.ne1, 1 };
            if ((r = dec_mm(d, w, d->x, E, S, d->c, C)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if (d->m.dec_bf16_mma && y.wq.type == QML_TENSOR_T_BF16 && (!kv || y.wk.type == QML_TENSOR_T_BF16) &&
                 (!has(y.wv) || y.wv.type == QML_TENSOR_T_BF16) && !has(y.bq) && !has(y.bk) && !has(y.bv))
        {
            // BF16 Q, K and V on tensor cores in one launch (qml_tensor_matvec3: the same bits as three calls)
            const qml_runner_w_t * ws[3] = { &y.wq, &y.wk, &y.wv };
            const uint64_t at[3] = { 0, QD, QML_CAST(uint64_t, QD) + KVD };
            qml_tensor_mv_t p[3];
            for (uint32_t j = 0; j < nqkv; j++)
            {
                p[j] = {};
                p[j].w_type = ws[j]->type, p[j].w = ws[j]->data, p[j].nb1 = ws[j]->nb1, p[j].n_out = ws[j]->ne1, p[j].K = ws[j]->ne0, p[j].S = S;
                p[j].x = d->h, p[j].x_rs = E, p[j].out = d->c + at[j], p[j].out_rs = C, p[j].op = QML_TENSOR_MV_STORE;
                p[j].norm_w = QML_PTR_CAST(const float *, y.attn_norm.data), p[j].norm_eps = m.eps, p[j].mma_min_s = 1;
            }
            if ((r = mv3(p, nqkv, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if (S == 1 && kv && !quantized(y.wq) && !quantized(y.wk) && (!has(y.wv) || !quantized(y.wv)) &&
                 (r = qkv_xr1(d, y, E, QD, KVD, C, nqkv)) != QML_TENSOR_E_ARG)
        {
            // one input row of F16 / BF16 weights: Q, K and V in one launch (qml_tensor_matvec3, the same bits as three calls)
            if (r != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if ((r = mvq(d, y.wq, d->h, E, S, d->c, C, QML_TENSOR_MV_STORE, &y.attn_norm, &y.bq)) != QML_TENSOR_OK ||
                 (kv && (r = mvq(d, y.wk, d->h, E, S, d->c + QD, C, QML_TENSOR_MV_STORE, &y.attn_norm, &y.bk)) != QML_TENSOR_OK) ||
                 (has(y.wv) && (r = mvq(d, y.wv, d->h, E, S, d->c + QD + KVD, C, QML_TENSOR_MV_STORE, &y.attn_norm, &y.bv)) != QML_TENSOR_OK))
            return d->rec_line = __LINE__, r;
        qml_tensor_rope_kv_t rk{};
        rk.c = d->c, rk.T = S, rk.hq = m.HQ, rk.hkv = kv ? ad.HKV : 0u, rk.d = ad.D, rk.n_rot = ad.n_rot, rk.neox = m.neox;
        rk.v_norm = m.v_norm, rk.v_is_k = has(y.wv) ? 0u : 1u;
        rk.theta_scale = y.theta_scale > 0.0f ? y.theta_scale : y.swa && m.theta_scale_swa > 0.0f ? m.theta_scale_swa : m.theta_scale;
        rk.freq_scale = y.swa && m.theta_scale_swa > 0.0f ? m.freq_scale_swa : m.freq_scale, rk.eps = m.eps;
        rk.q_norm = has(y.q_norm) ? QML_PTR_CAST(const float *, y.q_norm.data) : nullptr;
        rk.k_norm = has(y.k_norm) ? QML_PTR_CAST(const float *, y.k_norm.data) : nullptr, rk.freq_factors = y.rope_freqs, rk.tok = rope, rk.qh = d->qh;
        rk.q_norm_hw = has(y.q_norm_hw) ? QML_PTR_CAST(const float *, y.q_norm_hw.data) : nullptr;
        rk.k_norm_hw = has(y.k_norm_hw) ? QML_PTR_CAST(const float *, y.k_norm_hw.data) : nullptr;
        rk.pool = m.pool, rk.span = m.span, rk.bpt = m.bpt, rk.k_off = y.k_off, rk.v_off = y.v_off, rk.mscale = m.mscale, rk.kv_dtype = m.kv_dtype;
        rk.blk = m.blk, rk.blk_per_slot = m.blk_per_slot, rk.q_gate = m.q_gate, rk.gate = m.q_gate ? d->gate_h : nullptr;
        if (y.ring_k)                                                 // sliding-window ring: row = position mod ring
            rk.pool = y.ring_k, rk.v_pool = y.ring_v, rk.span = QML_CAST(uint64_t, m.ring) * y.ring_rb, rk.bpt = y.ring_rb, rk.k_off = rk.v_off = 0, rk.ring = m.ring,
            rk.blk = nullptr;
        if ((r = qml_tensor_rope_kv(&rk, d->st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        // Mistral 5's sparse attention: the rows' indexer keys (h is still the attention's input), past its row budget the scores too
        const bool sparse = m.idx_topk && rows > m.idx_topk;
        if (m.idx_topk &&
            ((r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.attn_norm.data), m.eps, d->wd.xn, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
             (r = idx_rows(d, y, d->wd, d->wd.xn, S,
                           [&](const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t, float * out, uint32_t out_ld) {
                               return mv(d, w, in, in_ld, S, out, out_ld, QML_TENSOR_MV_STORE, nullptr);
                           }, rope, sparse)) != QML_TENSOR_OK))
            return d->rec_line = __LINE__, r;
        qml_attention_t at{};
        at.HQ = m.HQ, at.HKV = ad.HKV, at.D = ad.D, at.n_all = S, at.n_slots = m.n_slots, at.scale = m.kq_scale, at.q = d->qh;
        at.pool = m.pool, at.pool_bytes = m.pool_bytes, at.span = m.span, at.bpt = m.bpt, at.k_off = y.k_off, at.v_off = y.v_off;
        // compute capability 10.x, a layer whose Q | K | V runs on the plan from h's bf16 copy (att_plan): the output projection
        // on the plan too, from the attention's bf16 rows into x (the bf16 copy of h there is used by then), then h += x
        // (B200 Qwen4-35B-A3B, 64 concurrent, ms a step with the matvec / the plan, crossed: 11.72 - 12.08 / 11.52 - 11.66)
        // (compute capability 9.x: where the device kind's dense kernel takes the product)
        const bool wo_plan = att_plan && d->dec_dense && y.wo.type == QML_TENSOR_T_BF16 && y.wo.ne1 == E && y.wo.ne0 == HQD &&
                             y.wo.nb1 == QML_CAST(uint64_t, HQD) * 2 && HQD % 8 == 0 && QML_PTR_CAST(uintptr_t, y.wo.data) % 16 == 0 && !has(y.bo) &&
                             !has(y.attn_post_norm) &&
                             (is_cc10() || dev_dense_takes(d, y.wo, d->o, HQD, S, d->h, E, QML_TENSOR_T_BF16, QML_TENSOR_MV_ADD));
        // a norm after the attention (Gemma 3 / 4), the same conditions as att_dense: the output projection on the device kind's
        // dense kernel from the attention's bf16 rows into x, then the norm and the add
        const bool wo_dense = !dec_plan && !wo_plan && !m.ergo && !m.mamba_p && has(y.attn_post_norm) && !m.batch_invariant && (is_cc9() || is_cc10()) && S > dec_plan_rows() &&
                              S <= 64 && y.wo.ne1 == E && y.wo.ne0 == HQD && bf_packed(y.wo) && !has(y.bo) &&
                              dev_dense_takes(d, y.wo, d->o, HQD, S, d->x, E, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE);
        // the FFN norm's rows from the attention's post norm launch (wo_dense): a dense FFN on the plan, no site, shared expert or
        // steering between
        const bool ffn_xo = wo_dense && !m.mhc_n && has(y.ffn_norm) && !has(y.gate_exps) && !has(y.ffn_pre_norm_2) && !(m.shared_expert && has(y.sh_up)) &&
                            HQD >= E && is_plan_ffn(d, y, S);
        at.out = d->o, at.out_f32 = dec_plan || wo_plan || wo_dense ? 0 : 1, at.blk = m.blk, at.blk_per_slot = m.blk_per_slot;   // the plan reads bf16 rows
        at.gate = m.q_gate ? d->gate_h : nullptr;
        // (dec_fixed: the split-wide kernel whatever the prefill's attention is, its splits at fixed positions: B200 Qwen4, one row,
        // swap_k 24.4 / swapw_k 16.2 us; the layer's products have other bits than a prefill pass's in any case)
        at.split_wide = y.ring_k || y.swa || has(y.sinks) ? 0u : d->dec_fixed ? 1u : m.attn_split_wide;
        at.sinks = has(y.sinks) ? QML_PTR_CAST(const float *, y.sinks.data) : nullptr, at.window = y.swa ? m.window : 0;
        if (y.ring_k)
            at.pool = y.ring_k, at.v_pool = y.ring_v, at.span = QML_CAST(uint64_t, m.ring) * y.ring_rb, at.bpt = y.ring_rb, at.k_off = at.v_off = 0,
            at.pool_bytes = at.span * m.n_slots, at.ring = m.ring, at.blk = nullptr;
        if (quantized(y.wo))
            at.out_q = d->xq, at.out_d = d->xd, at.out_s = d->xs;   // the output projection's int8 inputs
        // off mode, a step of more than k_dec_plan_rows rows, on compute capability 9.x a step of any size: the device kind's decode
        // kernel with sums in any order, where it takes the step (H200 Qwen4-35B-A3B, decode tok/s a request at 1 / 2 / 4 / 8 / 32
        // concurrent with it past 8 rows / at every size: 227.0 / 218.2 / 186.0 / 160.6 / 94.6 and 231.7 / 222.9 / 202.5 / 159.2 /
        // 94.6)
        at.any_order = !m.batch_invariant && (is_cc9() || S > dec_plan_rows()) ? 1u : 0u;
        // rows of codes and scales: the device kind's decode kernel at every step size (no other kernel reads them)
        const bool i8 = m.kv_dtype == QML_DTYPE_I8;
        if (i8)
            at.kv_dtype = m.kv_dtype, at.any_order = 1;
        if (sparse)
        {
            // the kernel of chosen rows gives no int8 codes: made from its rows
            at.out_q = nullptr, at.out_d = nullptr, at.out_s = nullptr;
            if ((r = idx_attn(d, y, d->wd, 0, at, S, attn, rows)) == QML_TENSOR_OK && quantized(y.wo))
                r = quant(d, d->o, HQD, S, HQD, nullptr);
        }
        else if (at.any_order && d->dev && d->dev->attn_dev_supported && d->dev->attn_dev && d->dev->attn_dev_supported(&at, S, rows))
            r = d->dev->attn_dev(&at, S, attn, rows, d->attn_ws, d->attn_ws_bytes, d->st);
        else
            r = i8 ? QML_TENSOR_E_ARG : qml_attention_run_dev(&at, S, attn, rows, d->attn_ws, d->attn_ws_bytes, d->st);
        if (r != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        if (dec_plan)
        {
            if ((r = dec_mm(d, y.wo, d->o, HQD, S, d->x, E)) == QML_TENSOR_OK && !fold)   // fold: added by the FFN norm
                r = ew_add(d->h, E, d->x, E, S, E, d->st);
        }
        else if (wo_plan)
            r = dec_mm(d, y.wo, d->o, HQD, S, d->h, E, QML_TENSOR_T_BF16, QML_TENSOR_MV_ADD);   // the GEMM adds to h
        else if (wo_dense)
        {
            // a dense FFN on the plan with nothing between (ffn_xo): the post norm, the add and the FFN norm in one launch, its
            // bf16 rows into o (the attention's rows are read by then; the same bits as the three launches)
            r = dec_mm(d, y.wo, d->o, HQD, S, d->x, E);
            if (r == QML_TENSOR_OK && ffn_xo)
                r = qml_tensor_post_add_rmsnorm(d->x, E, QML_PTR_CAST(const float *, y.attn_post_norm.data), d->h, E, nullptr, S, E,
                                            QML_PTR_CAST(const float *, y.ffn_norm.data), m.eps, d->o, E, QML_TENSOR_T_BF16, d->st);
            else if (r == QML_TENSOR_OK &&
                     (r = qml_tensor_rmsnorm(d->x, E, S, E, QML_PTR_CAST(const float *, y.attn_post_norm.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) == QML_TENSOR_OK)
                r = ew_add(d->h, E, d->x, E, S, E, d->st);
            ffn_in_o = r == QML_TENSOR_OK && ffn_xo;
        }
        else if (e8)
        {
            // the output projection, its post norm and the add to h
            qml_tensor_e8fp4_step_t p{};
            p.w = y.wo.data, p.n_out = y.wo.ne1, p.K = y.wo.ne0, p.nb1 = y.wo.nb1, p.x = d->o, p.eps = m.eps;
            p.h = d->h, p.post_w = QML_PTR_CAST(const float *, y.attn_post_norm.data), p.x_rs = HQD, p.h_rs = E;
            e8_push(d, p, S);
        }
        else if (!has(y.attn_post_norm))
            r = mvq(d, y.wo, d->o, HQD, S, d->h, E, QML_TENSOR_MV_ADD, nullptr, &y.bo);
        else if ((r = mvq(d, y.wo, d->o, HQD, S, d->x, E, QML_TENSOR_MV_STORE, nullptr, &y.bo)) == QML_TENSOR_OK &&   // Gemma 3: h += norm(out)
                 (!has(y.res_attn) ||                                  // Ergo: the norm, the blend and the FFN's input norm in one
                  (r = qml_tensor_norm_blend(d->x, E, QML_PTR_CAST(const float *, y.attn_post_norm.data), d->h, E, QML_PTR_CAST(const float *, y.res_attn.data),
                                             S, E, m.eps, QML_PTR_CAST(const float *, y.ffn_norm.data), d->g4_x, E, nullptr, 0, nullptr, d->st)) == QML_TENSOR_E_ARG))
        {
            d->ergo_xn = false;                                       // launch, else the calls before it (ergo_ffn norms h itself)
            if ((r = qml_tensor_rmsnorm(d->x, E, S, E, QML_PTR_CAST(const float *, y.attn_post_norm.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) == QML_TENSOR_OK &&
                (!has(y.res_attn) || (r = ergo_scale(d->h, y.res_attn, S, E, d->st)) == QML_TENSOR_OK))   // Ergo: the blend
                r = ew_add(d->h, E, d->x, E, S, E, d->st);
        }
        else if (r == QML_TENSOR_OK && has(y.res_attn))
            d->ergo_xn = d->g4_x != nullptr;                          // qml_tensor_norm_blend wrote g4_x
        if (r != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : attn_mamba2_step
//the decode step's Mamba2 layer of l (Nemotron-H; qml_runner_attn_ops): the attention norm and int8 codes once, the input
//projection's z, x B C and dt rows, the causal conv with the slot's history (its bias and SiLU in the scan), the scan from the
//slot's fp32 state, RMSNorm(y SiLU(z)) per group, the output projection added to h
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_mamba2_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, S = c.S, H = m.rec.Hv, G = m.rec.Hk, N = m.rec.S, P = m.mamba_p, DI = H * P, CH = DI + 2 * G * N;
    qml_tensor_status_t & r = c.r;
    if (c.V)
        return d->rec_line = __LINE__, QML_TENSOR_E_ARG;              // no draft rows (no MTP layer)
    if ((quantized(y.ssm_qkv) && (r = quant(d, d->h, E, S, E, &y.attn_norm)) != QML_TENSOR_OK) ||
        (r = mvq(d, y.ssm_qkv, d->h, E, S, d->r_qkv, CH, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
        (r = mvq(d, y.ssm_z, d->h, E, S, d->r_z, DI, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK ||
        (r = mvq(d, y.ssm_alpha, d->h, E, S, d->r_ab, H, QML_TENSOR_MV_STORE, &y.attn_norm)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    qml_tensor_conv_t cv{};
    cv.ch = CH, cv.K = m.rec.K, cv.n_slots = c.st_rows, cv.n_all = S, cv.silu = 0, cv.x = d->r_qkv, cv.x_ts = CH;
    cv.w = QML_PTR_CAST(const float *, y.ssm_conv1d.data), cv.state_in = y.conv_state, cv.state_out = y.conv_state, cv.out = d->r_conv, cv.out_ts = CH;
    cv.slot_dev = c.rr, cv.slot_out_dev = c.rr + 1, cv.slot_dev_stride = 2;
    qml_tensor_ssm_t sc{};
    sc.H = H, sc.P = P, sc.N = N, sc.G = G, sc.n_slots = c.st_rows, sc.n_all = S, sc.xbc = d->r_conv, sc.xbc_ts = CH;
    sc.conv_b = QML_PTR_CAST(const float *, y.ssm_conv1d_b.data), sc.dt = d->r_ab, sc.dt_ts = H;
    sc.dt_bias = QML_PTR_CAST(const float *, y.ssm_dt_b.data), sc.A = QML_PTR_CAST(const float *, y.ssm_a.data), sc.D = QML_PTR_CAST(const float *, y.ssm_d.data);
    sc.state_in = y.ssm_state, sc.state_out = y.ssm_state, sc.out = d->r_o, sc.out_ts = DI;
    sc.slot_dev = c.rr, sc.slot_out_dev = c.rr + 1, sc.slot_dev_stride = 2;
    if ((r = qml_tensor_conv(&cv, c.rseq.data(), S, d->st)) != QML_TENSOR_OK || (r = qml_tensor_ssm_scan(&sc, c.rseq.data(), S, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_ssm_norm(d->r_o, DI, d->r_z, DI, S, G, DI / G, QML_PTR_CAST(const float *, y.ssm_norm.data), m.eps, d->r_on, DI, QML_TENSOR_T_F32,
                                 d->st)) != QML_TENSOR_OK ||
        (quantized(y.ssm_out) && (r = quant(d, d->r_on, DI, S, DI, nullptr)) != QML_TENSOR_OK) ||
        (r = mvq(d, y.ssm_out, d->r_on, DI, S, d->h, E, QML_TENSOR_MV_ADD, nullptr)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

qml_tensor_status_t attn_mamba2_pass(pass_t & c, uint32_t l);
qml_tensor_status_t attn_gdn_pass(pass_t & c, uint32_t l);
qml_tensor_status_t attn_mla_pass(pass_t & c, uint32_t l);
qml_tensor_status_t attn_std_pass(pass_t & c, uint32_t l);
const qml_runner_attn_ops_t k_attn_std = { attn_std_step, attn_std_pass };
const qml_runner_attn_ops_t k_attn_mla = { attn_mla_step, attn_mla_pass };
const qml_runner_attn_ops_t k_attn_gdn = { attn_gdn_step, attn_gdn_pass };
const qml_runner_attn_ops_t k_attn_mamba2 = { attn_mamba2_step, attn_mamba2_pass };

//------------------------------------------------------------
//Func : qml_runner_attn_ops
//  in: kind — qml_runner_attn_kind_t
// out: the kind's ops (STD for an unknown kind: qml_runner_supported refuses those)
//------------------------------------------------------------
const qml_runner_attn_ops_t * qml_runner_attn_ops(uint8_t kind)
{
    return kind == QML_RUNNER_ATTN_MLA ? &k_attn_mla : kind == QML_RUNNER_ATTN_GDN ? &k_attn_gdn : kind == QML_RUNNER_ATTN_MAMBA2 ? &k_attn_mamba2 : &k_attn_std;
}

//------------------------------------------------------------
//Type : qml_runner_ffn_ops_t — the ops of an FFN kind
//------------------------------------------------------------
struct qml_runner_ffn_ops_t
{
    qml_tensor_status_t (*step)(step_t & c, uint32_t l);        // the decode step's FFN of layer l
    qml_tensor_status_t (*pass)(pass_t & c, uint32_t l);        // the prefill pass's FFN of layer l: the layer's end
};
qml_tensor_status_t ffn_dense_pass(pass_t & c, uint32_t l);
qml_tensor_status_t ffn_moe_pass(pass_t & c, uint32_t l);
qml_tensor_status_t ffn_g4_pass(pass_t & c, uint32_t l);
qml_tensor_status_t ffn_ergo_pass(pass_t & c, uint32_t l);

//------------------------------------------------------------
//Func : ffn_g4_step
//the decode step's Gemma 4 FFN (MLP and experts) of layer l (qml_runner_ffn_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_g4_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S, V = c.V, rows = c.rows;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] bool & pend = c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& post_y = c.post_y;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & ffn_in_o = *c.ffn_in_o;
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const void * lg_bf = c.lg_bf;
    [[maybe_unused]] const bool fold = c.fold, shx = c.shx, fmix = c.fmix;
    [[maybe_unused]] bool & shb = *c.shb;
            if ((r = g4_ffn(d, y, l, S)) != QML_TENSOR_OK)          // Gemma 4: dense FFN and experts
                return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_moe_step
//the decode step's experts of layer l (qml_runner_ffn_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_moe_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S, V = c.V, rows = c.rows;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] bool & pend = c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& post_y = c.post_y;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & ffn_in_o = *c.ffn_in_o;
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const void * lg_bf = c.lg_bf;
    [[maybe_unused]] const bool fold = c.fold, shx = c.shx, fmix = c.fmix;
    [[maybe_unused]] bool & shb = *c.shb;
        if (has(y.gate_exps) && d->sm_sum)
        {
            // BF16 experts on bf16 tensor cores (dec_bf16_mma): the FFN norm, the router and the short-pass expert block
            // (qml_tensor_moe_mma, the same bits for any number of rows), h += the block (fold: the attention output in d->x
            // added by the norm, the block's add left to the next norm when nothing else reads h before it)
            pend = fold && !has(y.ple_inp_gate) && !has(y.out_scale);
            const float * nw = QML_PTR_CAST(const float *, y.ffn_norm.data);
            const bool nrm = has(y.ffn_norm);                   // no FFN norm (gated multi-stream residual): h is the input
            const bool lg_gemm = (d->dec_fixed && lg_bf) || (!m.batch_invariant && d->pf_route && S > k_lg_gemm_rows && S <= k_rec_step_rows && y.gate_inp.type == QML_TENSOR_T_F32 && !has(y.gate_inp_b) &&
                                 !is_cc8());
            if ((nrm && (r = fold ? qml_tensor_add_rmsnorm(d->h, E, d->x, E, S, E, nw, m.eps, d->x, E, QML_TENSOR_T_F32, d->st)
                                  : qml_tensor_rmsnorm(d->h, E, S, E, nw, m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK) ||
                (r = fmix ? small_block(d, y, nrm ? d->x : d->h, E, S, d->sm_sum, E, &site, shx ? d->sh_o : nullptr, shb ? d->ev_join : nullptr, lg_gemm, lg_bf)
                          : small_block(d, y, nrm ? d->x : d->h, E, S, d->sm_sum, E, nullptr, nullptr, nullptr, lg_gemm, lg_bf)) != QML_TENSOR_OK ||
                (shb && !fmix && cudaStreamWaitEvent(d->st, d->ev_join, 0) != cudaSuccess && (r = QML_TENSOR_E_CUDA) != QML_TENSOR_OK) ||
                (!pend && !m.mhc_rank && (r = ew_add(d->h, E, d->sm_sum, E, S, E, d->st)) != QML_TENSOR_OK))   // gated: the mix adds it
                return d->rec_line = __LINE__, r;
        }
        else if (has(y.gate_exps) && d->small)
        {
            // F16 / BF16 experts: the FFN norm, the router, then only the selected experts' rows (qml_tensor_moe_f16), h += the block
            qml_tensor_route_t ro{};
            ro.x = d->x, ro.x_rs = E, ro.T = S, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = m.top_k;
            ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->sm_ids, ro.weights = d->sm_w, ro.logits = d->sm_lg;
            ro.router_b = has(y.gate_inp_b) ? QML_PTR_CAST(const float *, y.gate_inp_b.data) : nullptr, ro.gating = m.gating;
            ro.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
            ro.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
            ro.n_expert_groups = m.n_expert_groups, ro.n_group_used = m.n_group_used;
            qml_tensor_moe_f16_t f{};
            f.E = E, f.F = y.gate_exps.ne1, f.top_k = m.top_k, f.S = S, f.w_type = y.gate_exps.type;
            f.gate = y.gate_exps.data, f.gate_nb1 = y.gate_exps.nb1, f.gate_nb2 = y.gate_exps.nb2;
            f.up = y.up_exps.data, f.up_nb1 = y.up_exps.nb1, f.up_nb2 = y.up_exps.nb2;
            f.down = y.down_exps.data, f.down_nb1 = y.down_exps.nb1, f.down_nb2 = y.down_exps.nb2;
            f.x = d->x, f.x_rs = E, f.ids = d->sm_ids, f.weights = d->sm_w, f.act = d->sm_act, f.h = d->h, f.h_rs = E;
            // no FFN norm (gated multi-stream residual): the rows of h copied as the input (the block adds into h)
            if ((r = has(y.ffn_norm) ? qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.ffn_norm.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)
                                     : cudaMemcpyAsync(d->x, d->h, QML_CAST(size_t, S) * E * 4, cudaMemcpyDeviceToDevice, d->st) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA) != QML_TENSOR_OK ||
                (r = qml_tensor_route(&ro, d->st)) != QML_TENSOR_OK || (r = qml_tensor_moe_f16(&f, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if (has(y.gate_exps) && y.gate_exps.type == QML_TENSOR_T_MXFP8)
        {
            // MXFP8 experts (mx_exps): the FFN norm, the router, then only the selected experts' rows, h += the block
            if ((r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.ffn_norm.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
                (r = mx_block(d, y, d->x, S, d->h)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if (has(y.gate_exps))
        {
            qml_tensor_moe_dec_t e{};
            e.E = E, e.F = y.gate_exps.ne1, e.n_expert = m.n_expert, e.top_k = m.top_k, e.S = S, e.gating = m.gating, e.norm_topk = m.norm_topk;
            e.w_scale = m.w_scale, e.router = QML_PTR_CAST(const float *, y.gate_inp.data);
            e.router_b = has(y.gate_inp_b) ? QML_PTR_CAST(const float *, y.gate_inp_b.data) : nullptr;
            e.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
            e.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
            e.n_expert_groups = m.n_expert_groups, e.n_group_used = m.n_group_used;
            e.gate_type = y.gate_exps.type, e.up_type = y.up_exps.type, e.down_type = y.down_exps.type;
            e.exp_gscale = gscale_of(y);
            e.gate = y.gate_exps.data, e.gate_nb1 = y.gate_exps.nb1, e.gate_nb2 = y.gate_exps.nb2;
            e.up = y.up_exps.data, e.up_nb1 = y.up_exps.nb1, e.up_nb2 = y.up_exps.nb2;
            e.down = y.down_exps.data, e.down_nb1 = y.down_exps.nb1, e.down_nb2 = y.down_exps.nb2;
            e.x = d->h, e.x_rs = E, e.h = d->h, e.h_rs = E, e.ws = d->moe_ws, e.ws_bytes = d->moe_ws_bytes;
            e.norm_w = QML_PTR_CAST(const float *, y.ffn_norm.data), e.norm_eps = m.eps;   // the FFN norm inside the router
            e.em_min_s = m.moe_em_min_s;
            xcache_set(d, l, e);
            e.gate_b = has(y.gate_exps_b) ? QML_PTR_CAST(const float *, y.gate_exps_b.data) : nullptr;
            e.up_b = has(y.up_exps_b) ? QML_PTR_CAST(const float *, y.up_exps_b.data) : nullptr;
            e.down_b = has(y.down_exps_b) ? QML_PTR_CAST(const float *, y.down_exps_b.data) : nullptr;
            e.act = m.moe_act, e.act_alpha = m.act_alpha, e.act_limit = m.act_limit, e.act_beta = m.act_beta, e.act_value_beta = m.act_value_beta;
            if ((r = moe_run(d, e)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_dense_step
//the decode step's dense FFN of layer l (qml_runner_ffn_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_dense_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S, V = c.V, rows = c.rows;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] bool & pend = c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& post_y = c.post_y;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & ffn_in_o = *c.ffn_in_o;
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const void * lg_bf = c.lg_bf;
    [[maybe_unused]] const bool fold = c.fold, shx = c.shx, fmix = c.fmix;
    [[maybe_unused]] bool & shb = *c.shb;
            if (!ffn_in_o && e8_step_ok(m, y))
            {
                // SubFP4 weights: gate and up on the normed h, down from their sums, its post norm and the add to h
                qml_tensor_e8fp4_step_t p{}, q{};
                p.w = y.w_gate.data, p.w2 = y.w_up.data, p.n_out = y.w_gate.ne1, p.K = E, p.nb1 = y.w_gate.nb1, p.x = d->h, p.x_rs = E;
                p.eps = q.eps = m.eps, p.norm_w = QML_PTR_CAST(const float *, y.ffn_norm.data);
                p.ms_w = y.wo.data, p.ms_K = y.wo.ne0;                   // (attn_std_step's post norm wrote h)
                q.w = y.w_down.data, q.n_out = E, q.K = y.w_down.ne0, q.nb1 = y.w_down.nb1, q.glu_w = p.w, q.glu_w2 = p.w2, q.glu_K = E;
                q.h = d->h, q.h_rs = E, q.post_w = QML_PTR_CAST(const float *, y.ffn_post_norm.data);
                e8_push(d, p, S), e8_push(d, q, S);
                return QML_TENSOR_OK;
            }
            // dense FFN (dense_ffn): h += down, or h += norm(down) with a post norm (Gemma 3 / 4); after the FFN norm's launch
            // (ffn_in_o) the post norm, the add and the output scale are left to the next layer's attention norm (post_y) when
            // nothing reads h before it
            const bool post = has(y.ffn_post_norm);
            const bool defer = post && ffn_in_o && l + 1 < m.n_layer && !has(y.ple_inp_gate) && !has(y.steer) && !(m.shared_expert && has(y.sh_up));
            if ((r = dense_ffn(d, y, S, post ? d->x : d->h, post ? QML_TENSOR_MV_STORE : QML_TENSOR_MV_ADD, ffn_in_o ? d->o : nullptr)) != QML_TENSOR_OK ||
                (post && !defer &&
                 ((r = qml_tensor_rmsnorm(d->x, E, S, E, QML_PTR_CAST(const float *, y.ffn_post_norm.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
                  (r = ew_add(d->h, E, d->x, E, S, E, d->st)) != QML_TENSOR_OK)))
                return d->rec_line = __LINE__, r;
            if (defer)
                post_y = &y;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_ergo_step
//the decode step's Amazon Ergo FFN and blend of layer l (qml_runner_ffn_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_ergo_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S, V = c.V, rows = c.rows;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] bool & pend = c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& post_y = c.post_y;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & ffn_in_o = *c.ffn_in_o;
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const void * lg_bf = c.lg_bf;
    [[maybe_unused]] const bool fold = c.fold, shx = c.shx, fmix = c.fmix;
    [[maybe_unused]] bool & shb = *c.shb;
    if ((r = ergo_ffn(d, y, l, S)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : relu2_stage_down
//  in: y — layer
// out: where the down rows start in the device copy of the layer's experts (after its up rows)
//------------------------------------------------------------
size_t relu2_stage_down(const qml_runner_layer_t & y)
{
    return (QML_CAST(size_t, y.up_exps.ne2) * y.up_exps.nb2 + 255) / 256 * 256;
}

//------------------------------------------------------------
//Func : relu2_moe
//Nemotron-H's routed experts of rows x (normed) by the decode kernel, each selected expert's ReLU^2 output times its routing
//weight added into h (sigmoid scores, the selection with exp_probs_b, renormalized and times w_scale)
//  in: d; y; l; x — [S][E] normed rows; S (<= QML_TENSOR_MV_MAX_S, through a cache); h (in/out) — [S][E]; ws, ws_bytes; em_min_s; stage — the
//      layer's experts on the device (up rows, then the down rows at relu2_stage_down; null: where the weights are, by the cache)
// out: status
//------------------------------------------------------------
qml_tensor_status_t relu2_moe(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, const float * x, uint32_t S, float * h, void * ws, size_t ws_bytes,
                              uint32_t em_min_s, const void * stage)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    qml_tensor_moe_dec_t e{};
    e.E = E, e.F = y.up_exps.ne1, e.n_expert = m.n_expert, e.top_k = m.top_k, e.S = S, e.gating = m.gating, e.norm_topk = m.norm_topk;
    e.w_scale = m.w_scale, e.router = QML_PTR_CAST(const float *, y.gate_inp.data);
    e.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
    e.gate_type = y.up_exps.type, e.up_type = y.up_exps.type, e.down_type = y.down_exps.type;
    e.gate = y.up_exps.data, e.gate_nb1 = y.up_exps.nb1, e.gate_nb2 = y.up_exps.nb2;   // act 4: no gate rows (never read)
    e.up = y.up_exps.data, e.up_nb1 = y.up_exps.nb1, e.up_nb2 = y.up_exps.nb2;
    e.down = y.down_exps.data, e.down_nb1 = y.down_exps.nb1, e.down_nb2 = y.down_exps.nb2;
    e.x = x, e.x_rs = E, e.h = h, e.h_rs = E, e.ws = ws, e.ws_bytes = ws_bytes, e.norm_w = nullptr, e.norm_eps = m.eps;
    e.em_min_s = em_min_s, e.act = 4, e.logits = nullptr, e.exp_out_norm = nullptr;
    e.n_expert_groups = m.n_expert_groups, e.n_group_used = m.n_group_used;
    if (stage)
        e.gate = e.up = stage, e.down = QML_PTR_CAST(const uint8_t *, stage) + relu2_stage_down(y);
    else
        xcache_set(d, l, e);
    return moe_run(d, e);
}

//------------------------------------------------------------
//Func : ffn_relu2_step
//the decode step's Nemotron-H FFN of layer l (qml_runner_ffn_ops; the layer's end): none on a layer without experts; else the
//ffn_norm rows, the gate-less ReLU^2 shared expert, the routed experts added into h, then the shared expert's output
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_relu2_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, S = c.S;
    qml_tensor_status_t & r = c.r;
    if (!has(y.up_exps))
        return QML_TENSOR_OK;
    const bool sh = has(y.sh_up);
    if ((r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, y.ffn_norm.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (sh && (r = ergo_mlp(d, y.sh_up, y.sh_down, d->x, S, d->sh_o)) != QML_TENSOR_OK) ||
        (r = relu2_moe(d, y, l, d->x, S, d->h, d->moe_ws, d->moe_ws_bytes, m.moe_em_min_s, nullptr)) != QML_TENSOR_OK ||
        (sh && (r = ew_add(d->h, E, d->sh_o, E, S, E, d->st)) != QML_TENSOR_OK))
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

qml_tensor_status_t ffn_relu2_pass(pass_t & c, uint32_t l);

const qml_runner_ffn_ops_t k_ffn_dense = { ffn_dense_step, ffn_dense_pass };
const qml_runner_ffn_ops_t k_ffn_moe = { ffn_moe_step, ffn_moe_pass };
const qml_runner_ffn_ops_t k_ffn_g4 = { ffn_g4_step, ffn_g4_pass };
const qml_runner_ffn_ops_t k_ffn_ergo = { ffn_ergo_step, ffn_ergo_pass };
const qml_runner_ffn_ops_t k_ffn_relu2 = { ffn_relu2_step, ffn_relu2_pass };

//------------------------------------------------------------
//Func : qml_runner_ffn_ops
//  in: kind — qml_runner_ffn_kind_t
// out: the kind's ops (DENSE for an unknown kind)
//------------------------------------------------------------
const qml_runner_ffn_ops_t * qml_runner_ffn_ops(uint8_t kind)
{
    return kind == QML_RUNNER_FFN_MOE ? &k_ffn_moe : kind == QML_RUNNER_FFN_G4 ? &k_ffn_g4 : kind == QML_RUNNER_FFN_ERGO ? &k_ffn_ergo : kind == QML_RUNNER_FFN_RELU2_MOE ? &k_ffn_relu2 : &k_ffn_dense;
}

//------------------------------------------------------------
//Func : fptr
//  in: w
// out: its data as f32 values
//------------------------------------------------------------
const float * fptr(const qml_runner_w_t & w)
{
    return QML_PTR_CAST(const float *, w.data);
}

//------------------------------------------------------------
//(the prefill pass's failure record, below)
qml_tensor_status_t pf_fail(qml_runner * d, int line, qml_tensor_status_t r);

//------------------------------------------------------------
//Type : wide_mm_t — a weight times R rows of a Mistral 5 block (the decode step's mv, the prefill pass's pf_mm)
//------------------------------------------------------------
using wide_mm_t = std::function<qml_tensor_status_t(const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t k, float * out, uint32_t out_ld)>;

//------------------------------------------------------------
//Type : wide_mm3_t — up to three weights times the same R rows in one launch (the decode step's qml_tensor_matvec3), each into
//its out at the stride out_rs; QML_TENSOR_E_ARG when not taken (nothing launched: the caller's wide_mm_t calls)
//------------------------------------------------------------
using wide_mm3_t = std::function<qml_tensor_status_t(const qml_runner_w_t * const * ws, float * const * outs, uint32_t n, const float * x, uint32_t x_rs,
                                                     uint32_t out_rs)>;

//------------------------------------------------------------
//Type : wide_seq_t — the rows' sequences for the gated delta product's conv and delta rule: the table (tok_offset / n_tokens /
//slot row of the state pools), on a decode step the device rows of each sequence's state (read, written) or NULL, on a prefill pass
//the sequences with the position of their first row (the delta rule by chunks, qml_tensor_gdn_aligned) or NULL
//------------------------------------------------------------
struct wide_seq_t
{
    const qml_tensor_seq_t * seqs;
    uint32_t                 n_seqs, st_rows;
    const uint32_t *         slot_dev;
    uint32_t                 V = 0;     // an MTP check: rows 0 .. V - 1 the token rows, V .. 2 V - 1 the draft rows of the same sequences
    const qml_tensor_seq_pos_t * pos = nullptr;
};

//------------------------------------------------------------
//Func : gdp_rows
//a gated delta product block's mixer for R rows: Q / K / V projections of the normed rows (w.xn) into one row q | k | v, the
//causal conv with the slots' history and SiLU, q and k L2-normed per head into w.qk, each token as m.gdp_steps gated delta net rows
//(qml_tensor_gdp_expand), the delta rule from the slots' fp32 states, the last step's output gated then RMS-normed
//(qml_tensor_gdp_gather), the output projection into w.u. The output gate, decay and beta rows side by side in w.z (z | alpha |
//beta a row); with mm3 q | k | v in one launch and z | alpha | beta in another where it takes them
//  in: d; w — the rows' buffers; l — layer; R; mm; sq — the sequences; mm3 — or NULL
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t gdp_rows(qml_runner * d, wide_rows_t & w, uint32_t l, uint32_t R, const wide_mm_t & mm, const wide_seq_t & sq, const wide_mm3_t * mm3)
{
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, steps = m.gdp_steps, Hv = y.ssm_a.ne0, Hk = Hv;
    const uint32_t QD = y.wq.ne1, KD = y.wk.ne1, VD = y.wv.ne1, CH = QD + KD + VD, Sk = QD / Hk, Sv = VD / (Hv * steps), DI = Hv * Sv;
    const uint32_t ZW = DI + Hv + Hv * steps;                         // a row of w.z: z | alpha | beta
    float * za = w.z + DI, * zb = w.z + DI + Hv;
    cudaStream_t st = d->st;
    qml_tensor_status_t r;
    const qml_runner_w_t * qkv[3] = { &y.wq, &y.wk, &y.wv }, * zab[3] = { &y.ssm_z, &y.ssm_alpha, &y.ssm_beta };
    float * const qkv_o[3] = { w.cat, w.cat + QD, w.cat + QD + KD }, * const zab_o[3] = { w.z, za, zb };
    for (int part = 0; part < 2; part++)
    {
        const qml_runner_w_t * const * ws = part ? zab : qkv;
        float * const * os = part ? zab_o : qkv_o;
        const uint32_t ors = part ? ZW : CH;
        r = mm3 ? (*mm3)(ws, os, 3, w.xn, E, ors) : QML_TENSOR_E_ARG;
        if (r == QML_TENSOR_E_ARG)                                     // not taken: one call a weight
        {
            r = QML_TENSOR_OK;
            for (int j = 0; j < 3 && r == QML_TENSOR_OK; j++)
                r = mm(*ws[j], w.xn, E, E, os[j], ors);
        }
        if (r != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    qml_tensor_conv_t cv{};
    cv.ch = CH, cv.K = y.ssm_conv1d.ne0, cv.n_slots = sq.st_rows, cv.n_all = R, cv.silu = 1, cv.x = w.cat, cv.x_ts = CH;
    cv.w = fptr(y.ssm_conv1d), cv.state_in = y.conv_state, cv.state_out = y.conv_state, cv.out = w.cv, cv.out_ts = CH;
    if (sq.slot_dev)
        cv.slot_dev = sq.slot_dev, cv.slot_out_dev = sq.slot_dev + 1, cv.slot_dev_stride = 2;
    // the q | k heads L2-normed into w.qk in two halves of HB heads (qml_tensor_gdp_expand's layout): in the conv's kernel for
    // heads of 128 channels, else by qml_tensor_l2norm (the same sums)
    const uint32_t HB = Hk * (1 + steps) / 2;
    const size_t half = QML_CAST(size_t, HB) * Sk;
    if (Sk == 128)
        cv.l2_heads = HB, cv.l2_eps = 1e-6f, cv.l2_q = w.qk, cv.l2_k = w.qk + R * half;
    // an MTP check: each token row and its draft row (V rows on) in one launch, the history after the token at the draft row's read
    // row (the kernel loads the history before it waits for the kernel before it: a second launch could read the old one)
    const uint32_t V = sq.V, n_run = V ? V : sq.n_seqs;
    if (V)
        cv.state_mid = y.conv_state, cv.tok_next = V, cv.slot_mid_dev = sq.slot_dev + 2 * V;
    if ((r = qml_tensor_conv(&cv, sq.seqs, n_run, st)) != QML_TENSOR_OK ||
        (Sk != 128 && (r = qml_tensor_l2norm(w.cv, CH, R, HB, Sk, 1e-6f, w.qk, st)) != QML_TENSOR_OK) ||
        (Sk != 128 && (r = qml_tensor_l2norm(w.cv + half, CH, R, HB, Sk, 1e-6f, w.qk + R * half, st)) != QML_TENSOR_OK))
        return d->rec_line = __LINE__, r;
    if ((r = qml_tensor_gdp_expand(w.qk, w.cv + QD + KD, CH, R, Hk, Sk, Hv, Sv, steps, za, ZW, zb, ZW, fptr(y.ssm_a), fptr(y.ssm_dt_b),
                                   m.gdp_floor, w.q3, w.k3, w.v3, w.g3, w.b3, st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    std::vector<qml_tensor_seq_t> s3(sq.n_seqs);                // each token as its steps' rows
    for (uint32_t i = 0; i < sq.n_seqs; i++)
        s3[i] = { sq.seqs[i].tok_offset * steps, sq.seqs[i].n_tokens * steps, sq.seqs[i].slot };
    qml_tensor_gdn_t g{};
    g.Hk = Hk, g.Hv = Hv, g.Sk = Sk, g.Sv = Sv, g.head_map = 0, g.n_slots = sq.st_rows, g.n_all = R * steps;
    g.q = w.q3, g.q_ts = QML_CAST(uint64_t, Hk) * Sk, g.k = w.k3, g.k_ts = QML_CAST(uint64_t, Hk) * Sk, g.v = w.v3, g.v_ts = DI;
    g.g = w.g3, g.beta = w.b3, g.state_in = y.ssm_state, g.state_out = y.ssm_state, g.out = w.o3;
    g.state_type = QML_TENSOR_T_F32, g.in_type = QML_TENSOR_T_F32;
    if (sq.slot_dev)
        g.slot_dev = sq.slot_dev, g.slot_out_dev = sq.slot_dev + (V ? 2 * V : 1), g.slot_dev_stride = 2;
    // a prefill pass: the steps' rows in chunks of 64 at positions that are multiples of 64 (H200, 3,072 rows 5.15 -> 0.96 ms, the
    // outputs 3e-7 apart); without the workspace step by step
    if (sq.pos && d->pf_gdn_ws && Sk == 128)
    {
        std::vector<qml_tensor_seq_pos_t> p3(sq.pos, sq.pos + sq.n_seqs);
        for (qml_tensor_seq_pos_t & a : p3)
            a.tok_offset *= steps, a.n_tokens *= steps, a.pos0 *= steps;
        r = qml_tensor_gdn_aligned(&g, p3.data(), sq.n_seqs, d->pf_gdn_ws, d->pf_gdn_ws_bytes, st);
    }
    else
        r = qml_tensor_gdn_recurrent(&g, s3.data(), n_run, st);
    if (r != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (V)
    {
        g.slot_dev = sq.slot_dev + 2 * V, g.slot_out_dev = sq.slot_dev + 2 * V + 1;   // (it waits before it reads a state)
        if ((r = qml_tensor_gdn_recurrent(&g, s3.data() + V, V, st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    if ((r = qml_tensor_gdp_gather(w.o3, R, steps, Hv, Sv, w.z, ZW, fptr(y.ssm_norm), m.eps, w.g, st)) != QML_TENSOR_OK ||
        (r = mm(y.ssm_out, w.g, DI, DI, w.u, E)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

// rows of a call of a latent MoE prefill pass's grouped int8 matmuls (10 experts a row: a call holds at most 16,384 pairs)
const uint32_t k_pf_wide_moe_rows = 1024;
// --expert-host, Nemotron-H: passes up to these rows go through the expert cache (two calls), longer ones copy the layers' experts.
// RTX 4070 Laptop, Cascade-3: 127 tokens 1.77 s either way, and the cache keeps its experts (the next decode steps 36 against 41 ms)
const uint32_t k_pf_relu2_cached = 2 * QML_TENSOR_MV_MAX_S;

//------------------------------------------------------------
//Func : relu2_on_host
//  in: d; y — a Nemotron-H or Mistral 5 layer
// out: true when its experts are in the host arena of --expert-host (a GPU with its own memory)
//------------------------------------------------------------
bool relu2_on_host(const qml_runner * d, const qml_runner_layer_t & y)
{
    const qml_runner_model_t & m = d->m;
    const uint8_t * a = QML_PTR_CAST(const uint8_t *, y.up_exps.data);
    return has(y.up_exps) && !m.expert_file && !m.expert_ram_slots && m.host_arena_dev && a >= m.host_arena_dev && a < m.host_arena_dev + m.host_arena_bytes &&
           !(d->dev && d->dev->host_shared);
}

//------------------------------------------------------------
//Func : wide_moe_grouped
//whether a latent MoE block's experts can run on the grouped int8 matmuls in a prefill pass (each used expert's weights read once
//for up to 64 of its rows, where the decode kernels read them for every row)
//  in: d; y — layer; staged — its experts are copied to the device for the pass (--expert-host, latent_moe_rows)
// out: true when they can
//------------------------------------------------------------
bool wide_moe_grouped(const qml_runner * d, const qml_runner_layer_t & y, bool staged)
{
    const uint32_t LT = y.latent_down.ne1, F = y.up_exps.ne1;
    return d->dev && d->dev->i8_group_gemm && d->dev->i8_group_supported && (!d->xc_slots || staged) && d->dev->i8_group_supported(y.up_exps.type, F, LT) &&
           d->dev->i8_group_supported(y.down_exps.type, LT, F) && y.up_exps.nb2 == QML_CAST(uint64_t, F) * y.up_exps.nb1 &&
           y.down_exps.nb2 == QML_CAST(uint64_t, LT) * y.down_exps.nb1;
}

//------------------------------------------------------------
//Func : latent_moe_rows
//a latent MoE block's FFN for R rows: the shared expert of the FFN read (w.xf) into w.u2; the router logits of the shortcut read
//(w.xs) and the shortcut in the latent width; the experts on the decode kernel in pieces of QML_TENSOR_MV_MAX_S rows, a prefill
//pass's on the grouped int8 matmuls in pieces of k_pf_wide_moe_rows where the device has them (any row count: the same bits)
//(qml_tensor_moe_decode: choice by logit + selection bias, or by sigmoid(logit) + bias with m.bias_score, weights sigmoid(logit) summing to 1 times m.w_scale, ReLU^2 of the
//clamped up rows, no gate) summed in the latent width, its RMS norm, back to the model width into w.u
//  in: d; w; l; R; mm
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t latent_moe_rows(qml_runner * d, wide_rows_t & w, uint32_t l, uint32_t R, const wide_mm_t & mm)
{
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, NE = y.gate_inp.ne1, LT = y.latent_down.ne1, FS = y.sh_up.ne1;
    cudaStream_t st = d->st;
    qml_tensor_status_t r;
    if ((r = mm(y.sh_up, w.xf, E, E, w.ff, FS)) != QML_TENSOR_OK || (r = qml_tensor_relu2_clamp(w.ff, QML_CAST(uint64_t, R) * FS, m.act_clamp, st)) != QML_TENSOR_OK ||
        (r = mm(y.sh_down, w.ff, FS, FS, w.u2, E)) != QML_TENSOR_OK || (r = mm(y.gate_inp, w.xs, E, E, w.lg, NE)) != QML_TENSOR_OK ||
        (r = mm(y.latent_down, w.xs, E, E, w.lat, LT)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (cudaMemsetAsync(w.ls, 0, QML_CAST(size_t, R) * LT * 4, st) != cudaSuccess)
        return d->rec_line = __LINE__, QML_TENSOR_E_CUDA;
    // --expert-host, a pass past k_pf_relu2_cached rows: the layer's experts copied once (as ffn_relu2_pass; the same rows, the same
    // bits); the cache keeps what the decode steps put there
    const uint8_t * stage = nullptr;
    const size_t dn = relu2_stage_down(y), db = QML_CAST(size_t, y.down_exps.ne2) * y.down_exps.nb2;
    if (&w == &d->pw && R > k_pf_relu2_cached && d->pf_xstage && relu2_on_host(d, y) && dn + db <= d->pf_xstage_bytes)
    {
        stage = QML_PTR_CAST(const uint8_t *, d->pf_xstage);
        if (cudaMemcpyAsync(d->pf_xstage, y.up_exps.data, QML_CAST(size_t, y.up_exps.ne2) * y.up_exps.nb2, cudaMemcpyDefault, st) != cudaSuccess ||
            cudaMemcpyAsync(QML_PTR_CAST(uint8_t *, d->pf_xstage) + dn, y.down_exps.data, db, cudaMemcpyDefault, st) != cudaSuccess)
            return d->rec_line = __LINE__, QML_TENSOR_E_CUDA;
    }
    const bool grouped = &w == &d->pw && d->pf_dmoe_rows >= std::min(R, k_pf_wide_moe_rows) && wide_moe_grouped(d, y, stage != nullptr);
    uint32_t piece = grouped ? k_pf_wide_moe_rows : QML_TENSOR_MV_MAX_S;
    if (m.expert_file && d->xc_active <= NE)                   // a cache slot for every expert of a call (file_call_experts)
        piece = std::clamp((d->xc_active - 1) / m.top_k, 1u, piece);
    for (uint32_t off = 0; off < R; off += piece)
    {
        qml_tensor_moe_dec_t e{};
        e.E = LT, e.F = y.up_exps.ne1, e.n_expert = NE, e.top_k = m.top_k, e.S = std::min<uint32_t>(piece, R - off);
        e.gating = m.bias_score ? QML_TENSOR_MOE_SIGMOID : QML_TENSOR_MOE_SIGMOID_LOGIT, e.norm_topk = 1, e.w_scale = m.w_scale, e.router = fptr(y.gate_inp), e.sel_bias = fptr(y.exp_probs_b);
        e.logits = w.lg + QML_CAST(size_t, off) * NE;
        e.gate_type = y.up_exps.type, e.up_type = y.up_exps.type, e.down_type = y.down_exps.type;
        e.gate = y.up_exps.data, e.gate_nb1 = y.up_exps.nb1, e.gate_nb2 = y.up_exps.nb2;   // act 4: no gate rows (never read)
        e.up = y.up_exps.data, e.up_nb1 = y.up_exps.nb1, e.up_nb2 = y.up_exps.nb2;
        e.down = y.down_exps.data, e.down_nb1 = y.down_exps.nb1, e.down_nb2 = y.down_exps.nb2;
        e.x = w.lat + QML_CAST(size_t, off) * LT, e.x_rs = LT, e.h = w.ls + QML_CAST(size_t, off) * LT, e.h_rs = LT, e.ws = d->moe_ws, e.ws_bytes = d->moe_ws_bytes;
        e.norm_eps = m.eps, e.em_min_s = m.moe_em_min_s, e.act = 4, e.act_limit = m.act_clamp;
        if (grouped)
            e.ws = d->pf_dmoe_ws, e.ws_bytes = d->pf_dmoe_ws_bytes, e.em_min_s = 1, e.i8_group_supported = d->dev->i8_group_supported, e.i8_group_gemm = d->dev->i8_group_gemm;
        if (stage)
            e.gate = e.up = stage, e.down = stage + dn;
        else
            xcache_set(d, l, e);
        if ((r = moe_run(d, e)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    if ((r = qml_tensor_wide_read(w.ls, 1, LT, R, nullptr, fptr(y.latent_norm), m.eps, nullptr, w.ls2, st)) != QML_TENSOR_OK ||   // (its RMS norm)
        (r = mm(y.latent_up, w.ls2, LT, LT, w.u, E)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Type : wide_attn_t — an attention block's mixer for R rows (the decode step's attn_std_step, the prefill pass's attn_std_pass):
//reads its input from the streams itself and gives the update as u (+ u2_scale u2)
//------------------------------------------------------------
using wide_attn_t = std::function<qml_tensor_status_t(const float * rd, const float ** u, const float ** u2, float * u2_scale)>;

//------------------------------------------------------------
//Func : wide_block
//a Mistral 5 block for R rows (mix kind wide, docs/MODEL-MISTRAL5.md): the streams (the embedding rows h at block 0), the MoE
//shortcut read (its norm), the mixer read and the mixer (gdp_rows on its normed rows, or attn), the mixer's write; the FFN read
//and the dense FFN (clamped ReLU^2) or the latent MoE; the FFN's write; after the last block the final read into h (the final
//norm follows)
//  in: d; w; l; R; mm; sq; attn; h — the rows of the model width (in at block 0, out after the last)
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t wide_block(qml_runner * d, wide_rows_t & w, uint32_t l, uint32_t R, const wide_mm_t & mm, const wide_seq_t & sq, const wide_attn_t & attn,
                               float * h, const wide_mm3_t * mm3 = nullptr)
{
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, n = m.wide_n;
    cudaStream_t st = d->st;
    qml_tensor_status_t r;
    const float * rd = fptr(y.wide_read), * wr = fptr(y.wide_write), * rt = fptr(y.wide_retain);
    if (l == 0 && (r = qml_tensor_wide_write(w.s, n, E, R, nullptr, nullptr, nullptr, nullptr, 0.0f, h, st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (has(y.latent_down) && (r = qml_tensor_wide_read(w.s, n, E, R, rd + 2 * n, fptr(y.shortcut_norm), m.eps, nullptr, w.xs, st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (y.attn_kind == QML_RUNNER_ATTN_GDP)
    {
        if ((r = qml_tensor_wide_read(w.s, n, E, R, rd, fptr(y.attn_norm), m.eps, nullptr, w.xn, st)) != QML_TENSOR_OK ||
            (r = gdp_rows(d, w, l, R, mm, sq, mm3)) != QML_TENSOR_OK ||
            (r = qml_tensor_wide_write(w.s, n, E, R, rt, wr, w.u, nullptr, 0.0f, nullptr, st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    else
    {
        const float * u = nullptr, * u2 = nullptr;
        float u2s = 0.0f;
        if ((r = attn(rd, &u, &u2, &u2s)) != QML_TENSOR_OK)
            return r;
        if ((r = qml_tensor_wide_write(w.s, n, E, R, rt, wr, u, u2, u2s, nullptr, st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    if (has(y.w_up) || has(y.up_exps))
    {
        if ((r = qml_tensor_wide_read(w.s, n, E, R, rd + n, fptr(y.ffn_norm), m.eps, nullptr, w.xf, st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        if (has(y.up_exps))
            r = latent_moe_rows(d, w, l, R, mm);
        else
        {
            const uint32_t F = y.w_up.ne1;
            if ((r = mm(y.w_up, w.xf, E, E, w.ff, F)) == QML_TENSOR_OK && (r = qml_tensor_relu2_clamp(w.ff, QML_CAST(uint64_t, R) * F, m.act_clamp, st)) == QML_TENSOR_OK)
                r = mm(y.w_down, w.ff, F, F, w.u, E);
        }
        if (r != QML_TENSOR_OK ||
            (r = qml_tensor_wide_write(w.s, n, E, R, rt + n, wr + n, w.u, has(y.up_exps) ? w.u2 : nullptr, 1.0f, nullptr, st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    if (l + 1 == m.n_layer && (r = qml_tensor_wide_read(w.s, n, E, R, fptr(m.wide_out), nullptr, 0.0f, h, nullptr, st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : wide_block_step
//a Mistral 5 block in the decode step (wide_block on the step's rows and d->wd): weights by mv, the slots' state rows from the
//device table rr; an attention block runs attn_std_step on the raw read in d->h (its output = d->h after minus before)
//  in: c — the step's state; l — layer
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t wide_block_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, S = c.S;
    const wide_mm_t mm = [&](const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t, float * out, uint32_t out_ld) {
        return mv(d, w, in, in_ld, S, out, out_ld, QML_TENSOR_MV_STORE, nullptr);
    };
    const wide_attn_t attn = [&](const float * rd, const float ** u, const float ** u2, float * u2s) {
        qml_tensor_status_t q;
        if ((q = qml_tensor_wide_read(d->wd.s, m.wide_n, E, S, rd, nullptr, 0.0f, d->h, nullptr, d->st)) != QML_TENSOR_OK ||
            cudaMemcpyAsync(d->wd.xm, d->h, QML_CAST(size_t, S) * E * 4, cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
            return d->rec_line = __LINE__, q != QML_TENSOR_OK ? q : QML_TENSOR_E_CUDA;
        bool ffn_in_o = false;
        qml_tensor_mhc_t site = mhc_of(d, &d->layers[l].mhc_attn, d->mb, d->h, S);
        c.ffn_in_o = &ffn_in_o, c.site = &site, c.rec_plan = false, c.att_plan = false, c.dec_plan = false, c.fold = false;
        if ((q = attn_std_step(c, l)) != QML_TENSOR_OK)
            return q;
        *u = d->h, *u2 = d->wd.xm, *u2s = -1.0f;
        return QML_TENSOR_OK;
    };
    const wide_mm3_t mm3 = [&](const qml_runner_w_t * const * ws, float * const * outs, uint32_t n, const float * x, uint32_t x_rs, uint32_t out_rs) {
        qml_tensor_mv_t p[3];
        for (uint32_t j = 0; j < n; j++)
        {
            const qml_runner_w_t & w = *ws[j];
            p[j] = {};
            p[j].w_type = w.type, p[j].w = w.data, p[j].nb1 = w.nb1, p[j].n_out = w.ne1, p[j].K = w.ne0, p[j].S = S, p[j].x = x, p[j].x_rs = x_rs;
            p[j].out = outs[j], p[j].out_rs = out_rs, p[j].op = QML_TENSOR_MV_STORE, p[j].out_type = QML_TENSOR_T_F32;
            p[j].any_order = m.batch_invariant ? 0u : 1u, p[j].mma_min_s = m.batch_invariant ? 0u : k_q8_mma_rows;   // (as mv)
        }
        // Q8_0R weights only (the dense Q8_0 rows; matvec_q8r_k over the parts' rows): other types by the calls one by one
        for (uint32_t j = 0; j < n; j++)
            if (ws[j]->type != QML_TENSOR_T_Q8_0R)
                return QML_TENSOR_E_ARG;
        return qml_tensor_matvec3(p, n, d->st);
    };
    return wide_block(d, d->wd, l, S, mm, { c.rseq.data(), S, c.st_rows, c.rr, c.V }, attn, d->h, &mm3);
}

//------------------------------------------------------------
//Func : wide_mtp_fuse
//Mistral 5's MTP layer input (vLLM mistral_large5 mtp.py): h = fc_hidden [norm_embd(embedding of ids) | norm_hidden(out_norm(h))]
//  in: d; ids — device [R]; h (in / out) — [R][E]: the stack's final read; w; R; mm
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t wide_mtp_fuse(qml_runner * d, const int32_t * ids, float * h, wide_rows_t & w, uint32_t R, const wide_mm_t & mm)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    qml_tensor_embed_t em{};
    em.table_type = m.tok_embd.type, em.table = m.tok_embd.data, em.nb1 = m.tok_embd.nb1, em.n_vocab = m.tok_embd.ne1, em.E = E, em.n = R, em.ids = ids;
    em.scale = m.embd_scale > 0.0f ? m.embd_scale : 1.0f, em.out = w.u;
    qml_tensor_status_t r;
    if ((r = qml_tensor_embed_rows(&em, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(w.u, E, R, E, fptr(m.mtp.norm_embd), m.eps, w.cat, 2 * E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(h, E, R, E, fptr(m.out_norm), m.eps, w.u2, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(w.u2, E, R, E, fptr(m.mtp.norm_hidden), m.eps, w.cat + E, 2 * E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = mm(m.mtp.fc_hidden, w.cat, 2 * E, 2 * E, h, E)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : wide_mtp_step
//Mistral 5's MTP layer in the decode step, after the logits: its input from the tokens just drawn, attention (its own KV) and the
//latent MoE on one residual stream (router and experts read the FFN's normed rows: no shortcut), its norm and the output layer
//into d->mtp_logits
//  in: c — the step's state; drawn — device [S]: the tokens
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t wide_mtp_step(step_t & c, const int32_t * drawn)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, S = c.S, l = m.n_layer;
    const qml_runner_layer_t & y = d->layers[l];
    const wide_mm_t mm = [&](const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t, float * out, uint32_t out_ld) {
        return mv(d, w, in, in_ld, S, out, out_ld, QML_TENSOR_MV_STORE, nullptr);
    };
    qml_tensor_status_t r;
    if ((r = wide_mtp_fuse(d, drawn, d->h, d->wd, S, mm)) != QML_TENSOR_OK)
        return r;
    bool ffn_in_o = false;
    qml_tensor_mhc_t site = mhc_of(d, &y.mhc_attn, d->mb, d->h, S);
    c.ffn_in_o = &ffn_in_o, c.site = &site, c.rec_plan = false, c.att_plan = false, c.dec_plan = false, c.fold = false;
    if ((r = attn_std_step(c, l)) != QML_TENSOR_OK)               // (h += its output)
        return r;
    wide_rows_t w = d->wd;                                        // (its buffers, the router's rows = the FFN's)
    w.xs = w.xf;
    if ((r = qml_tensor_rmsnorm(d->h, E, S, E, fptr(y.ffn_norm), m.eps, w.xf, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = latent_moe_rows(d, w, l, S, mm)) != QML_TENSOR_OK || (r = ew_add(d->h, E, w.u, E, S, E, d->st)) != QML_TENSOR_OK ||
        (r = ew_add(d->h, E, w.u2, E, S, E, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->h, E, S, E, fptr(m.mtp_norm_out), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = mv(d, m.output, d->x, E, S, d->mtp_logits, m.n_vocab, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : wide_block_pass
//a Mistral 5 block in the prefill pass (wide_block on the pass's rows and d->pw): weights by pf_mm, the sequences' state rows
//from the pass's table; an attention block runs attn_std_pass on the normed read in pf_x (its output in pf_t)
//  in: c — the pass's state; l — layer
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t wide_block_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, T = c.T;
    const wide_mm_t mm = [&](const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t k, float * out, uint32_t out_ld) {
        return pf_mm(d, w, in, in_ld, k, T, out, out_ld, false, QML_TENSOR_T_F32);
    };
    const wide_attn_t attn = [&](const float * rd, const float ** u, const float ** u2, float *) {
        qml_tensor_status_t q;
        if ((q = qml_tensor_wide_read(d->pw.s, m.wide_n, E, T, rd, fptr(y.attn_norm), m.eps, nullptr, d->pf_x, d->st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, q;
        c.x_bf = false, c.post_ffn_norm = false;
        if ((q = attn_std_pass(c, l)) != QML_TENSOR_OK)
            return q;
        *c.pend = false;
        *u = d->pf_t, *u2 = nullptr;
        return QML_TENSOR_OK;
    };
    const qml_tensor_status_t r = wide_block(d, d->pw, l, T, mm, { c.rseq.data(), c.n_seqs, c.st_rows, nullptr, 0, c.gseq.data() }, attn, d->pf_h);
    return r == QML_TENSOR_OK ? r : pf_fail(d, d->rec_line, r);
}

//------------------------------------------------------------
//Func : wide_mtp_pass
//Mistral 5's MTP layer after a prefill pass, for its KV rows alone (wide_mtp_step's input and attention; no FFN: nothing reads it)
//  in: c — the pass's state; ids — device [T]: each row's next token; pf_h holds the stack's final read
// out: kernel status
//------------------------------------------------------------
qml_tensor_status_t wide_mtp_pass(pass_t & c, const int32_t * ids)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, T = c.T, l = m.n_layer;
    const wide_mm_t mm = [&](const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t k, float * out, uint32_t out_ld) {
        return pf_mm(d, w, in, in_ld, k, T, out, out_ld, false, QML_TENSOR_T_F32);
    };
    qml_tensor_status_t r;
    if ((r = wide_mtp_fuse(d, ids, d->pf_h, d->pw, T, mm)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->pf_h, E, T, E, fptr(d->layers[l].attn_norm), m.eps, d->pf_x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    c.x_bf = false, c.post_ffn_norm = false;
    if ((r = attn_std_pass(c, l)) != QML_TENSOR_OK)
        return r;
    *c.pend = false;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Type : qml_runner_mix_ops_t — the ops of a residual mix kind
//------------------------------------------------------------
struct qml_runner_mix_ops_t
{
    // each with the decode step's state (s) or the prefill pass's (p), the other NULL
    qml_tensor_status_t (*route)(step_t * s, pass_t * p, uint32_t l);   // the attention site's selector (prefill: the site before closed)
    qml_tensor_status_t (*mix)(step_t * s, pass_t * p, uint32_t l);     // the attention output in, the FFN site's selector
    qml_tensor_status_t (*final)(step_t * s, pass_t * p, uint32_t l);   // the FFN output in, after the last layer the final read
};


qml_tensor_status_t pf_route(qml_runner * d, const qml_tensor_mhc_t * p);

//------------------------------------------------------------
//Func : mix_mhc_route_step
//the decode step's multi-stream residual: the attention site's selector (qml_runner_mix_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_mhc_route_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const void *& lg_bf = *c.lg_bf_at;
    [[maybe_unused]] uint32_t & n_mr = *c.n_mr;
    [[maybe_unused]] const bool shx = c.shx, fmix = c.fmix, madd = c.madd;
    if ((r = pf_route(d, &site)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mix_mhc_mix_step
//the decode step's multi-stream residual: the attention output into the streams, the FFN site's selector (qml_runner_mix_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_mhc_mix_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const void *& lg_bf = *c.lg_bf_at;
    [[maybe_unused]] uint32_t & n_mr = *c.n_mr;
    [[maybe_unused]] const bool shx = c.shx, fmix = c.fmix, madd = c.madd;
            // the attention output back into the streams, then the FFN site's selector
            // gated sites of up to 64 rows: the mix runs inside the FFN site's first kernel (qml_tensor_mhc_t.mix_coef), which
            // writes the mixed streams to the other buffer; in pairs of layers, so the step ends with mb.x where it began
            const bool mr = site.kind == QML_TENSOR_MHC_GATED && site.x_type == QML_TENSOR_T_F32 && d->mb_x2 && S <= k_rec_step_rows && !site.add_a && !site.add_b &&
                            E % 4 == 0 && (n_mr % 2 == 1 || l + 1 < end_of(m));
            if (!mr && (r = qml_tensor_mhc_mix(&site, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            site = mhc_of(d, &y.mhc_ffn, d->mb, d->h, S);
            if (mr)
                site.mix_coef = site.coef, site.mix_h = site.h, site.mix_h_rs = site.h_rs, site.mix_a = site.a, site.x_out = d->mb_x2;
            // is_plan_lg: the site writes h as bf16 too (d->x is free here: no FFN norm), the router's GEMM reads it
            if (site.kind == QML_TENSOR_MHC_GATED && is_plan_lg(d, y, l, S))
                site.h_bf = d->x, lg_bf = d->lg_bf[l];
            if ((r = pf_route(d, &site)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            if (mr)
            {
                std::swap(d->mb.x, d->mb_x2);                    // the mixed streams are the streams now
                site.x = d->mb.x, site.mix_coef = nullptr, site.x_out = nullptr, n_mr++;
            }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mix_mhc_final_step
//the decode step's multi-stream residual: the FFN output into the streams, after the last layer the final read (qml_runner_mix_ops; the body of layer_at as it was)
//  in: c — the step's state (step_t); l — layer
// out: kernel status (d->rec_line at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_mhc_final_step(step_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, S = c.S;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const void *& lg_bf = *c.lg_bf_at;
    [[maybe_unused]] uint32_t & n_mr = *c.n_mr;
    [[maybe_unused]] const bool shx = c.shx, fmix = c.fmix, madd = c.madd;
            // the FFN output back into the streams; a per-layer embedding reads the mean of the streams and goes to every stream;
            // after the last layer the mean of the streams is the hidden state
            if (madd)
                site.add_a = d->sm_sum, site.add_b = shx ? d->sh_o : nullptr;
            if (!fmix && (r = qml_tensor_mhc_mix(&site, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
            site = mhc_of<decltype(y.mhc_ffn)>(d, nullptr, d->mb, d->h, S);
            if (m.mhc_rank)
            {
                if (l + 1 == m.n_layer && (r = mhc_final(d, d->mb, d->h, S, m.mhc_out.norm, m.mhc_out.down, m.mhc_out.up)) != QML_TENSOR_OK)   // gated: the final read
                    return d->rec_line = __LINE__, r;
            }
            else if ((has(y.ple_inp_gate) || l + 1 == m.n_layer) && (r = qml_tensor_mhc_route(&site, d->st)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}

qml_tensor_status_t mix_mhc_route_pass(pass_t & c, uint32_t l);
qml_tensor_status_t mix_plain_route_pass(pass_t & c, uint32_t l);
qml_tensor_status_t mix_mhc_mix_pass(pass_t & c, uint32_t l);
qml_tensor_status_t mix_mhc_final_pass(pass_t & c, uint32_t l);
qml_tensor_status_t mix_plain_final_pass(pass_t & c, uint32_t l);

//------------------------------------------------------------
//Func : mix_mhc_route / mix_mhc_mix / mix_mhc_final, mix_plain_route / mix_plain_mix / mix_plain_final
//the ops of the two mix kinds: the decode step's half (s) or the prefill pass's (p); one stream has nothing to mix and only
//the per-layer embedding steps that the prefill pass ran in place of the multi-stream ones
//------------------------------------------------------------
qml_tensor_status_t mix_mhc_route(step_t * s, pass_t * p, uint32_t l) { return s ? mix_mhc_route_step(*s, l) : mix_mhc_route_pass(*p, l); }
qml_tensor_status_t mix_mhc_mix(step_t * s, pass_t * p, uint32_t l) { return s ? mix_mhc_mix_step(*s, l) : mix_mhc_mix_pass(*p, l); }
qml_tensor_status_t mix_mhc_final(step_t * s, pass_t * p, uint32_t l) { return s ? mix_mhc_final_step(*s, l) : mix_mhc_final_pass(*p, l); }
qml_tensor_status_t mix_plain_route(step_t * s, pass_t * p, uint32_t l) { return s ? QML_TENSOR_OK : mix_plain_route_pass(*p, l); }
qml_tensor_status_t mix_plain_mix(step_t *, pass_t *, uint32_t) { return QML_TENSOR_OK; }
qml_tensor_status_t mix_plain_final(step_t * s, pass_t * p, uint32_t l) { return s ? QML_TENSOR_OK : mix_plain_final_pass(*p, l); }
const qml_runner_mix_ops_t k_mix_plain = { mix_plain_route, mix_plain_mix, mix_plain_final };
const qml_runner_mix_ops_t k_mix_mhc = { mix_mhc_route, mix_mhc_mix, mix_mhc_final };

//------------------------------------------------------------
//Func : qml_runner_mix_ops
//  in: kind — qml_runner_mix_kind_t
// out: the kind's ops (PLAIN for an unknown kind)
//------------------------------------------------------------
const qml_runner_mix_ops_t * qml_runner_mix_ops(uint8_t kind)
{
    return kind == QML_RUNNER_MIX_MHC ? &k_mix_mhc : &k_mix_plain;
}



//------------------------------------------------------------
//Func : record
//launches every kernel of a step of S sequences on d->st (the capture of the step's graph)
//  in: d; S; rows — the attention launches' rows: every position of the steps the graph runs is below it (gkey_of)
// out: QML_TENSOR_OK or the first failing kernel's status
//------------------------------------------------------------
qml_tensor_status_t record(qml_runner * d, uint32_t S, uint32_t rows, const std::function<qml_tensor_status_t()> * draw = nullptr, const int32_t * drawn = nullptr,
                           uint32_t V = 0, const std::vector<qml_tensor_seq_t> * runs = nullptr)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    // recurrent layers: one sequence of one token per slot; the slots come from the step's attention table at run time
    std::vector<qml_tensor_seq_t> rseq(S);
    for (uint32_t s = 0; s < S; s++)
        rseq[s] = { s, 1, s };
    if (runs)
        rseq = *runs;                                              // sequences of several rows (rs_rows)
    const uint32_t n_run = QML_CAST(uint32_t, rseq.size());
    // MTP check (V sequences, rows 0 .. V - 1 their tokens, V .. 2 V - 1 their drafts): the states after the token rows at the
    // draft rows' rows read (rs_mid: two parts, the token rows' rows read), after the draft rows at the rows written (the
    // step's recurrent rows, rr)
    std::vector<qml_tensor_seq_t> rseq_b(V);
    for (uint32_t s = 0; s < V; s++)
        rseq_b[s] = { V + s, 1, s };
    size_t o_tok, o_rope, o_attn;
    offsets(d->max_seqs, o_tok, o_rope, o_attn);
    const int32_t * tok = QML_CAST(const int32_t *, QML_CAST(const void *, d->in_dev + o_tok));
    const int32_t * rope = QML_CAST(const int32_t *, QML_CAST(const void *, d->in_dev + o_rope));
    const uint32_t * attn = QML_CAST(const uint32_t *, QML_CAST(const void *, d->in_dev + o_attn));
    const int32_t * steer_sel = QML_CAST(const int32_t *, QML_CAST(const void *, d->in_dev + steer_sel_of(d->max_seqs, o_attn)));
    // recurrent and n-gram layers: each sequence's state row read and row written ([S][2], offsets)
    const uint32_t * rr = QML_CAST(const uint32_t *, QML_CAST(const void *, d->in_dev + steer_sel_of(d->max_seqs, o_attn) + QML_CAST(size_t, d->max_seqs) * 4));
    const uint32_t st_rows = rs_parts(m) * m.n_slots;
    qml_tensor_status_t r;
    qml_tensor_embed_t em{};
    em.table_type = m.tok_embd.type, em.table = m.tok_embd.data, em.nb1 = m.tok_embd.nb1, em.n_vocab = m.tok_embd.ne1, em.E = E, em.n = S, em.ids = tok;
    em.scale = m.embd_scale > 0.0f ? m.embd_scale : 1.0f, em.out = d->h;
    if (!m.layer_first && (r = qml_tensor_embed_rows(&em, d->st)) != QML_TENSOR_OK)   // past the first GPU: h from the one before
        return d->rec_line = __LINE__, r;
    // per-layer embeddings (Gemma 4 E2B / E4B): the step's per-layer inputs from the token rows and the scaled embedding rows
    auto mm = [&](const qml_runner_w_t & w, const float * x, uint32_t K, float * out, uint32_t out_rs) {
        qml_tensor_status_t q = quantized(w) ? quant(d, x, K, S, K, nullptr) : QML_TENSOR_OK;
        return q != QML_TENSOR_OK ? q : mvq(d, w, x, K, S, out, out_rs, QML_TENSOR_MV_STORE, nullptr);
    };
    if (m.n_embd_per_layer && ((r = ple_rows(d, tok, S, d->ple_e)) != QML_TENSOR_OK ||
                               (r = mm(m.ple_model_proj, d->h, E, d->ple_x, m.n_layer * m.n_embd_per_layer)) != QML_TENSOR_OK ||
                               (r = ple_mix(d, d->ple_x, d->ple_e, S)) != QML_TENSOR_OK))
        return d->rec_line = __LINE__, r;
    if (m.mhc_n && !m.layer_first && (r = mhc_start(d, d->mb, d->h, S)) != QML_TENSOR_OK)   // (past the first GPU: the streams handed in)
        return d->rec_line = __LINE__, r;
    bool pend = false;                                              // the experts' sum of the layer before not yet added to h
    // a dense layer's FFN output in x not yet normed and added to h (Gemma 3 / 4 post norm, the layer's output scale): the next
    // layer's attention norm takes them in one launch (qml_tensor_post_add_rmsnorm, the same bits)
    const qml_runner_layer_t * post_y = nullptr;
    auto post_flush = [&](const float * nw, void * xo) {
        const qml_runner_layer_t * py = post_y;
        post_y = nullptr;
        return qml_tensor_post_add_rmsnorm(d->x, E, QML_PTR_CAST(const float *, py->ffn_post_norm.data), d->h, E,
                                       has(py->out_scale) ? QML_PTR_CAST(const float *, py->out_scale.data) : nullptr, S, E, nw, m.eps, xo, E,
                                       QML_TENSOR_T_BF16, d->st);
    };
    uint32_t n_mr = 0;                                              // FFN sites of the step that mixed inside their route (even at the step's end: mb.x back in place)
    // one layer of the step (the stack's, or an MTP layer after it)
    step_t ac{ d, S, V, rows, st_rows, rseq, rr, tok, rope, attn, r, pend, post_y, post_flush };
    auto layer_at = [&](uint32_t l) -> qml_tensor_status_t
    {
        const qml_runner_layer_t & y = d->layers[l];
        if (y.mix_kind == QML_RUNNER_MIX_WIDE)                      // Mistral 5: the whole block (wide_block_step)
            return wide_block_step(ac, l);
        // the layer's input rows to the taps (qml_runner_set_taps; the layer before's FFN output added first, the same bits)
        const auto tap = [&](size_t k) {
            return cudaMemcpy2DAsync(d->tap_out + k * E, d->tap_layers.size() * E * 4, d->h, QML_CAST(size_t, E) * 4, QML_CAST(size_t, E) * 4, S,
                                     cudaMemcpyDeviceToDevice, d->st) == cudaSuccess;
        };
        for (size_t k = 0; d->tap_out && !m.mhc_n && k < d->tap_layers.size() && !pend; k++)
            if (d->tap_layers[k] == l)
            {
                if (post_y && (r = post_flush(nullptr, nullptr)) != QML_TENSOR_OK)
                    return d->rec_line = __LINE__, r;
                if (!tap(k))
                    return d->rec_line = __LINE__, QML_TENSOR_E_CUDA;
            }
        bool ffn_in_o = false;                                      // o holds this layer's FFN norm rows as bf16 (ffn_xo)
        // the layer before left its FFN output in x (post_y): added here unless the attention norm below takes it
        if (post_y && (pend || y.rec || m.mla_lat || has(y.ple_table) || m.mhc_n) && (r = post_flush(nullptr, nullptr)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        // per-layer embedding of kind QML_TENSOR_PLE_NGRAM: added to every stream before the attention site
        if (has(y.ple_table) &&
            (r = ple_ngram(d, y, d->mb, tok, rseq.data(), V ? V : n_run, rr, 2, S, [&](const qml_runner_w_t & w, const float * x, uint32_t K, float * out, uint32_t out_rs) {
                 return mv(d, w, x, K, S, out, out_rs, QML_TENSOR_MV_STORE, nullptr);
             }, V ? rseq_b.data() : nullptr, !V && n_run < S ? 1u : 0u)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        // multi-stream residual: the attention site's selector; h = its branch input, which the attention below adds to
        qml_tensor_mhc_t site = mhc_of(d, &y.mhc_attn, d->mb, d->h, S);
        const void * lg_bf = nullptr;                                // is_plan_lg: the layer's bf16 router, set with the FFN site
        const bool rec_plan = y.rec && is_plan_rec(d, y, S);
        const bool att_plan = !y.rec && !m.ergo && !m.mamba_p && S > rec_plan_rows() && S <= k_rec_step_rows && l < d->dec_qkv.size() && d->dec_qkv[l] && is_plan_att(d, y);
        site.h_bf = rec_plan || att_plan ? d->x : nullptr;
        ac.site = &site;
        if ((r = qml_runner_mix_ops(y.mix_kind)->route(&ac, nullptr, l)) != QML_TENSOR_OK)   // the attention site (qml_runner_mix_ops)
            return r;
        for (size_t k = 0; d->tap_out && m.mhc_n && k < d->tap_layers.size(); k++)   // several streams: the attention's input, the mix of the streams
            if (d->tap_layers[k] == l && !tap(k))
                return d->rec_line = __LINE__, QML_TENSOR_E_CUDA;
        // batch_invariant 0, layers on the plan: an add to h runs inside the next norm (qml_tensor_add_rmsnorm) — the experts'
        // sum in the next layer's attention norm (or the final norm), the attention output in the FFN norm
        const bool dec_plan = !y.rec && !m.mla_lat && !m.mhc_rank && !m.ergo && !m.mamba_p && S > dec_plan_rows() && l < d->dec_qkv.size() && d->dec_qkv[l] && !att_plan;
        const bool fold = dec_plan && has(y.gate_exps) && d->sm_sum && !has(y.ffn_pre_norm_2) && !(m.shared_expert && has(y.sh_up));
        if (pend && !dec_plan && (r = ew_add(d->h, E, d->sm_sum, E, S, E, d->st)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        pend = pend && dec_plan;
        // the layer's attention by its kind (qml_runner_attn_ops)
        ac.ffn_in_o = &ffn_in_o, ac.site = &site, ac.rec_plan = rec_plan, ac.att_plan = att_plan, ac.dec_plan = dec_plan, ac.fold = fold;
        if ((r = qml_runner_attn_ops(y.attn_kind)->step(ac, l)) != QML_TENSOR_OK)
            return r;
        // the attention output into the residual, the FFN site (qml_runner_mix_ops)
        ac.lg_bf_at = &lg_bf, ac.n_mr = &n_mr;
        if ((r = qml_runner_mix_ops(y.mix_kind)->mix(&ac, nullptr, l)) != QML_TENSOR_OK)
            return r;
        if (y.ffn_kind == QML_RUNNER_FFN_ERGO || y.ffn_kind == QML_RUNNER_FFN_RELU2_MOE)   // Amazon Ergo, Nemotron-H: the layer's end
            return qml_runner_ffn_ops(y.ffn_kind)->step(ac, l);
        // FFN; a shared expert first, from the rows before the experts add to h (the expert kernel adds in place), its output
        // added after them
        const bool shx = m.shared_expert && has(y.sh_up);
        // gated multi-stream residual, BF16 expert block on mma.sync: the FFN site's mix in the experts' sum kernel (fmix; the same
        // adds as the mix with the sum and the shared expert's output, after the shared expert joins)
        const bool fmix = m.mhc_rank && !has(y.ffn_pre_norm_2) && has(y.gate_exps) && d->sm_sum && d->sm_mma && !fold && !has(y.steer) &&
                          !has(y.ple_inp_gate) && !has(y.out_scale);
        // BF16 expert block that does not write h before its end (no fold into an FFN norm): the shared expert on the second
        // stream beside the router and the experts, joined before h changes (the same kernels and bits)
        bool shb = shx && d->st2 && !has(y.ffn_pre_norm_2) && has(y.gate_exps) && d->sm_sum && !(has(y.ffn_norm) && fold);
        // quantized expert kernel (qml_tensor_moe_decode adds into h in place at its end): the shared expert's readers of h (its
        // input codes, the sigmoid gate) on this stream first, the rest (gate | up, codes, down, scale: from those codes) on the
        // second stream beside the router and the experts, joined before its output is added (the same kernels and bits;
        // RTX 4090 Qwen3.5-35B-A3B)
        const bool shq = shx && !shb && d->st2 && has(y.gate_exps) && !d->sm_sum && !has(y.ffn_pre_norm_2) && y.gate_exps.type != QML_TENSOR_T_MXFP8 &&
                         quantized(y.sh_gate) && quantized(y.sh_down);
        if (shq)
        {
            const uint32_t F = y.sh_gate.ne1;
            cudaStream_t keep = d->st;
            if ((r = quant(d, d->h, E, S, E, &y.ffn_norm)) != QML_TENSOR_OK ||
                (m.shared_expert == 2 && (r = mvq(d, y.sh_gate_inp, d->h, E, S, d->sh_s, 1, QML_TENSOR_MV_STORE, &y.ffn_norm)) != QML_TENSOR_OK))
                return d->rec_line = __LINE__, r;
            if (cudaEventRecord(d->ev_fork, d->st) != cudaSuccess || cudaStreamWaitEvent(d->st2, d->ev_fork, 0) != cudaSuccess)
                return d->rec_line = __LINE__, QML_TENSOR_E_CUDA;
            d->st = d->st2;
            r = mvq(d, y.sh_gate, d->h, E, S, d->act, F, m.ffn_act == 2 ? QML_TENSOR_MV_SITUGLU : QML_TENSOR_MV_SWIGLU, &y.ffn_norm, nullptr, &y.sh_up);
            if (r == QML_TENSOR_OK)
                r = quant(d, d->act, F, S, F, nullptr);
            if (r == QML_TENSOR_OK)
                r = mvq(d, y.sh_down, d->act, F, S, d->sh_o, E, QML_TENSOR_MV_STORE, nullptr);
            if (r == QML_TENSOR_OK && m.shared_expert == 2)
                r = sh_scale(d->sh_o, E, d->sh_s, S, E, d->st);
            d->st = keep;
            if (r != QML_TENSOR_OK || cudaEventRecord(d->ev_join, d->st2) != cudaSuccess)
                return d->rec_line = __LINE__, r != QML_TENSOR_OK ? r : QML_TENSOR_E_CUDA;
        }
        else if (shx)
        {
            shb = shb && cudaEventRecord(d->ev_fork, d->st) == cudaSuccess && cudaStreamWaitEvent(d->st2, d->ev_fork, 0) == cudaSuccess;
            cudaStream_t keep = d->st;
            if (shb)
                d->st = d->st2;
            r = shared_expert(d, y, S, l, lg_bf != nullptr);
            d->st = keep;
            if (r != QML_TENSOR_OK || (shb && cudaEventRecord(d->ev_join, d->st2) != cudaSuccess))
                return d->rec_line = __LINE__, r != QML_TENSOR_OK ? r : QML_TENSOR_E_CUDA;
        }
        // the layer's FFN by its kind (qml_runner_ffn_ops)
        ac.lg_bf = lg_bf, ac.shx = shx, ac.shb = &shb, ac.fmix = fmix;
        if ((r = qml_runner_ffn_ops(y.ffn_kind)->step(ac, l)) != QML_TENSOR_OK)
            return r;
        // gated multi-stream residual with the BF16 expert block: the experts' sum and the shared expert's output are added by the
        // mix (the same adds in the same order, two launches less); with the quantized expert kernel (shq: the experts already in
        // h) the shared expert's output alone (sm_sum NULL: add_b, the add ew_add did, one launch less)
        const bool madd = m.mhc_rank && !has(y.ffn_pre_norm_2) && has(y.gate_exps) && !pend && !has(y.steer) &&
                          (d->sm_sum || (shq && !has(y.ple_inp_gate) && !has(y.out_scale)));
        if ((shq && cudaStreamWaitEvent(d->st, d->ev_join, 0) != cudaSuccess && (r = QML_TENSOR_E_CUDA) != QML_TENSOR_OK) ||
            (shx && !madd && (r = ew_add(d->h, E, d->sh_o, E, S, E, d->st)) != QML_TENSOR_OK) || (r = steer_add(d, l, d->h, E, S, steer_sel)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        if (m.mhc_rank && !madd && has(y.gate_exps) && d->sm_sum && !has(y.ffn_pre_norm_2) && !pend)
            return d->rec_line = __LINE__, QML_TENSOR_E_ARG;              // (the experts' sum would be left out)
        // the FFN output into the residual by the layer's mix kind (qml_runner_mix_ops)
        ac.madd = madd;
        if ((r = qml_runner_mix_ops(y.mix_kind)->final(&ac, nullptr, l)) != QML_TENSOR_OK)
            return r;
        if (has(y.ple_inp_gate) && (r = ple_add(d, y, l, d->h, d->ple_x, d->ple_g, d->x, S, mm)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        if (m.mhc_n && has(y.ple_inp_gate) &&
            ((r = qml_tensor_mhc_mix(&site, d->st)) != QML_TENSOR_OK || (l + 1 == m.n_layer && (r = qml_tensor_mhc_route(&site, d->st)) != QML_TENSOR_OK)))
            return d->rec_line = __LINE__, r;
        if (has(y.out_scale) && post_y != &y && (r = out_scale(d, y, S)) != QML_TENSOR_OK)   // (post_y: with the add)
            return d->rec_line = __LINE__, r;
        return QML_TENSOR_OK;
    };
    d->e8_wait.clear();
    for (uint32_t l = m.layer_first; l < end_of(m); l++)
    {
        // SubFP4 products wait for the next layer's (attn_std_step): not when something else reads h between
        if (!d->e8_wait.empty() && (d->tap_out || !e8_step_ok(m, d->layers[l])) && (r = e8_flush(d)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        if ((r = layer_at(l)) != QML_TENSOR_OK)
            return r;
    }
    if ((r = e8_flush(d)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (post_y && (r = post_flush(nullptr, nullptr)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (end_of(m) < m.n_layer)                                  // a GPU before the last: h whole for the next one
        return pend ? ew_add(d->h, E, d->sm_sum, E, S, E, d->st) : QML_TENSOR_OK;
    // the final norm and int8 codes, then the logits (and Gemma's softcap); the plan's output layer reads bf16 rows
    const int nt = d->dec_dense && m.output.type == QML_TENSOR_T_BF16 ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32;
    // no final norm (the gated multi-stream residual): the output layer on the plan from the fp32 rows, with batch_invariant 0
    // up to k_dec_plan_rows rows on mvb_k (H200 Qwen4 248320 x 2048, us: plan 250 at 1 and 8 rows; mvb_k 245 at 8, 426 at 32)
    const bool out_plan = nt == QML_TENSOR_T_BF16 && (m.batch_invariant || S > dec_plan_rows());
    if (pend && quantized(m.output) && (r = ew_add(d->h, E, d->sm_sum, E, S, E, d->st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (!has(m.out_norm))
    {
        // no final norm (the gated multi-stream residual's final read)
        if ((quantized(m.output) && (r = quant(d, d->h, E, S, E, nullptr)) != QML_TENSOR_OK) ||
            (r = out_plan ? dec_mm(d, m.output, d->h, E, S, d->logits, m.n_vocab, QML_TENSOR_T_F32)
                                         : mvq(d, m.output, d->h, E, S, d->logits, m.n_vocab, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    else if (quantized(m.output))
    {
        if ((r = quant(d, d->h, E, S, E, &m.out_norm)) != QML_TENSOR_OK ||
            (r = mvq(d, m.output, d->h, E, S, d->logits, m.n_vocab, QML_TENSOR_MV_STORE, &m.out_norm)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
    }
    else if ((r = pend ? qml_tensor_add_rmsnorm(d->h, E, d->sm_sum, E, S, E, QML_PTR_CAST(const float *, m.out_norm.data), m.eps, d->x, E, nt, d->st)
                       : qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, m.out_norm.data), m.eps, d->x, E, nt, d->st)) != QML_TENSOR_OK ||
             (r = nt == QML_TENSOR_T_BF16 ? dec_mm(d, m.output, d->x, E, S, d->logits, m.n_vocab)
                                          : mv(d, m.output, d->x, E, S, d->logits, m.n_vocab, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (m.logit_softcap > 0.0f && (r = qml_tensor_softcap(d->logits, m.n_vocab, S, m.n_vocab, m.logit_softcap, d->st)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if (!draw || !m.mtp_layers)
        return QML_TENSOR_OK;
    // MTP: the tokens drawn from the logits, then the MTP layer at the same rows (its own KV) on the stack's last streams and
    // those tokens, its final read and the output layer into mtp_logits
    if (m.wide_n)                                                   // Mistral 5
        return (r = (*draw)()) != QML_TENSOR_OK ? (d->rec_line = __LINE__, r) : wide_mtp_step(ac, drawn);
    if (!m.mhc_rank)
    {
        // without the multi-stream residual (Qwen3.5 MoE): the stack's normed output and the drawn tokens into the layer's rows,
        // the layer, its final norm and the output layer (the experts' pending sum added to h first)
        if ((r = (*draw)()) != QML_TENSOR_OK || (pend && (r = ew_add(d->h, E, d->sm_sum, E, S, E, d->st)) != QML_TENSOR_OK) ||
            (r = mtp_fuse_plain(d, drawn, d->h, d->x, d->o, S)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        if ((r = layer_at(m.n_layer)) != QML_TENSOR_OK)
            return r;
        if (quantized(m.output))
        {
            if ((r = quant(d, d->h, E, S, E, &m.mtp_norm_out)) != QML_TENSOR_OK ||
                (r = mvq(d, m.output, d->h, E, S, d->mtp_logits, m.n_vocab, QML_TENSOR_MV_STORE, &m.mtp_norm_out)) != QML_TENSOR_OK)
                return d->rec_line = __LINE__, r;
        }
        else if ((r = qml_tensor_rmsnorm(d->h, E, S, E, QML_PTR_CAST(const float *, m.mtp_norm_out.data), m.eps, d->x, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
                 (r = mv(d, m.output, d->x, E, S, d->mtp_logits, m.n_vocab, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
            return d->rec_line = __LINE__, r;
        return QML_TENSOR_OK;
    }
    if ((r = (*draw)()) != QML_TENSOR_OK || (r = mtp_fuse(d, d->mb, drawn, d->h, d->x, S)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    if ((r = layer_at(m.n_layer)) != QML_TENSOR_OK)
        return r;
    // (a quantized output layer reads the rows' int8 codes: made here as for the stack's logits; GGUF qwen4exp's Q8_0 output
    // layer read the codes left by the layer before, and every proposal was wrong)
    if ((r = mhc_final(d, d->mb, d->h, S, m.mtp.out.norm, m.mtp.out.down, m.mtp.out.up)) != QML_TENSOR_OK ||
        (!out_plan && quantized(m.output) && (r = quant(d, d->h, E, S, E, nullptr)) != QML_TENSOR_OK) ||
        (r = out_plan ? dec_mm(d, m.output, d->h, E, S, d->mtp_logits, m.n_vocab, QML_TENSOR_T_F32)
                                     : mvq(d, m.output, d->h, E, S, d->mtp_logits, m.n_vocab, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
        return d->rec_line = __LINE__, r;
    return QML_TENSOR_OK;
}
} // namespace

//------------------------------------------------------------
//Func : wide_free
//  in: w — wide block rows (freed, cleared)
// out: none
//------------------------------------------------------------
static void wide_free(wide_rows_t & w)
{
    for (size_t i = 0; i < wide_rows_t::n_bufs; i++)
        cudaFree(w.all()[i]), w.all()[i] = nullptr;
    w.cap = 0;
}

//------------------------------------------------------------
//Func : wide_alloc
//Mistral 5: the wide blocks' rows for R rows (wide_rows_t), widths from the largest layer of each kind
//  in: d; R; w (out)
// out: false when the device memory is short
//------------------------------------------------------------
bool wide_alloc(const qml_runner * d, uint32_t R, wide_rows_t & w)
{
    const qml_runner_model_t & m = d->m;
    size_t CHw = 0, DIw = 0, Hw = 0, Hb = 0, QDw = 0, KDw = 0, Fw = 0, LT = 0, NE = 0;
    for (const qml_runner_layer_t & y : d->layers)
    {
        if (has(y.wq) && has(y.ssm_a))
            QDw = std::max<size_t>(QDw, y.wq.ne1), KDw = std::max<size_t>(KDw, y.wk.ne1), CHw = std::max<size_t>(CHw, y.wq.ne1 + y.wk.ne1 + y.wv.ne1),
            DIw = std::max<size_t>(DIw, y.ssm_z.ne1), Hw = std::max<size_t>(Hw, y.ssm_a.ne0), Hb = std::max<size_t>(Hb, y.ssm_beta.ne1);
        Fw = std::max<size_t>(std::max<size_t>(Fw, has(y.w_up) ? y.w_up.ne1 : 0), has(y.sh_up) ? y.sh_up.ne1 : 0);
        LT = std::max<size_t>(LT, has(y.latent_down) ? y.latent_down.ne1 : 0);
        NE = std::max<size_t>(NE, has(y.gate_inp) ? y.gate_inp.ne1 : 0);
    }
    const size_t SS = R, E = m.n_embd, ST = m.gdp_steps ? m.gdp_steps : 1;
    const size_t n[wide_rows_t::n_bufs] = { SS * m.wide_n * E, SS * E, SS * E, SS * E, SS * E, SS * E, SS * E, SS * CHw, SS * CHw, SS * (QDw + KDw),
                                            SS * ST * QDw, SS * KDw, SS * ST * DIw, SS * ST * Hw, SS * ST * Hw, SS * ST * DIw, SS * (DIw + Hw + Hb), SS * Hw, SS * Hb,
                                            SS * DIw, SS * Fw, SS * LT, SS * LT, SS * LT, SS * NE };   // (the order of wide_rows_t's fields)
    wide_free(w);
    bool ok = true;
    for (size_t i = 0; i < wide_rows_t::n_bufs && ok; i++)
        ok = cudaMalloc(&w.all()[i], std::max<size_t>(n[i], 1) * 4) == cudaSuccess;
    if (!ok)
        wide_free(w), cudaGetLastError();
    else
        w.cap = R;
    return ok;
}

//------------------------------------------------------------
//Func : relu2_layer_why
//a Nemotron-H layer (qml_runner_model_t.mamba_p): Mamba2 (attn kind mamba2) or attention without RoPE, then ReLU^2 experts
//with a gate-less shared expert, or no FFN
//  in: m; y; ad — the layer's attention shape
// out: NULL when the decode path takes it, else the reason
//------------------------------------------------------------
const char * relu2_layer_why(const qml_runner_model_t & m, const qml_runner_layer_t & y, const ldims_t & ad);
const char * relu2_layer_why(const qml_runner_model_t & m, const qml_runner_layer_t & y, const ldims_t & ad)
{
    const uint32_t E = m.n_embd;
    // a weight of n fp32 values in one piece (Mamba2's per-head and per-group vectors are 2-D in the GGUF)
    auto f32n = [](const qml_runner_w_t & w, uint64_t n) {
        return has(w) && w.type == QML_TENSOR_T_F32 && QML_CAST(uint64_t, w.ne0) * std::max(w.ne1, 1u) * std::max(w.ne2, 1u) == n &&
               (w.ne1 <= 1 || w.nb1 == 4ull * w.ne0);
    };
    if (y.mix_kind != QML_RUNNER_MIX_PLAIN || y.ffn_kind != QML_RUNNER_FFN_RELU2_MOE || !f32_ok(y.attn_norm, E))
        return "Nemotron-H layer kinds or attention norm";
    if (y.attn_kind == QML_RUNNER_ATTN_MAMBA2)
    {
        const auto & R = m.rec;
        const uint32_t H = R.Hv, G = R.Hk, N = R.S, P = m.mamba_p, DI = H * P, CH = DI + 2 * G * N;
        if (P != 64 || N != 128 || !G || H % G || DI % G || R.K < 2 || R.K > 8 || !y.conv_state || !y.ssm_state || !mv_ok(y.ssm_qkv, E) ||
            y.ssm_qkv.ne1 != CH || !mv_ok(y.ssm_z, E) || y.ssm_z.ne1 != DI || !mv_ok(y.ssm_alpha, E) || y.ssm_alpha.ne1 != H ||
            !f32_ok(y.ssm_conv1d, R.K) || y.ssm_conv1d.ne1 != CH || y.ssm_conv1d.nb1 != 4ull * R.K || (has(y.ssm_conv1d_b) && !f32n(y.ssm_conv1d_b, CH)) ||
            !f32n(y.ssm_dt_b, H) || !f32n(y.ssm_a, H) || !f32n(y.ssm_d, H) || !f32n(y.ssm_norm, DI) || !mv_ok(y.ssm_out, DI) || y.ssm_out.ne1 != E)
            return "Mamba2 weight type or shape (head width 64, state 128)";
    }
    else if (y.attn_kind != QML_RUNNER_ATTN_STD || y.rec || !mv_ok(y.wq, E) || y.wq.ne1 != ad.HQD || !mv_ok(y.wk, E) || y.wk.ne1 != ad.KVD ||
             !mv_ok(y.wv, E) || y.wv.ne1 != ad.KVD || !mv_ok(y.wo, ad.HQD) || y.wo.ne1 != E || has(y.bq) || has(y.bk) || has(y.bv) || has(y.q_norm) ||
             has(y.k_norm) || has(y.sinks) || y.swa || m.q_gate)
        return "attention weight type or shape";
    if (!has(y.up_exps))
        return has(y.ffn_norm) || has(y.w_up) || has(y.sh_up) ? "an FFN part without experts" : nullptr;
    if (!m.n_expert || !f32_ok(y.ffn_norm, E) || !f32_ok(y.gate_inp, E) || y.gate_inp.ne1 != m.n_expert || (has(y.exp_probs_b) && !f32n(y.exp_probs_b, m.n_expert)) ||
        !quantized(y.up_exps) || !quantized(y.down_exps) || !mv_ok(y.up_exps, E) || y.up_exps.ne2 != m.n_expert || !mv_ok(y.down_exps, y.up_exps.ne1) ||
        y.down_exps.ne1 != E || m.moe_act != 4 || m.shared_expert != 1 ||
        (has(y.sh_up) && (has(y.sh_gate) || !mv_ok(y.sh_up, E) || !mv_ok(y.sh_down, y.sh_up.ne1) || y.sh_down.ne1 != E)))
        return "ReLU^2 expert or shared expert weight type or shape";
    return nullptr;
}

//------------------------------------------------------------
//Func : wide_layer_why
//a Mistral 5 block's weights for wide_block_step: the residual's factors, the mixer (gated delta product: Q / K / V of whole
//heads in m.gdp_steps key and value rows, the conv over q | k | v, the decay, beta of a value head per step, the output's norm
//and gate; attention: the standard weights), the FFN (latent MoE with the shortcut, a dense clamped ReLU^2, or none)
//  in: m; y; ad — its attention dims
// out: NULL, or what is wrong
//------------------------------------------------------------
const char * wide_layer_why(const qml_runner_model_t & m, const qml_runner_layer_t & y, const ldims_t & ad)
{
    const uint32_t E = m.n_embd, n = m.wide_n;
    auto f2 = [&](const qml_runner_w_t & w, uint32_t a, uint32_t b) { return f32_ok(w, a) && w.ne1 == b; };
    if (y.mix_kind != QML_RUNNER_MIX_WIDE || y.rec || !f2(y.wide_read, n, 3) || !f2(y.wide_write, n, 2) || !f2(y.wide_retain, n, 2))
        return "wide residual factors of a block (f32 [3][streams] reads, [2][streams] writes and retains)";
    if (y.attn_kind == QML_RUNNER_ATTN_GDP)
    {
        const uint32_t H = has(y.ssm_a) ? y.ssm_a.ne0 : 0, st = m.gdp_steps;
        const uint32_t QD = has(y.wq) ? y.wq.ne1 : 0, KD = has(y.wk) ? y.wk.ne1 : 0, VD = has(y.wv) ? y.wv.ne1 : 0;
        const uint32_t Sk = H ? QD / H : 0, Sv = H ? VD / (H * st) : 0, CH = QD + KD + VD, DI = H * Sv;
        if (!H || H * (1 + st) % 2 || (Sk != 64 && Sk != 128) || Sv % 16 || !Sv || QD != H * Sk || KD != st * QD || VD != st * DI || !y.conv_state || !y.ssm_state ||
            !f32_ok(y.attn_norm, E) || !mv_ok(y.wq, E) || !mv_ok(y.wk, E) || !mv_ok(y.wv, E) || !mv_ok(y.ssm_z, E) || y.ssm_z.ne1 != DI ||
            !mv_ok(y.ssm_alpha, E) || y.ssm_alpha.ne1 != H || !mv_ok(y.ssm_beta, E) || y.ssm_beta.ne1 != H * st || !f2(y.ssm_conv1d, y.ssm_conv1d.ne0, CH) ||
            y.ssm_conv1d.ne0 < 2 || y.ssm_conv1d.ne0 > 8 || !f32_ok(y.ssm_a, H) || !f32_ok(y.ssm_dt_b, H) || !f32_ok(y.ssm_norm, DI) ||
            !mv_ok(y.ssm_out, DI) || y.ssm_out.ne1 != E)
            return "gated delta product weight type or shape";
    }
    else if (y.attn_kind != QML_RUNNER_ATTN_STD || !f32_ok(y.attn_norm, E) || ad.D % 64 || !m.HQ || !ad.HKV || m.HQ % ad.HKV || m.HQ / ad.HKV > 16 ||
             !mv_ok(y.wq, E) || y.wq.ne1 != ad.HQD || !mv_ok(y.wk, E) || y.wk.ne1 != ad.KVD || !mv_ok(y.wv, E) || y.wv.ne1 != ad.KVD ||
             !mv_ok(y.wo, ad.HQD) || y.wo.ne1 != E || m.q_gate || has(y.attn_gate) || has(y.q_norm) || has(y.k_norm))
        return "wide block attention weight type or shape";
    else if (m.idx_topk &&
             (ad.D != 256 || m.HQ / ad.HKV <= 8 || m.kv_dtype == QML_DTYPE_I8 || !mv_ok(y.idx_q_b, E) || !y.idx_weights.ne1 || y.idx_weights.ne1 > 8 || y.idx_q_b.ne1 != y.idx_weights.ne1 * 128 || !mv_ok(y.idx_k, E) ||
              y.idx_k.ne1 != 128 || !mv_ok(y.idx_weights, E) || E < k_idx_wat + 8 || !f32_ok(y.idx_k_norm, 128) || !f32_ok(y.idx_k_norm_b, 128) ||
              !f32_ok(y.idx_in_norm, E) || !f32_ok(y.idx_in_norm_b, E) || y.idx_off % 16 || y.idx_off + 144 > m.bpt))
        return "sparse attention indexer weight type or shape (up to 8 heads of 128 values), or the KV rows' dtype";
    if (y.ffn_kind == QML_RUNNER_FFN_LATENT_MOE)
    {
        const uint32_t LT = has(y.latent_down) ? y.latent_down.ne1 : 0, NE = has(y.gate_inp) ? y.gate_inp.ne1 : 0;
        if (!LT || !NE || NE != m.n_expert || !m.top_k || m.top_k > NE || !f32_ok(y.ffn_norm, E) || !f32_ok(y.shortcut_norm, E) || !mv_ok(y.latent_down, E) ||
            !mv_ok(y.latent_up, LT) || y.latent_up.ne1 != E || !f32_ok(y.latent_norm, LT) || !mv_ok(y.gate_inp, E) || !f32_ok(y.exp_probs_b, NE) ||
            !mv_ok(y.up_exps, LT) || y.up_exps.ne2 != NE || !mv_ok(y.down_exps, y.up_exps.ne1) || y.down_exps.ne1 != LT || y.down_exps.ne2 != NE ||
            !mv_ok(y.sh_up, E) || !mv_ok(y.sh_down, y.sh_up.ne1) || y.sh_down.ne1 != E)
            return "latent MoE weight type or shape";
    }
    else if (y.ffn_kind != QML_RUNNER_FFN_DENSE)
        return "wide block FFN kind";
    else if (has(y.w_up) && (!f32_ok(y.ffn_norm, E) || !mv_ok(y.w_up, E) || !mv_ok(y.w_down, y.w_up.ne1) || y.w_down.ne1 != E || has(y.w_gate)))
        return "wide block dense FFN weight type or shape";
    return nullptr;
}

//------------------------------------------------------------
//Func : qml_runner_supported
//stage 1: standard layers with the weights the kernels read
//  in: m; why, why_len
// out: 1 / 0 (reason in why)
//------------------------------------------------------------
int qml_runner_supported(const qml_runner_model_t * m, char * why, size_t why_len)
{
    if (!m || !m->layers || !m->n_layer || !m->pool || !m->n_slots || !m->max_rows)
        return why_set(why, why_len, "no model or KV pool");
    const uint32_t E = m->n_embd;
    auto head_ok = [&](const ldims_t & a) {
        if (m->mla_lat)                                    // latent attention: latent 512 | rope part 64, one KV head, up to 32 heads
            return m->mla_lat == 512 && a.D == 576 && a.n_rot == 64 && a.HKV == 1 && m->HQ && mla_groups_of(*m) && m->mla_nope && m->mla_dv;
        return (a.D == 64 || a.D == 128 || a.D == 256 || a.D == 512) && m->HQ && a.HKV && m->HQ % a.HKV == 0 && m->HQ / a.HKV <= 16 && a.n_rot &&
               a.n_rot % 2 == 0 && a.n_rot <= a.D;
    };
    {
        qml_runner_layer_t none{};
        if (!head_ok(dims_of(*m, none)))
            return why_set(why, why_len, "head layout (head width 64, 128, 256 or 512, query heads per KV head dividing 16)");
    }
    if (m->logit_softcap < 0.0f)
        return why_set(why, why_len, "logit softcap");
    // an MTP check keeps the states after the token row at the rows read and after the draft row at the rows written
    bool stateful = m->ple_kind == QML_TENSOR_PLE_NGRAM;
    for (uint32_t l = 0; l < m->n_layer; l++)
        stateful = stateful || m->layers[l].rec;
    if (m->mtp_layers && stateful && !m->rs_half)
        return why_set(why, why_len, "MTP layers with recurrent or n-gram states need them in two halves (rs_half)");
    if (m->moe_act > 4 || (m->moe_act == 1 && !(m->act_limit > 0.0f)) ||
        ((m->moe_act == 3 || m->ffn_act == 2) && (!(m->act_beta > 0.0f) || !(m->act_value_beta > 0.0f))) || m->ffn_act > 3 || (m->ring && (!m->window || m->ring <= m->window || m->ring % 64)))
        return why_set(why, why_len, "expert activation or sliding-window ring");
    // gated multi-stream residual (Qwen4): no final norm, the streams' final read (mhc_out) instead; the layers have no input norms
    const uint32_t NE = m->mhc_n * E, RK = m->mhc_rank;
    auto bf_ok = [](const qml_runner_w_t & w, uint32_t k, uint32_t n) { return w.type == QML_TENSOR_T_BF16 && w.ne0 == k && w.ne1 == n; };
    // the gated hyper-connection weights: bf16, or Q8_0R rows (compute capability 8.x) of 256-value spans
    auto hc_ok = [&](const qml_runner_w_t & w, uint32_t k, uint32_t n) { return bf_ok(w, k, n) || (w.type == QML_TENSOR_T_Q8_0R && w.ne0 == k && w.ne1 == n && k % 256 == 0); };
    auto norm_ok = [&](const qml_runner_w_t & w) { return RK ? !has(w) : f32_ok(w, E); };
    // the token table is only looked up (qml_tensor_embed_rows), so it may also be IQ4_NL (unsloth Qwen4 UD-Q4_K_XL)
    const bool tok_ok = mv_ok(m->tok_embd, E) || (m->tok_embd.type == QML_TENSOR_T_IQ4_NL && m->tok_embd.data && m->tok_embd.ne0 == E && E % 32 == 0);
    if (!tok_ok || !mv_ok(m->output, E) || m->output.ne1 != m->n_vocab || !norm_ok(m->out_norm))
        return why_set(why, why_len, "embedding / output weight type or shape");
    if (RK && (m->mhc_n < 2 || m->mhc_n > 8 || RK % 32 || !f32_ok(m->mhc_out.norm, NE) || !hc_ok(m->mhc_out.down, NE, RK) || !hc_ok(m->mhc_out.up, RK, NE) ||
               m->mhc_out.up.type != m->mhc_out.down.type))
        return why_set(why, why_len, "gated multi-stream residual's final read (type or shape)");
    if (m->ple_kind == QML_TENSOR_PLE_NGRAM && (!RK || m->ple_ngram < 2 || m->ple_ngram > 8 || !m->ple_heads || !ple_width(*m)))
        return why_set(why, why_len, "per-layer embedding of kind ngram (n-gram size, tables, residual streams)");
    if (m->layers_gen && !f32_ok(m->out_norm_gen, E))
        return why_set(why, why_len, "generation layers' final norm");
    if (m->theta_scale_hw > 0.0f && (!m->neox || (m->D - m->n_rot) % 4 || m->mla_lat))
        return why_set(why, why_len, "RoPE THW: NEOX pairs, the dims past n_rot in two even quarters");
    if (m->n_expert && (m->n_expert > 512 || !m->top_k || m->top_k > 32 || m->gating > QML_TENSOR_MOE_SIGMOID_LOGIT ||
                        (m->n_expert_groups > 1 && (m->n_expert_groups > 32 || m->n_expert % m->n_expert_groups || !m->n_group_used ||
                                                    m->n_group_used > m->n_expert_groups))))
        return why_set(why, why_len, "expert routing (at most 512 experts, 32 selected, 32 groups)");
    if (m->n_embd_per_layer && (m->n_embd_per_layer % 32 || !mv_ok(m->ple_tok_embd, m->n_layer * m->n_embd_per_layer) || m->ple_tok_embd.ne1 != m->n_vocab ||
                                !mv_ok(m->ple_model_proj, E) || m->ple_model_proj.ne1 != m->n_layer * m->n_embd_per_layer ||
                                !f32_ok(m->ple_proj_norm, m->n_embd_per_layer)))
        return why_set(why, why_len, "per-layer embeddings (type or shape)");
    // KV rows of codes and scales (kv_dtype QML_DTYPE_I8): the decode kernel that reads them sums in any order and takes head
    // width 128 with at most 8 KV heads and 8 query heads per KV head; attention layers of the model's one shape only
    if (m->kv_dtype == QML_DTYPE_I8)
    {
        if (m->batch_invariant)
            return why_set(why, why_len, "KV dtype int8 with batch_invariant on (its decode attention sums in any order)");
        if (m->mla_lat || m->q_gate || m->ring || m->layers_gen || m->D != 128 || !m->HKV || m->HKV > 8 || m->HQ % m->HKV || m->HQ / m->HKV > 8)
            return why_set(why, why_len, "KV dtype int8: head width 128, at most 8 KV heads and 8 query heads per KV head, no latent attention, output gate, "
                                         "sliding-window ring or generation layers");
        for (uint32_t l = 0; l < m->n_layer; l++)
        {
            const qml_runner_layer_t & y = m->layers[l];
            const ldims_t ad = dims_of(*m, y);
            if (y.rec || y.swa || y.ring_k || has(y.sinks) || ad.D != m->D || ad.HKV != m->HKV)
                return why_set(why, why_len, "KV dtype int8: a recurrent or sliding-window layer, sinks, or a layer of another head shape");
        }
    }
    // Mistral 5: the wide residual's model fields (wide_block_step)
    if (m->wide_n && (m->wide_n > 8 || !f32_ok(m->wide_out, m->wide_n) || !m->gdp_steps || m->gdp_steps > 8 || !(m->act_clamp > 0.0f) ||
                      m->layers_gen))
        return why_set(why, why_len, "wide residual: streams, final read, delta product steps or clamp (no generation layers)");
    if (m->wide_n && m->mtp_layers)
    {
        const qml_runner_layer_t & y = m->layers[m->n_layer];
        const uint32_t E5 = m->n_embd;
        if (!m->rs_half || !mv_ok(m->mtp.fc_hidden, 2 * E5) || m->mtp.fc_hidden.ne1 != E5 || !f32_ok(m->mtp.norm_embd, E5) || !f32_ok(m->mtp.norm_hidden, E5) ||
            !f32_ok(m->mtp_norm_out, E5) || y.attn_kind != QML_RUNNER_ATTN_STD || y.ffn_kind != QML_RUNNER_FFN_LATENT_MOE || !f32_ok(y.attn_norm, E5) ||
            !f32_ok(y.ffn_norm, E5) || !f32_ok(y.latent_norm, y.latent_down.ne1) || !f32_ok(y.exp_probs_b, m->n_expert))
            return why_set(why, why_len, "Mistral 5's MTP layer: weights, or the states in two halves (rs_half)");
    }
    for (uint32_t l = 0; l < m->n_layer; l++)
    {
        const qml_runner_layer_t & y = m->layers[l];
        const ldims_t ad = dims_of(*m, y);
        const uint32_t HQD = ad.HQD, KVD = ad.KVD;
        if (m->mamba_p)
        {
            const char * bad = !y.rec && !head_ok(ad) ? "head layout (head width 64, 128, 256 or 512, query heads per KV head dividing 16)"
                                                      : relu2_layer_why(*m, y, ad);
            if (bad)
                return why_set(why, why_len, bad);
            continue;
        }
        if (m->wide_n || y.mix_kind == QML_RUNNER_MIX_WIDE)
        {
            const char * bad = wide_layer_why(*m, y, ad);
            if (bad)
                return why_set(why, why_len, bad);
            continue;
        }
        if (!y.rec && !head_ok(ad))
            return why_set(why, why_len, "head layout (head width 64, 128, 256 or 512, query heads per KV head dividing 16)");
        if (has(y.out_scale) && !f32_ok(y.out_scale, 1))
            return why_set(why, why_len, "layer output scale");
        if (has(y.ple_inp_gate) != (m->n_embd_per_layer != 0) ||
            (m->n_embd_per_layer && (!mv_ok(y.ple_inp_gate, E) || y.ple_inp_gate.ne1 != m->n_embd_per_layer || !mv_ok(y.ple_proj, m->n_embd_per_layer) ||
                                     y.ple_proj.ne1 != E || !f32_ok(y.ple_post_norm, E))))
            return why_set(why, why_len, "per-layer embedding weight type or shape");
        // shared expert: only as the model spec names it, gate / up / down of one width, the gate a row of E
        // Amazon Ergo: a shared expert without a gate (normed by ffn_post_norm_1), the blend weights, the experts' output norms
        if (m->ergo && ((has(y.sh_up) && (!mv_ok(y.sh_up, E) || !mv_ok(y.sh_down, y.sh_up.ne1) || y.sh_down.ne1 != E || !f32_ok(y.ffn_post_norm_1, E))) ||
                        !f32_ok(y.res_attn, E) || !f32_ok(y.res_ffn, E) || !has(y.attn_post_norm) || !has(y.ffn_post_norm) ||
                        (has(y.up_exps) && (!f32_ok(y.exp_out_norm, E) || y.exp_out_norm.ne1 != m->n_expert))))
            return why_set(why, why_len, "Ergo shared expert, blend or expert output norm (type or shape)");
        if (!m->ergo && (has(y.sh_up) != (m->shared_expert != 0 && has(y.sh_gate)) || m->shared_expert > 2) ||
            (!m->ergo && has(y.sh_up) && (!mv_ok(y.sh_gate, E) || !mv_ok(y.sh_up, E) || y.sh_up.ne1 != y.sh_gate.ne1 || !mv_ok(y.sh_down, y.sh_gate.ne1) ||
                              y.sh_down.ne1 != E || (m->shared_expert == 2 && (!mv_ok(y.sh_gate_inp, E) || y.sh_gate_inp.ne1 != 1)))))
            return why_set(why, why_len, "shared expert weights (type, shape) or the model spec's shared_expert");
        // multi-stream residual: both sites' selectors (F32 or BF16 weights, f32 biases, scales and mix value); a latent
        // attention layer's output gate
        if (RK)
        {
            for (const auto * t : { &y.mhc_attn, &y.mhc_ffn })
                if (!f32_ok(t->norm, NE) || !hc_ok(t->down, NE, RK) || !hc_ok(t->up, RK, NE) || !hc_ok(t->inj, NE, m->mhc_n) ||
                    t->up.type != t->down.type || t->inj.type != t->down.type)   // read as one type (qml_tensor_mhc_t.w_type)
                    return why_set(why, why_len, "gated multi-stream residual weight type or shape");
            const uint32_t PW = QML_CAST(uint32_t, ple_width(*m));
            if (has(y.ple_table) && ((y.ple_table.type != QML_TENSOR_T_BF16 && y.ple_table.type != QML_TENSOR_T_F16 && y.ple_table.type != QML_TENSOR_T_F32 && y.ple_table.type != QML_TENSOR_T_Q8_0 &&
                                      y.ple_table.type != QML_TENSOR_T_IQ4_NL && y.ple_table.type != QML_TENSOR_T_Q4_0) || !bf_ok(y.ple_key, PW, NE) ||
                                     !bf_ok(y.ple_value, PW, E) || !f32_ok(y.ple_key_norm, NE) || !f32_ok(y.ple_query_norm, NE) ||
                                     !f32_ok(y.ple_conv_norm, NE) || y.ple_conv.type != QML_TENSOR_T_F32 || y.ple_conv.ne1 * y.ple_conv.ne2 != NE ||
                                     y.ple_conv.ne0 < 2 || y.ple_conv.ne0 > 8 || !y.ple_hist || !y.ple_conv_state || !y.ple_mult))
                return why_set(why, why_len, "per-layer embedding of kind ngram: weight type or shape");
        }
        else if (m->mhc_n)
        {
            const uint32_t n = m->mhc_n;
            for (const auto * t : { &y.mhc_attn, &y.mhc_ffn })
                if (n < 2 || n > 8 || (t->w_pre.type != QML_TENSOR_T_F32 && t->w_pre.type != QML_TENSOR_T_BF16) || t->w_post.type != t->w_pre.type ||
                    t->w_res.type != t->w_pre.type || t->w_pre.ne0 != NE || t->w_pre.ne1 != n || t->w_post.ne0 != NE || t->w_post.ne1 != n ||
                    t->w_res.ne0 != NE || t->w_res.ne1 != (n - 1) * (n - 1) || !f32_ok(t->b_pre, n) || !f32_ok(t->b_post, n) ||
                    !f32_ok(t->b_res, (n - 1) * (n - 1)) || !f32_ok(t->s_pre, 1) || !f32_ok(t->s_post, 1) || !f32_ok(t->s_res, 1) || !f32_ok(t->mix, 1))
                    return why_set(why, why_len, "multi-stream residual weight type or shape");
        }
        if (has(y.attn_gate) && (y.rec || !m->mla_lat || !mv_ok(y.attn_gate, E) || y.attn_gate.ne1 != m->HQ * m->mla_dv))
            return why_set(why, why_len, "latent attention output gate type or shape");
        if (has(y.steer) && !f32_ok(y.steer, E))
            return why_set(why, why_len, "steer vector type or shape");
        if (y.rec)
        {
            // gated delta net: the kernels' shapes (head dim 64 or 128, conv width 2 .. 8), the weights' types and shapes
            const auto & R = m->rec;
            const uint32_t DI = R.Hv * R.S, CH = DI + 2 * R.Hk * R.S;
            if ((R.S != 64 && R.S != 128) || !R.Hk || !R.Hv || R.Hv % R.Hk || R.K < 2 || R.K > 8 || R.head_map > 1 || !y.conv_state ||
                !y.ssm_state || !norm_ok(y.attn_norm) || !norm_ok(y.ffn_norm) || !mv_ok(y.ssm_qkv, E) || y.ssm_qkv.ne1 != CH ||
                !mv_ok(y.ssm_z, E) || y.ssm_z.ne1 != DI || !mv_ok(y.ssm_beta, E) ||
                y.ssm_beta.ne1 != R.Hv || !f32_ok(y.ssm_conv1d, R.K) || y.ssm_conv1d.ne1 != CH || y.ssm_conv1d.nb1 != 4ull * R.K ||
                !f32_ok(y.ssm_a, R.Hv) || !f32_ok(y.ssm_norm, R.S) || !mv_ok(y.ssm_out, DI) || y.ssm_out.ne1 != E ||
                // one decay per value head (ssm_alpha), or one per key channel through two projections and a write gate (Raon-1)
                (R.decay_rank ? !mv_ok(y.ssm_decay_a, E) || y.ssm_decay_a.ne1 != R.decay_rank || !mv_ok(y.ssm_decay_b, R.decay_rank) ||
                                    y.ssm_decay_b.ne1 != DI || !mv_ok(y.ssm_write, E) || y.ssm_write.ne1 != R.Hv || !f32_ok(y.ssm_dt_b, DI) ||
                                    R.Hk != R.Hv || !(R.floor < 0.0f)
                              : !mv_ok(y.ssm_alpha, E) || y.ssm_alpha.ne1 != R.Hv || !f32_ok(y.ssm_dt_b, R.Hv)))
                return why_set(why, why_len, "gated delta net weight type or shape");
        }
        else if (m->mla_lat)
        {
            // latent attention: Q plain or low-rank, latent | rope part, k_b / v_b per head, wo from each head's V; no Q / K / V
            // weights, biases, head norms, sinks, window or output gate
            const uint32_t lat = m->mla_lat, VD = m->HQ * m->mla_dv;
            const bool q_ok = has(y.wq) ? mv_ok(y.wq, E) && y.wq.ne1 == ad.QD && !has(y.wq_a)
                                        : mv_ok(y.wq_a, E) && f32_ok(y.q_a_norm, y.wq_a.ne1) && mv_ok(y.wq_b, y.wq_a.ne1) && y.wq_b.ne1 == ad.QD;
            if (!f32_ok(y.attn_norm, E) || !f32_ok(y.ffn_norm, E) || !q_ok || !mv_ok(y.wkv_a, E) || y.wkv_a.ne1 != ad.D || !f32_ok(y.kv_a_norm, lat) ||
                !head_mv_ok(y.wk_b, m->mla_nope, lat, m->HQ) || !head_mv_ok(y.wv_b, lat, m->mla_dv, m->HQ) || !mv_ok(y.wo, VD) || y.wo.ne1 != E ||
                has(y.wk) || has(y.wv) || has(y.bq) || has(y.bk) || has(y.bv) || has(y.bo) || has(y.q_norm) || has(y.k_norm) || has(y.q_norm_hw) || has(y.k_norm_hw) ||
                has(y.sinks) || y.swa || m->q_gate || has(y.attn_post_norm))
                return why_set(why, why_len, "latent attention weight type or shape");
        }
        else if (!norm_ok(y.attn_norm) || !norm_ok(y.ffn_norm) || !mv_ok(y.wq, E) || y.wq.ne1 != (m->q_gate ? 2 : 1) * HQD ||
            (has(y.wk) ? !mv_ok(y.wk, E) || y.wk.ne1 != KVD : !l || m->q_gate || has(y.wv) || has(y.bk) || has(y.bv) || has(y.k_norm)) ||
            (has(y.wv) && (!mv_ok(y.wv, E) || y.wv.ne1 != KVD)) || (!has(y.wv) && (m->q_gate || has(y.bv))) || !mv_ok(y.wo, HQD) || y.wo.ne1 != E)
            return why_set(why, why_len, "attention weight type or shape");
        // RoPE THW: each half of a head has its own norm ([D / 2] weights each), a second-half norm only beside a first-half one
        const uint32_t qn = has(y.q_norm_hw) ? ad.D / 2 : ad.D, kn = has(y.k_norm_hw) ? ad.D / 2 : ad.D;
        if ((has(y.q_norm_hw) && (!has(y.q_norm) || !f32_ok(y.q_norm_hw, qn))) || (has(y.k_norm_hw) && (!has(y.k_norm) || !f32_ok(y.k_norm_hw, kn))) ||
            (has(y.q_norm) && !f32_ok(y.q_norm, qn)) || (has(y.k_norm) && !f32_ok(y.k_norm, kn)) || (has(y.bq) && !f32_ok(y.bq, HQD)) ||
            (has(y.bk) && !f32_ok(y.bk, KVD)) || (has(y.bv) && !f32_ok(y.bv, KVD)) || (has(y.bo) && !f32_ok(y.bo, E)) ||
            (has(y.sinks) && !f32_ok(y.sinks, m->HQ)))
            return why_set(why, why_len, "head norm, bias or sink shape");
        if (y.swa && (!m->window || (y.ring_k && (!m->ring || !y.ring_v || y.ring_rb < QML_CAST(uint64_t, KVD) * 2 || y.ring_rb % 16))))
            return why_set(why, why_len, "sliding-window layer without a window or with a ring of another layout");
        if (has(y.gate_exps))
        {
            if (!m->n_expert || !f32_ok(y.gate_inp, E) || y.gate_inp.ne1 != m->n_expert || (has(y.gate_inp_b) && !f32_ok(y.gate_inp_b, m->n_expert)) ||
                (has(y.exp_probs_b) && !f32_ok(y.exp_probs_b, m->n_expert)) || !has(y.up_exps) || !has(y.down_exps) ||
                y.gate_exps.type != y.up_exps.type || !mv_ok(y.gate_exps, E) || !mv_ok(y.up_exps, E) || y.gate_exps.ne2 != m->n_expert ||
                ((!quantized(y.gate_exps) || !quantized(y.down_exps)) && !float_exps(*m)) ||
                ((y.gate_exps.type == QML_TENSOR_T_MXFP8 || y.down_exps.type == QML_TENSOR_T_MXFP8) && !mx_exps(*m)) ||
                !mv_ok(y.down_exps, y.gate_exps.ne1) || y.down_exps.ne1 != E ||
                (has(y.gate_exps_b) && (!f32_ok(y.gate_exps_b, y.gate_exps.ne1) || y.gate_exps_b.ne1 != m->n_expert || y.gate_exps_b.nb1 != 4ull * y.gate_exps.ne1)) ||
                (has(y.up_exps_b) && (!f32_ok(y.up_exps_b, y.gate_exps.ne1) || y.up_exps_b.ne1 != m->n_expert || y.up_exps_b.nb1 != 4ull * y.gate_exps.ne1)) ||
                (has(y.down_exps_b) && (!f32_ok(y.down_exps_b, E) || y.down_exps_b.ne1 != m->n_expert || y.down_exps_b.nb1 != 4ull * E)) ||
                (has(y.down_exps_s) && !f32_ok(y.down_exps_s, m->n_expert)) ||
                (has(y.gscale_exps) && (!f32_ok(y.gscale_exps, m->n_expert) || y.gscale_exps.ne1 != 3 || y.gscale_exps.nb1 != 4ull * m->n_expert)) ||
                ((y.gate_exps.type == QML_TENSOR_T_NVFP4 || y.up_exps.type == QML_TENSOR_T_NVFP4 || y.down_exps.type == QML_TENSOR_T_NVFP4) &&
                 (!has(y.gscale_exps) || m->moe_act > 1 || has(y.ffn_pre_norm_2))))
                return why_set(why, why_len, "expert weight type or shape");
            // Gemma 4: the dense FFN beside the experts, its norms, the router's input scale, the GELU gate
            if (has(y.ffn_pre_norm_2) &&
                (m->moe_act != 2 || !m->ffn_act || !f32_ok(y.ffn_pre_norm_2, E) || !f32_ok(y.ffn_post_norm_1, E) || !f32_ok(y.ffn_post_norm_2, E) ||
                 !f32_ok(y.gate_inp_s, E) || !f32_ok(y.ffn_post_norm, E) || !mv_ok(y.w_gate, E) || !mv_ok(y.w_up, E) || y.w_gate.type != y.w_up.type ||
                 y.w_up.ne1 != y.w_gate.ne1 || !mv_ok(y.w_down, y.w_gate.ne1) || y.w_down.ne1 != E || has(y.sh_up)))
                return why_set(why, why_len, "Gemma 4 dense FFN beside the experts (weights, norms, router scale)");
        }
        else if (m->ergo ? !mv_ok(y.w_up, E) || !mv_ok(y.w_down, y.w_up.ne1) || y.w_down.ne1 != E
                         : !mv_ok(y.w_gate, E) || !mv_ok(y.w_up, E) || y.w_gate.type != y.w_up.type || y.w_up.ne1 != y.w_gate.ne1 ||
                               !mv_ok(y.w_down, y.w_gate.ne1) || y.w_down.ne1 != E)
            return why_set(why, why_len, "FFN weight type or shape");
    }
    return 1;
}

namespace
{
//------------------------------------------------------------
//Func : step_seqs_of
//the most sequences one decode step (one graph) takes: the attention's sequences where every kernel of the step takes
//that many rows (record's branches: every layer's Q, K, V and O on the plan, BF16 experts on tensor cores, the output layer
//on the plan), else the rows of the matvec and int8 expert kernels (QML_TENSOR_MV_MAX_S)
//  in: d — its buffers made (dec_qkv, sm_sum, dec_dense)
// out: sequences, at most max_seqs
//------------------------------------------------------------
uint32_t step_seqs_of(const qml_runner * d)
{
    const qml_runner_model_t & m = d->m;
    bool wide = !m.n_embd_per_layer && !m.mla_lat && !(m.logit_softcap > 0.0f) && d->dec_dense && m.output.type == QML_TENSOR_T_BF16 && d->sm_sum;
    for (uint32_t l = 0; l < m.n_layer && wide; l++)
    {
        const qml_runner_layer_t & y = d->layers[l];
        wide = !y.rec && l < d->dec_qkv.size() && d->dec_qkv[l] && has(y.gate_exps) && !has(y.ffn_pre_norm_2) && !(m.shared_expert && has(y.sh_up)) &&
               !has(y.ple_inp_gate) && !has(y.out_scale);
    }
    // Qwen4 on compute capability 10.x, batch_invariant 0: the plans, the device kind's site, routing, the BF16 expert block and the
    // recurrence take k_rec_step_rows rows (an MTP check of 64 sequences in one step, not two)
    if (is_cc10() && !m.batch_invariant && m.mhc_rank && m.rec.S && !m.rec.decay_rank && !m.mla_lat && !m.ergo && !m.mamba_p && !m.wide_n && !m.n_embd_per_layer &&
        d->dec_dense && d->sm_sum && d->sm_mma && m.output.type == QML_TENSOR_T_BF16)
        return std::min<uint32_t>(d->max_seqs, k_rec_step_rows);
    return std::min<uint32_t>(d->max_seqs, wide ? QML_ATTENTION_SEQS_MAX : QML_TENSOR_MV_MAX_S);
}
bool pf_grow(qml_runner * d, uint32_t T);   // (below: the prefill buffers; qml_runner_create grows them first for --expert-host)
bool pf_long(qml_runner * d, uint32_t T);   // (below: the long passes' objects, the one-call block among them)
void pf_release(qml_runner * d);            // (below: the pass buffers freed, m.expert_lend_pass)
qml_status_t xlend_set(qml_runner * d, uint32_t user, bool lend);   // (below: the cache's last slots lent while a user wants them)
qml_status_t pf_ws_grow(qml_runner * d, uint32_t T, const std::vector<qml_tensor_seq_pos_t> & ap, const std::vector<qml_tensor_seq_pos_t> & apc,
                          const qml_runner_rows_t * rows, uint32_t n_rows, bool upto);
// Amazon Ergo's routed experts of a pass (pf_ergo_ffn) by the one-call block: tokens a call, and experts expanded at a time
// (qml_tensor_moe_ffn_t.chunk_experts; Ergo's bf16 experts are 64 MiB a matrix: 16 take 1 GiB); the block's X / C rows
// are one row group's (16,384 rows: qml_tensor_moe_reserve of k_pf_ergo_resv tokens), whatever the tokens of the call
constexpr uint32_t k_pf_ergo_rows = 8192, k_pf_ergo_chunk = 16, k_pf_ergo_resv = 1024;
} // namespace

//------------------------------------------------------------
//Func : st2_plans
//the merged weights of k_st2_plan_rows (dec_ab, dec_sh) and their plans, each number of rows' algorithm chosen here, outside any
//graph capture. A layer whose weights do not fit the form keeps its kernels. dec_fixed: the shared experts' weights alone, no plans
//  in: d — its layers and step buffers made; S — most rows of a step
// out: true, false at a failed allocation or call
//------------------------------------------------------------
bool st2_plans(qml_runner * d, uint32_t S)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, Hv = m.rec.Hv, R = std::min(S, k_rec_step_rows);
    const uint64_t row = QML_CAST(uint64_t, E) * 2;
    const auto fits = [&](const qml_runner_w_t & w, uint32_t n) { return has(w) && w.type == QML_TENSOR_T_BF16 && w.ne0 == E && w.ne1 == n && w.nb1 == row; };
    d->dec_ab.assign(m.n_layer, nullptr), d->dec_sh.assign(m.n_layer, nullptr);
    uint32_t F = 0;
    int ab = -1, sh = -1;                                     // a layer of each form
    for (uint32_t l = 0; l < m.n_layer; l++)
    {
        const qml_runner_layer_t & y = d->layers[l];
        char * p = nullptr;
        if (!d->dec_fixed && y.rec && is_plan_rec(d, y, R) && Hv && fits(y.ssm_alpha, Hv) && fits(y.ssm_beta, Hv))
        {
            if (cudaMalloc(&p, 2 * Hv * row) != cudaSuccess)
                return false;
            d->dec_ab[l] = p, ab = QML_CAST(int, l);
            if (cudaMemcpy(p, y.ssm_alpha.data, Hv * row, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                cudaMemcpy(p + Hv * row, y.ssm_beta.data, Hv * row, cudaMemcpyDeviceToDevice) != cudaSuccess)
                return false;
        }
        const uint32_t f = has(y.sh_gate) ? y.sh_gate.ne1 : 0;
        if (m.shared_expert == 2 && m.ffn_act == 0 && f && f % 8 == 0 && (!F || f == F) && !has(y.ffn_norm) && fits(y.sh_gate, f) && fits(y.sh_up, f) &&
            has(y.sh_gate_inp) && y.sh_gate_inp.ne0 == E && y.sh_gate_inp.ne1 == 1 && !quantized(y.sh_gate_inp) && y.sh_down.type == QML_TENSOR_T_BF16 && y.sh_down.ne0 == f && y.sh_down.ne1 == E && y.sh_down.nb1 == QML_CAST(uint64_t, f) * 2 &&
            QML_PTR_CAST(uintptr_t, y.sh_down.data) % 16 == 0)
        {
            F = f;
            if (cudaMalloc(&p, (2 * F + 8) * row) != cudaSuccess)
                return false;
            d->dec_sh[l] = p, sh = QML_CAST(int, l);
            if (cudaMemset(p, 0, (2 * F + 8) * row) != cudaSuccess || cudaMemcpy(p, y.sh_gate.data, F * row, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                cudaMemcpy(p + F * row, y.sh_up.data, F * row, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                qml_tensor_dequant_bf16(y.sh_gate_inp.type, y.sh_gate_inp.data, y.sh_gate_inp.nb1, 1, E, p + 2 * F * row, d->st) != QML_TENSOR_OK)
                return false;
        }
    }
    if (ab < 0 && sh < 0)
        return true;
    if ((sh >= 0 && cudaMalloc(&d->sh_gu, QML_CAST(size_t, S) * (2 * F + 8) * 4) != cudaSuccess))
        return false;
    if (d->dec_fixed)
        return cudaStreamSynchronize(d->st) == cudaSuccess;
    if (qml_tensor_dense_create(S, &d->dec_dense2) != QML_TENSOR_OK)
        return false;
    qml_tensor_dense_by_rows(d->dec_dense2);
    cudaStream_t keep = d->st;
    d->st = d->st2;
    bool ok = true;
    for (uint32_t r = k_st2_plan_rows + 1; ok && r <= R; r++)
        ok = (ab < 0 || dec_mm(d, qml_runner_w_t{ QML_TENSOR_T_BF16, d->dec_ab[ab], row, 0, E, 2 * Hv, 1 }, d->x, E, r, d->r_ab, 2 * Hv) == QML_TENSOR_OK) &&
             (sh < 0 || (dec_mm(d, qml_runner_w_t{ QML_TENSOR_T_BF16, d->dec_sh[sh], row, 0, E, 2 * F + 8, 1 }, d->x, E, r, d->sh_gu, 2 * F + 8) == QML_TENSOR_OK &&
                         dec_mm(d, d->layers[sh].sh_down, d->act, F, r, d->sh_o, E) == QML_TENSOR_OK)) &&
             cudaStreamSynchronize(d->st2) == cudaSuccess;
    d->st = keep;
    return ok;
}

namespace
{
//------------------------------------------------------------
//Func : tk_offsets
//offsets in the sampling table of max_seqs sequences: temperature, top-k, top-p, min-p, position (4 bytes each), seed (8),
//ignore_eog (4: bit 0 ignore_eog, bit 1 ban), chosen id (4)
//  in: S — max_seqs; o (out) [8]
// out: bytes of the table
//------------------------------------------------------------
size_t tk_offsets(uint32_t S, size_t o[8])
{
    size_t at = 0;
    for (int i = 0; i < 8; i++)
    {
        at = i == 5 ? (at + 7) / 8 * 8 : at;
        o[i] = at;
        at += QML_CAST(size_t, S) * (i == 5 ? 8 : 4);
    }
    return at;
}
} // namespace

//------------------------------------------------------------
//Func : qml_runner_create
//  in: m; max_seqs; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_runner_create(const qml_runner_model_t * m, uint32_t max_seqs, qml_runner_t ** out)
{
    char why[160];
    if (!out || !max_seqs)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode path: no sequences");
    if (!qml_runner_supported(m, why, sizeof why))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "decode path: %s", why);
    qml_runner * d = new qml_runner();
    d->m = *m;
    d->layers.assign(m->layers, m->layers + m->n_layer + m->mtp_layers);
    d->steer_rows.assign(m->n_layer, nullptr);
    for (uint32_t l = 0; l < m->n_layer; l++)                  // qml_serve --gpus: the other GPUs' layers are none of this runner's
        if (l < m->layer_first || l >= end_of(*m))
            d->layers[l] = qml_runner_layer_t{};
    d->m.layers = d->layers.data();
    if (m->layers_gen)
        d->layers_gen.assign(m->layers_gen, m->layers_gen + m->n_layer);
    d->m.layers_gen = nullptr;                          // the copy in d->layers_gen
    // each layer's kinds: the caller's, or from its weights and the model's fields (qml_runner_layer_t.attn_kind)
    for (std::vector<qml_runner_layer_t> * v : { &d->layers, &d->layers_gen })
        for (qml_runner_layer_t & y : *v)
        {
            if (y.attn_kind == QML_RUNNER_ATTN_STD)
                y.attn_kind = QML_CAST(uint8_t, y.rec ? QML_RUNNER_ATTN_GDN : m->mla_lat ? QML_RUNNER_ATTN_MLA : QML_RUNNER_ATTN_STD);
            if (y.ffn_kind == QML_RUNNER_FFN_DENSE)
                y.ffn_kind = QML_CAST(uint8_t, m->ergo ? QML_RUNNER_FFN_ERGO : has(y.ffn_pre_norm_2) ? QML_RUNNER_FFN_G4
                                               : has(y.gate_exps) ? QML_RUNNER_FFN_MOE : QML_RUNNER_FFN_DENSE);
            if (y.mix_kind == QML_RUNNER_MIX_PLAIN)
                y.mix_kind = QML_CAST(uint8_t, m->mhc_n ? QML_RUNNER_MIX_MHC : QML_RUNNER_MIX_PLAIN);
        }
    // MTP check: two rows a sequence. Without recurrent states the caller may ask for more rows than slots (rows of one
    // sequence in a step: --draft-model's check with batch_invariant 1)
    // (with rs_rows and MTP layers: also rs_rows rows of one sequence)
    d->max_seqs = ((m->rs_half && !m->rs_rows) || m->mtp_layers ? std::min(max_seqs, m->n_slots) : max_seqs) * (m->mtp_layers ? 2u : 1u);
    if (m->mtp_layers && m->rs_rows)
        d->max_seqs = std::max(d->max_seqs, max_seqs);
    const ldims_t mx = dims_max(*m);                    // buffers for the largest attention layer (Gemma 4: per layer kind)
    const uint32_t S = d->max_seqs, E = m->n_embd, C = mx.C, HQD = mx.HQD;
    bool rec = false;
    for (const qml_runner_layer_t & y : d->layers)
        d->ff = std::max(std::max(d->ff, has(y.w_gate) ? y.w_gate.ne1 : 0u), has(y.sh_gate) ? y.sh_gate.ne1 : 0u), rec = rec || y.rec;
    for (const qml_runner_layer_t & y : d->layers)
        d->g4m = d->g4m || has(y.ffn_pre_norm_2) || m->ergo;   // Amazon Ergo: ergo_ffn's normed rows and sum in g4_x / g4_y
    if (m->ergo || m->mamba_p)                                  // the widths of its gate-less MLPs (Amazon Ergo, Nemotron-H)
        for (const qml_runner_layer_t & y : d->layers)
            d->ff = std::max(std::max(d->ff, has(y.w_up) ? y.w_up.ne1 : 0u), has(y.sh_up) ? y.sh_up.ne1 : 0u);
    const uint32_t DI = rec ? m->rec.Hv * m->rec.S : 0, CH = rec ? DI + 2 * m->rec.Hk * m->rec.S : 0;
    d->kmax = std::max(std::max(std::max(E, d->ff), HQD), DI);
    size_t o_tok, o_rope, o_attn;
    d->in_bytes = offsets(S, o_tok, o_rope, o_attn);
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess)
        d->dev = qml_device_ops(dev);
    int sms = 0;
    if (d->dev && d->dev->moe_down_pipe && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
        d->pipe_sms = QML_CAST(uint32_t, sms);
    if (m->kv_dtype == QML_DTYPE_I8)
    {
        // rows of codes and scales: the device kind's decode kernel must take them (asked with the first layer's call)
        const qml_runner_layer_t & y = d->layers[0];
        qml_attention_t at{};
        at.HQ = m->HQ, at.HKV = m->HKV, at.D = m->D, at.n_all = 1, at.n_slots = m->n_slots, at.scale = m->kq_scale, at.q = m->pool, at.out = m->pool;
        at.pool = m->pool, at.pool_bytes = m->pool_bytes, at.span = m->span, at.bpt = m->bpt, at.k_off = y.k_off, at.v_off = y.v_off;
        at.blk = m->blk, at.blk_per_slot = m->blk_per_slot, at.split_wide = 1, at.any_order = 1, at.kv_dtype = m->kv_dtype;
        if (!d->dev || !d->dev->attn_dev_supported || !d->dev->attn_dev || !d->dev->attn_dev_supported(&at, 1, m->max_rows))
        {
            qml_runner_destroy(d);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "decode path: KV dtype int8 has no decode attention kernel on this device");
        }
    }
    for (const qml_runner_layer_t & y : d->layers)
        if (!y.rec)
        {
            const ldims_t ad = dims_of(*m, y);
            qml_attention_t at{};
            at.HQ = m->HQ / std::max(mla_groups_of(*m), 1u), at.HKV = ad.HKV, at.D = ad.D, at.Dv = m->mla_lat;   // a head group's call
            const uint32_t AS = std::min<uint32_t>(S, QML_ATTENTION_SEQS_MAX);   // sequences of one attention launch
            d->attn_ws_bytes = std::max(d->attn_ws_bytes, qml_attention_dev_ws_bytes(&at, AS, m->max_rows));
            if (!m->batch_invariant && d->dev && d->dev->attn_dev_ws_bytes)   // the records of the decode kernel with sums in any order
                d->attn_ws_bytes = std::max(d->attn_ws_bytes, d->dev->attn_dev_ws_bytes(&at, AS, m->max_rows));
        }
    if (m->n_expert)
    {
        qml_tensor_moe_dec_t e{};
        uint32_t F = 0;
        for (const qml_runner_layer_t & y : d->layers)
            F = std::max(F, has(y.gate_exps) ? y.gate_exps.ne1 : has(y.up_exps) ? y.up_exps.ne1 : 0u);   // (Mistral 5: no gate rows)
        // Mistral 5: its prefill passes run the decode expert kernel in pieces of QML_TENSOR_MV_MAX_S rows (latent_moe_rows)
        e.S = m->wide_n ? std::max<uint32_t>(S, QML_TENSOR_MV_MAX_S) : S, e.n_expert = m->n_expert, e.top_k = m->top_k, e.F = F, e.E = m->n_embd;
        d->moe_ws_bytes = qml_tensor_moe_decode_ws_bytes(&e);
    }
    bool ok = cudaStreamCreateWithFlags(&d->st, cudaStreamNonBlocking) == cudaSuccess;
    // the step buffers in one allocation, each from a 4 KB boundary: separate cudaMallocs land after whatever was allocated
    // before, and where they landed decided the expert block's speed (H200, Qwen3-30B-A3B: gateup_k 25.5 us from 4 KB
    // boundaries, 29.5 us 1.5 KB past them)
    {
        // the buffers in this order (sz below has the size of each)
        void * part[45] = {};
        // SubFP4 weights: the products' work memory, in 16s of rows
        for (const qml_runner_layer_t & y : d->layers)
            if (S > 1 && e8_step_ok(*m, y))
                d->e8_work_rs = 24 * ((std::max({ y.w_gate.ne1, y.wq.ne1, y.wo.ne0, m->n_embd }) + 127) / 128 * 128);
        const uint32_t MG = mla_groups_of(*m), MHG = MG > 1 ? m->HQ / MG : 0;   // latent attention head groups (mla_gq / mla_go)
        size_t msz[8];                                          // multi-stream residual and decay per key channel (mb)
        mhc_sizes(*m, S, msz);
        const size_t HK = rec ? QML_CAST(size_t, m->rec.Hk) * m->rec.S : 0, HV = rec ? m->rec.Hv : 0, NP = QML_CAST(size_t, m->n_layer) * m->n_embd_per_layer;
        const size_t sz[] = { QML_CAST(size_t, S) * E * 4, QML_CAST(size_t, S) * E * 4, QML_CAST(size_t, S) * C * 4, QML_CAST(size_t, S) * HQD * 4, QML_CAST(size_t, S) * HQD * 2,
                              QML_CAST(size_t, S) * m->n_vocab * 4, QML_CAST(size_t, S) * d->ff * 4, d->attn_ws_bytes, d->moe_ws_bytes, d->in_bytes,
                              QML_CAST(size_t, S) * d->kmax, QML_CAST(size_t, S) * d->kmax / 32 * 4, QML_CAST(size_t, S) * d->kmax / 32 * 4,
                              QML_CAST(size_t, S) * CH * 4, QML_CAST(size_t, S) * CH * 4, QML_CAST(size_t, S) * HK * 4, QML_CAST(size_t, S) * HK * 4, QML_CAST(size_t, S) * DI * 4,
                              QML_CAST(size_t, S) * DI * 4, QML_CAST(size_t, S) * DI * 4, QML_CAST(size_t, S) * 2 * HV * 4, QML_CAST(size_t, S) * HV * 4, QML_CAST(size_t, S) * HV * 4,
                              m->q_gate ? QML_CAST(size_t, S) * HQD * 2 : 0, m->shared_expert ? QML_CAST(size_t, S) * E * 4 : 0,
                              m->shared_expert ? QML_CAST(size_t, S) * 4 : 0, m->ffn_act || is_cc9() || is_cc10() ? QML_CAST(size_t, S) * d->ff * 4 : 0, QML_CAST(size_t, S) * NP * 4, QML_CAST(size_t, S) * NP * 4,
                              QML_CAST(size_t, S) * m->n_embd_per_layer * 4, NP ? QML_CAST(size_t, 8) : 0, d->g4m ? QML_CAST(size_t, S) * E * 4 : 0,
                              d->g4m ? QML_CAST(size_t, S) * E * 4 : 0, d->g4m ? QML_CAST(size_t, S) * m->n_expert * 4 : 0,
                              QML_CAST(size_t, S) * MHG * HQD / (MHG ? m->HQ : 1) * 2, QML_CAST(size_t, S) * MHG * m->mla_lat * 4,
                              msz[0] * 4, msz[1] * 4, msz[2] * 4, msz[3] * 4, msz[4] * 4, msz[5] * 4, msz[6] * 4, msz[7] * 4,
                              QML_CAST(size_t, (S + 15) / 16 * 16) * d->e8_work_rs };
        constexpr size_t AL = 4096;
        size_t total = 0;
        for (size_t sb : sz)
            total += (sb + AL - 1) / AL * AL;
        ok = ok && d->attn_ws_bytes && cudaMalloc(&d->buf, total) == cudaSuccess;
        size_t off = 0;
        for (size_t i = 0; i < sizeof sz / sizeof sz[0] && ok; i++)
        {
            part[i] = sz[i] ? QML_PTR_CAST(char *, d->buf) + off : nullptr;
            off += (sz[i] + AL - 1) / AL * AL;
        }
        if (ok)
        {
            // each pointer gets its part in its own type (a void * written through the address of a typed pointer would
            // break the aliasing rule)
            const auto put = [&](auto & field, size_t k) { field = QML_CAST(std::remove_reference_t<decltype(field)>, part[k]); };
            put(d->h, 0), put(d->x, 1), put(d->c, 2), put(d->o, 3), put(d->qh, 4), put(d->logits, 5), put(d->act, 6),
            put(d->attn_ws, 7), put(d->moe_ws, 8), put(d->in_dev, 9), put(d->xq, 10), put(d->xd, 11), put(d->xs, 12),
            put(d->r_qkv, 13), put(d->r_conv, 14), put(d->r_q, 15), put(d->r_k, 16), put(d->r_z, 17), put(d->r_o, 18),
            put(d->r_on, 19), put(d->r_ab, 20), put(d->r_g, 21), put(d->r_b, 22), put(d->gate_h, 23), put(d->sh_o, 24),
            put(d->sh_s, 25), put(d->act2, 26), put(d->ple_x, 27), put(d->ple_e, 28), put(d->ple_g, 29), put(d->ple_c, 30),
            put(d->g4_x, 31), put(d->g4_y, 32), put(d->g4_lg, 33), put(d->mla_gq, 34), put(d->mla_go, 35);
            put(d->mb.x, 36), put(d->mb.coef, 37), put(d->mb.a, 38), put(d->mb.dec, 39), put(d->mb.gch, 40), put(d->mb.vs, 41);
            put(d->mb.ws, 42), put(d->mb.ple, 43), put(d->e8_work, 44);
        }
    }
    ok = ok && (!d->e8_work || cudaMemset(d->e8_work, 0, QML_CAST(size_t, (S + 15) / 16 * 16) * d->e8_work_rs) == cudaSuccess);
    ok = ok && (!d->moe_ws_bytes || cudaMemset(d->moe_ws, 0, d->moe_ws_bytes) == cudaSuccess);
    if (ok && m->wide_n)
        ok = wide_alloc(d, S, d->wd);                           // Mistral 5: the decode step's wide block rows
    if (ok && m->idx_topk && m->max_rows > m->idx_topk)
    {
        // its sparse attention's scores, chosen rows and partials: for a step's rows, a pass's in calls of as many
        qml_attention_t at{};
        at.HQ = m->HQ, at.HKV = m->HKV, at.D = m->D, at.n_sel = m->idx_topk;
        const uint32_t R = QML_ATTENTION_SEQS_MAX;
        d->idx_ws_bytes = qml_attention_dev_ws_bytes(&at, R, m->idx_topk);
        ok = S <= R && d->idx_ws_bytes && cudaMalloc(&d->idx_ws, d->idx_ws_bytes) == cudaSuccess &&
             cudaMalloc(&d->idx_scores, QML_CAST(size_t, R) * m->max_rows * 4) == cudaSuccess &&
             cudaMalloc(&d->idx_sel, QML_CAST(size_t, R) * m->idx_topk * 4) == cudaSuccess && cudaMalloc(&d->idx_dsel, QML_CAST(size_t, R) * 8) == cudaSuccess &&
             cudaMalloc(&d->idx_dev, QML_CAST(size_t, R) * 8) == cudaSuccess;
        d->idx_cap = ok ? R : 0;
    }
    if (ok && d->ple_c)
    {
        // llama.cpp per_layer_projection_scale (Gemma's embedding rows are times sqrt(E); rows not scaled are taken as they are),
        // per_layer_input_scale
        const float c[2] = { m->embd_scale > 0.0f ? 1.0f / sqrtf(QML_CAST(float, E)) : 1.0f, 1.0f / sqrtf(2.0f) };
        ok = cudaMemcpy(d->ple_c, c, sizeof c, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok && d->g4m)
    {
        // Gemma 4: each expert layer's router norm weight gate_inp_s / sqrt(E) (llama.cpp: RMS norm, times 1 / sqrt(E), times the scale)
        d->g4_rs.assign(m->n_layer, nullptr);
        std::vector<float> v(E);
        for (uint32_t l = 0; l < m->n_layer && ok; l++)
            if (has(d->layers[l].gate_inp_s))
            {
                ok = cudaMemcpy(v.data(), d->layers[l].gate_inp_s.data, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
                for (float & x : v)
                    x *= 1.0f / sqrtf(QML_CAST(float, E));
                ok = ok && cudaMalloc(&d->g4_rs[l], QML_CAST(size_t, E) * 4) == cudaSuccess &&
                     cudaMemcpy(d->g4_rs[l], v.data(), QML_CAST(size_t, E) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
    }
    if (ok && m->ergo)
    {
        // Amazon Ergo: the blend h = s branch + c h (s = sigmoid(w), c = sqrt(1 - s^2), per channel) as h = h c + the branch
        // post-normed with s folded into the norm weight: the runner's copies of attn_post_norm / ffn_post_norm (then w s) and
        // of res_attn / res_ffn (then c) point to d->ergo_w [4][E] of the layer
        d->ergo_w.assign(m->n_layer, nullptr);
        std::vector<float> pn(E), w(E), v(4 * QML_CAST(size_t, E));
        for (uint32_t l = 0; l < m->n_layer && ok; l++)
        {
            qml_runner_layer_t & y = d->layers[l];
            if (!has(y.res_attn))                               // another GPU's layer (qml_serve --gpus)
                continue;
            for (int k = 0; k < 2 && ok; k++)
            {
                qml_runner_w_t & post = k ? y.ffn_post_norm : y.attn_post_norm, & res = k ? y.res_ffn : y.res_attn;
                ok = cudaMemcpy(pn.data(), post.data, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     cudaMemcpy(w.data(), res.data, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
                for (uint32_t i = 0; ok && i < E; i++)
                {
                    const double sg = 1.0 / (1.0 + exp(-QML_CAST(double, w[i]))), c = sqrt((1.0 - sg) * (1.0 + sg));
                    v[QML_CAST(size_t, 2 * k) * E + i] = QML_CAST(float, pn[i] * sg);
                    v[QML_CAST(size_t, 2 * k + 1) * E + i] = QML_CAST(float, c);
                }
            }
            ok = ok && cudaMalloc(&d->ergo_w[l], v.size() * 4) == cudaSuccess && cudaMemcpy(d->ergo_w[l], v.data(), v.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            if (ok)
                y.attn_post_norm.data = d->ergo_w[l], y.res_attn.data = d->ergo_w[l] + E, y.ffn_post_norm.data = d->ergo_w[l] + 2 * QML_CAST(size_t, E),
                y.res_ffn.data = d->ergo_w[l] + 3 * QML_CAST(size_t, E);
        }
    }
    d->dec_fixed = ok && fixed_dense(d);
    if (ok && m->mhc_n && (d->dec_fixed || (!m->batch_invariant && S > k_lg_bf_rows)) && E % 8 == 0)
    {
        // is_plan_lg: each expert layer's fp32 router as bf16 (1 MiB a layer for 256 experts of 2048)
        d->lg_bf.assign(m->n_layer, nullptr);
        for (uint32_t l = 0; l < m->n_layer && ok; l++)
        {
            const qml_runner_layer_t & y = d->layers[l];
            if (has(y.gate_exps) && y.gate_inp.type == QML_TENSOR_T_F32 && !has(y.gate_inp_b) && !has(y.ffn_norm) && y.gate_inp.ne0 == E && y.gate_inp.ne1 == m->n_expert)
                ok = cudaMalloc(&d->lg_bf[l], QML_CAST(size_t, m->n_expert) * E * 2) == cudaSuccess &&
                     qml_tensor_dequant_bf16(QML_TENSOR_T_F32, y.gate_inp.data, y.gate_inp.nb1, m->n_expert, E, d->lg_bf[l], nullptr) == QML_TENSOR_OK;
        }
        ok = ok && cudaStreamSynchronize(nullptr) == cudaSuccess;
    }
    if (ok && !m->batch_invariant && m->mhc_rank && is_cc10())
    {
        // gated sites: W_down and W_inj as one bf16 matrix (the sites' down / inj point into the copy), zero rows up to a
        // multiple of 16 rows, so a prefill pass's site read takes W_inj's products as more columns of W_down's GEMM (the sm100
        // kind, 4,096 rows: mhc_scale_k 47.3 -> 32.6 us); 4.5 MB a site. Decode reads the same
        // values through the pointers
        const size_t nE = QML_CAST(size_t, m->mhc_n) * E, wd = QML_CAST(size_t, m->mhc_rank) * nE * 2, wi = QML_CAST(size_t, m->mhc_n) * nE * 2;
        const size_t wall = QML_CAST(size_t, (m->mhc_rank + m->mhc_n + 15) / 16 * 16) * nE * 2;
        for (qml_runner_layer_t & y : d->layers)
            for (auto * t : { &y.mhc_attn, &y.mhc_ffn })
            {
                if (!ok || !has(t->down) || !has(t->inj) || t->down.nb1 != nE * 2 || t->inj.nb1 != nE * 2)
                    continue;
                void * p = nullptr;
                ok = cudaMalloc(&p, wall) == cudaSuccess && cudaMemset(p, 0, wall) == cudaSuccess &&
                     cudaMemcpy(p, t->down.data, wd, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                     cudaMemcpy(QML_PTR_CAST(char *, p) + wd, t->inj.data, wi, cudaMemcpyDeviceToDevice) == cudaSuccess;
                if (p)
                    d->hc_di.push_back(p);
                if (ok)
                    t->down.data = p, t->inj.data = QML_PTR_CAST(const char *, p) + wd;
            }
    }
    if (ok && m->mhc_n)
        ok = cudaMalloc(&d->mb_x2, QML_CAST(size_t, S) * m->mhc_n * E * 4) == cudaSuccess;
    if (ok && rec)
        ok = cudaStreamCreateWithFlags(&d->st2, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&d->ev_fork, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&d->ev_join, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&d->ev_ab, cudaEventDisableTiming) == cudaSuccess;
    ok = ok && cudaMallocHost(&d->in_host, d->in_bytes) == cudaSuccess && steer_make(d);
    d->m.eog_ids = nullptr;                                   // the caller's array is not kept: eog_dev
    if (ok && m->eog_ids && m->n_eog)
        ok = cudaMalloc(&d->eog_dev, QML_CAST(size_t, m->n_eog) * 4) == cudaSuccess &&
             cudaMemcpy(d->eog_dev, m->eog_ids, QML_CAST(size_t, m->n_eog) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    d->m.ban_ids = nullptr;                                   // the caller's array is not kept: ban_dev
    if (ok && m->ban_ids && m->n_ban)
        ok = cudaMalloc(&d->ban_dev, QML_CAST(size_t, m->n_ban) * 4) == cudaSuccess &&
             cudaMemcpy(d->ban_dev, m->ban_ids, QML_CAST(size_t, m->n_ban) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    size_t tko[8];
    const size_t tkb = tk_offsets(S, tko);
    ok = ok && cudaMalloc(&d->pf_tk_dev, tkb) == cudaSuccess && cudaMallocHost(&d->pf_tk_host, tkb) == cudaSuccess;
    if (ok && m->mtp_layers)
        ok = cudaMalloc(&d->mtp_logits, QML_CAST(size_t, S) * m->n_vocab * 4) == cudaSuccess && cudaMalloc(&d->mtp_ids, QML_CAST(size_t, S) * 4) == cudaSuccess &&
             cudaMallocHost(&d->mtp_host, QML_CAST(size_t, S) * 4) == cudaSuccess && cudaMalloc(&d->mtp_zero, QML_CAST(size_t, S) * 8) == cudaSuccess &&
             cudaMemset(d->mtp_zero, 0, QML_CAST(size_t, S) * 8) == cudaSuccess;
    if (ok && m->mtp_layers && m->dec_overlap)
    {
        ok = cudaMallocHost(&d->mtp_host2, QML_CAST(size_t, S) * 4) == cudaSuccess && cudaMalloc(&d->nx_dev, QML_CAST(size_t, S) * 24) == cudaSuccess &&
             cudaMallocHost(&d->nx_host[0], QML_CAST(size_t, S) * 24) == cudaSuccess && cudaMallocHost(&d->nx_host[1], QML_CAST(size_t, S) * 24) == cudaSuccess;
        if (m->eog_ids)
            d->eog_host.assign(m->eog_ids, m->eog_ids + m->n_eog);
    }
    if (ok && m->dec_bf16_mma && m->output.type == QML_TENSOR_T_BF16)
    {
        // BF16 weights of decode steps on fixed cuBLASLt plans: each shape's plan and the row buffer made here for max_seqs
        // rows, outside any graph capture (a captured step may not allocate)
        ok = qml_tensor_dense_create(S, &d->dec_dense) == QML_TENSOR_OK;
        if (ok && !m->batch_invariant && (is_cc8() || is_cc10()))
            qml_tensor_dense_by_rows(d->dec_dense);
        ok = ok && dec_mm(d, m->output, d->x, E, S, d->logits, m->n_vocab) == QML_TENSOR_OK && cudaStreamSynchronize(d->st) == cudaSuccess;
        // no final norm: the output layer reads the fp32 rows (the plan's row buffer made here)
        ok = ok && (has(m->out_norm) || (dec_mm(d, m->output, d->h, E, S, d->logits, m->n_vocab, QML_TENSOR_T_F32) == QML_TENSOR_OK &&
                                         cudaStreamSynchronize(d->st) == cudaSuccess));
        for (uint32_t l = 0; ok && d->dec_fixed && l < m->n_layer; l++)
        {
            // dec_fixed: an attention layer's Q, K and V rows as one weight, at any number of slots
            const qml_runner_layer_t & y = m->layers[l];
            const ldims_t ad = dims_of(*m, y);
            const uint64_t row = QML_CAST(uint64_t, E) * 2, nq = y.wq.ne1, nk = y.wk.ne1, nv = y.wv.ne1;
            d->dec_qkv.resize(m->n_layer, nullptr);
            if (!is_plan_att(d, y) || y.wo.ne1 != E || y.wo.ne0 != ad.HQD || nq != ad.QD || nk != ad.KVD || nv != ad.KVD || nq + nk + nv > ad.C)
                continue;
            char * p = nullptr;
            ok = cudaMalloc(&p, (nq + nk + nv) * row) == cudaSuccess && cudaMemcpy(p, y.wq.data, nq * row, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                 cudaMemcpy(p + nq * row, y.wk.data, nk * row, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                 cudaMemcpy(p + (nq + nk) * row, y.wv.data, nv * row, cudaMemcpyDeviceToDevice) == cudaSuccess;
            d->dec_qkv[l] = p;
        }
        ok = ok && (!d->dec_fixed || !d->st2 || st2_plans(d, S));
        if (ok && !m->batch_invariant && S > dec_plan_rows())
        {
            // batch_invariant 0: each BF16 layer's Q, K and V rows copied into one weight (one GEMM in place of three), the
            // plans of its shape and of the attention output's made here too
            d->dec_qkv.assign(m->n_layer, nullptr);
            for (uint32_t l = 0; ok && l < m->n_layer; l++)
            {
                const qml_runner_layer_t & y = m->layers[l];
                const ldims_t ad = dims_of(*m, y);
                const uint64_t row = QML_CAST(uint64_t, E) * 2, nq = y.wq.ne1, nk = y.wk.ne1, nv = y.wv.ne1;
                const bool att = is_plan_att(d, y);                // no norm: the merged weight alone (h as bf16 from the site)
                if (!(dec_plan_layer(y) || att) || y.wq.ne0 != E || y.wo.ne1 != E || y.wo.ne0 != ad.HQD || nq != ad.QD || nk != ad.KVD || nv != ad.KVD ||
                    nq + nk + nv > ad.C)
                    continue;
                char * p = nullptr;
                ok = cudaMalloc(&p, (nq + nk + nv) * row) == cudaSuccess;
                d->dec_qkv[l] = p;
                const qml_runner_w_t w{ QML_TENSOR_T_BF16, p, row, 0, E, QML_CAST(uint32_t, nq + nk + nv), 1 };
                ok = ok && cudaMemcpy(p, y.wq.data, nq * row, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                     cudaMemcpy(p + nq * row, y.wk.data, nk * row, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                     cudaMemcpy(p + (nq + nk) * row, y.wv.data, nv * row, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                     dec_mm(d, w, d->x, E, S, d->c, ad.C) == QML_TENSOR_OK && ((att && !is_cc10()) || dec_mm(d, y.wo, d->o, ad.HQD, S, d->x, E) == QML_TENSOR_OK) &&
                     cudaStreamSynchronize(d->st) == cudaSuccess;
            }
            ok = ok && (!is_cc10() || !m->mhc_rank || !d->st2 || S <= k_st2_plan_rows || st2_plans(d, S));
            // recurrent layers' Q | K | V on the plan (is_plan_rec): the plans of their shapes made here (rows of the logits buffer)
            for (uint32_t l = 0; ok && l < m->n_layer + m->mtp_layers; l++)
                if (d->layers[l].rec && is_plan_rec(d, d->layers[l], 64) && d->layers[l].ssm_qkv.ne1 <= m->n_vocab)
                {
                    const qml_runner_w_t & wo = d->layers[l].ssm_out;   // (rows of the logits buffer as its bf16 input)
                    ok = dec_mm(d, d->layers[l].ssm_qkv, d->x, E, S, d->logits, m->n_vocab) == QML_TENSOR_OK &&
                         (wo.type != QML_TENSOR_T_BF16 || wo.ne1 != E || QML_CAST(uint64_t, wo.ne0) * 2 > QML_CAST(uint64_t, m->n_vocab) * 4 ||
                          dec_mm(d, wo, d->logits, wo.ne0, S, d->x, E) == QML_TENSOR_OK) &&
                         cudaStreamSynchronize(d->st) == cudaSuccess;
                }
            // the down projections on the plan (is_plan_down): their plans and the row buffer made here, outside any capture
            for (uint32_t l = 0; ok && l < m->n_layer; l++)
                if (!has(m->layers[l].gate_exps) && is_plan_down(d, m->layers[l], S))
                    ok = plan_down(d, m->layers[l], S, d->x, QML_TENSOR_MV_STORE, QML_TENSOR_T_F32) == QML_TENSOR_OK &&
                         (!is_plan_ffn(d, m->layers[l], S) || dec_mm(d, m->layers[l].w_gate, d->x, E, S, d->act, d->ff) == QML_TENSOR_OK) &&
                         cudaStreamSynchronize(d->st) == cudaSuccess;
            // each call's own algorithm (qml_tensor_dense_by_rows, is_cc8): chosen here for every number of rows a step can
            // have, outside any capture (a choice made while a decode step's graph was captured failed the capture: 4090,
            // 64 slots, steps of 1 / 29 / 64 sequences)
            // (compute capability 10.x too: B200 Llama-3.2-3B, tok/s at 8 / 16 / 32 / 64 concurrent, fixed / by rows, two runs:
            // 2,915 / 2,984 and 2,888 / 2,991, 5,255 / 5,329 and 5,259 / 5,264, 8,512 / 8,726 and 8,519 / 8,697, 12,627 / 12,658
            // and 12,652 / 12,860)
            if (ok && (is_cc8() || is_cc10()))
                for (uint32_t r = 1; ok && r <= S; r++)
                {
                    ok = dec_mm(d, m->output, d->x, E, r, d->logits, m->n_vocab) == QML_TENSOR_OK &&
                         (has(m->out_norm) || dec_mm(d, m->output, d->h, E, r, d->logits, m->n_vocab, QML_TENSOR_T_F32) == QML_TENSOR_OK);
                    for (uint32_t l = 0; ok && r > rec_plan_rows() && r <= k_rec_step_rows && l < m->n_layer + m->mtp_layers; l++)
                        if (d->layers[l].rec && is_plan_rec(d, d->layers[l], r) && d->layers[l].ssm_qkv.ne1 <= m->n_vocab)
                        {
                            const qml_runner_w_t & wo = d->layers[l].ssm_out;
                            ok = dec_mm(d, d->layers[l].ssm_qkv, d->x, E, r, d->logits, m->n_vocab) == QML_TENSOR_OK &&
                                 (!is_plan_z(d, d->layers[l], r) || d->layers[l].ssm_z.ne1 > m->n_vocab ||
                                  dec_mm(d, d->layers[l].ssm_z, d->x, E, r, d->logits, m->n_vocab) == QML_TENSOR_OK) &&
                                 (wo.type != QML_TENSOR_T_BF16 || wo.ne1 != E || QML_CAST(uint64_t, wo.ne0) * 2 > QML_CAST(uint64_t, m->n_vocab) * 4 ||
                                  dec_mm(d, wo, d->logits, wo.ne0, r, d->x, E) == QML_TENSOR_OK);
                        }
                    // (a gated hyper-connection model's attention layers from rec_plan_rows() rows on: att_plan)
                    for (uint32_t l = 0; ok && (r > dec_plan_rows() || (m->mhc_n && r > rec_plan_rows())) && l < m->n_layer; l++)
                    {
                        const qml_runner_layer_t & y = m->layers[l];
                        const ldims_t ad = dims_of(*m, y);
                        if (d->dec_qkv[l])
                        {
                            const qml_runner_w_t w{ QML_TENSOR_T_BF16, d->dec_qkv[l], QML_CAST(uint64_t, E) * 2, 0, E, (y.wq.ne1 + y.wk.ne1 + y.wv.ne1), 1 };
                            ok = dec_mm(d, w, d->x, E, r, d->c, ad.C) == QML_TENSOR_OK && dec_mm(d, y.wo, d->o, ad.HQD, r, d->x, E) == QML_TENSOR_OK;
                        }
                        if (ok && !has(y.gate_exps) && is_plan_down(d, y, r))
                            ok = plan_down(d, y, r, d->x, QML_TENSOR_MV_STORE, QML_TENSOR_T_F32) == QML_TENSOR_OK;
                        if (ok && !has(y.gate_exps) && is_plan_ffn(d, y, r))   // gate / up from bf16 rows, down from the gated bf16 rows
                            ok = dec_mm(d, y.w_gate, d->x, E, r, d->act, d->ff) == QML_TENSOR_OK &&
                                 (m->ffn_act == 1 ? plan_down(d, y, r, d->x, QML_TENSOR_MV_STORE, QML_TENSOR_T_BF16, y.w_gate.ne1, d->act2)
                                                  : plan_down(d, y, r, d->x, QML_TENSOR_MV_STORE, QML_TENSOR_T_BF16, 2 * d->ff)) == QML_TENSOR_OK;
                    }
                    ok = ok && cudaStreamSynchronize(d->st) == cudaSuccess;
                }
        }
    }
    if (ok && mx_exps(d->m))
    {
        // MXFP8 experts: the router's buffers for decode steps and the prefill pieces of up to QML_TENSOR_MV_MAX_S rows
        const uint32_t R = std::max<uint32_t>(S, QML_TENSOR_MV_MAX_S), K = m->top_k;
        ok = cudaMalloc(&d->sm_ids, QML_CAST(size_t, R) * K * 4) == cudaSuccess && cudaMalloc(&d->sm_w, QML_CAST(size_t, R) * K * 4) == cudaSuccess &&
             cudaMalloc(&d->sm_lg, QML_CAST(size_t, R) * m->n_expert * 4) == cudaSuccess &&
             cudaMalloc(&d->sm_act, QML_CAST(size_t, R) * K * F_max(*m) * 4) == cudaSuccess;
    }
    if (ok && float_exps(d->m))
    {
        // F16 / BF16 experts: the router's buffers and the weight-major block, for decode steps and short prefill passes
        const uint32_t R = std::max(S, small_rows_of(*m)), K = m->top_k;
        ok = qml_tensor_moe_small_create(&d->small) == QML_TENSOR_OK && cudaMalloc(&d->sm_ids, QML_CAST(size_t, R) * K * 4) == cudaSuccess &&
             cudaMalloc(&d->sm_w, QML_CAST(size_t, R) * K * 4) == cudaSuccess && cudaMalloc(&d->sm_lg, QML_CAST(size_t, R) * m->n_expert * 4) == cudaSuccess &&
             cudaMalloc(&d->sm_act, QML_CAST(size_t, S) * K * F_max(*m) * 4) == cudaSuccess;
        // BF16 experts: short passes on mma.sync tensor cores (H200 Qwen3-30B-A3B 130 tokens: first token 107 -> 21 ms)
        bool mma = true;
        for (const qml_runner_layer_t & y : d->layers)
            if (has(y.gate_exps))
                mma = mma && qml_tensor_moe_mma_supported(y.gate_exps.type, y.up_exps.type, y.down_exps.type, E, y.gate_exps.ne1);
        if (ok && mma)
            ok = qml_tensor_moe_mma_create(&d->sm_mma) == QML_TENSOR_OK;
        // one call of R zero rows outside any graph capture: the block grows its buffers and sets its kernels' shared memory
        // on first use, which a captured decode step may not do
        float * zx = nullptr, * zs = nullptr;
        if (ok)
            ok = cudaMalloc(&zx, QML_CAST(size_t, R) * E * 4) == cudaSuccess && cudaMalloc(&zs, QML_CAST(size_t, R) * E * 4) == cudaSuccess &&
                 cudaMemsetAsync(zx, 0, QML_CAST(size_t, R) * E * 4, d->st) == cudaSuccess;
        for (const qml_runner_layer_t & y : d->layers)
            if (ok && has(y.gate_exps))
            {
                ok = small_block(d, y, zx, E, R, zs, E) == QML_TENSOR_OK && cudaStreamSynchronize(d->st) == cudaSuccess;
                // decode steps on the block (dec_bf16_mma): its kernels for few rows per expert set up here too
                if (ok && d->sm_mma && m->dec_bf16_mma)
                    ok = small_block(d, y, zx, E, 1, zs, E) == QML_TENSOR_OK && cudaStreamSynchronize(d->st) == cudaSuccess &&
                         cudaMalloc(&d->sm_sum, QML_CAST(size_t, S) * E * 4) == cudaSuccess;
                break;
            }
        cudaFree(zx), cudaFree(zs);
    }
    // gated hyper-connection weights as QML_TENSOR_T_Q8_0R (compute capability 8.x): the bf16 values a pass of more than 64 rows
    // reads (qml_tensor_mhc_t.w_bf; one site at a time on the runner stream)
    bool hc_q8r = m->mhc_rank && m->mhc_out.down.type == QML_TENSOR_T_Q8_0R;
    for (const qml_runner_layer_t & y : d->layers)
        hc_q8r = hc_q8r || y.mhc_attn.down.type == QML_TENSOR_T_Q8_0R || y.mhc_ffn.down.type == QML_TENSOR_T_Q8_0R;
    if (ok && m->mhc_rank && hc_q8r)
        ok = cudaMalloc(&d->hc_wbf, (2 * QML_CAST(size_t, m->mhc_rank) + m->mhc_n) * m->mhc_n * m->n_embd * 2) == cudaSuccess;
    if (!ok)
    {
        qml_runner_destroy(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode path: GPU buffers for %u sequences", S);
    }
    // --expert-host: the pass buffers for the longest pass now, before the cache takes the memory (xcache_open leaves the
    // rest of expert_keep_bytes free)
    if (m->expert_keep_bytes && m->expert_keep_rows && m->n_expert)
    {
        size_t f0 = 0, f1 = 0, t = 0;
        // and the one-call block's buffers (rows, converted experts, the stage of the uncached experts of the largest matrix kind)
        uint32_t F = 0;
        size_t stage = 0;
        for (const qml_runner_layer_t & y : d->layers)
            if (y.ffn_kind == QML_RUNNER_FFN_RELU2_MOE)
                continue;                                      // Nemotron-H: the decode kernel on pieces, never the block (ffn_relu2_pass)
            else if (m->ergo && has(y.up_exps))
            {
                // Amazon Ergo (no gate rows; gate_exps is the up tensor): the block takes k_pf_ergo_chunk experts at a time and
                // one row group's rows (sized for every expert, the stage alone took 4.6 GB a GPU from the cache)
                F = std::max<uint32_t>(F, y.up_exps.ne1);
                for (const qml_runner_w_t * w : { &y.up_exps, &y.down_exps })
                    stage = std::max<size_t>(stage, QML_CAST(size_t, k_pf_ergo_chunk) * w->ne1 * w->nb1);
            }
            else if (has(y.gate_exps))
            {
                F = std::max<uint32_t>(F, y.gate_exps.ne1);
                for (const qml_runner_w_t * w : { &y.gate_exps, &y.up_exps, &y.down_exps })
                    stage = std::max<size_t>(stage, QML_CAST(size_t, m->n_expert) * w->ne1 * w->nb1);
            }
        // and the workspaces of passes up to those rows (one sequence of them: an attention entry per row), at the end of the
        // longest context: a pass late in a long chat attends over more entries than one from position 0 and takes more records
        // and partials, for which the cache had left no memory (2 x B200 Amazon Ergo, --ctx 16384, passes of 542 rows). As
        // both tables: the first layer of each kind is sized (sliding window, full)
        std::vector<qml_tensor_seq_pos_t> ap;
        for (uint32_t i = 0; i < m->expert_keep_rows; i++)
            ap.push_back({ i, 1, 0, std::max(m->expert_keep_rows, m->max_rows) - 1 });
        if (cudaMemGetInfo(&f0, &t) != cudaSuccess || !pf_grow(d, m->expert_keep_rows) || !pf_long(d, m->expert_keep_rows) ||
            pf_ws_grow(d, m->expert_keep_rows, ap, ap, nullptr, 0, true) != QML_OK ||
            (d->pf_bmoe_rtok = m->ergo ? std::min(m->expert_keep_rows, k_pf_ergo_resv) : m->expert_keep_rows, d->pf_bmoe_rF = F,
             d->pf_bmoe_rexp = m->ergo ? k_pf_ergo_chunk / 2 : m->n_expert, d->pf_bmoe_rstage = stage,
             d->pf_bmoe && qml_tensor_moe_reserve(d->pf_bmoe, d->pf_bmoe_rtok, m->n_embd, F, d->pf_bmoe_rexp, m->top_k, stage) != QML_TENSOR_OK) ||
            cudaMemGetInfo(&f1, &t) != cudaSuccess)
        {
            qml_runner_destroy(d);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "prefill buffers for %u rows before the expert cache", m->expert_keep_rows);
        }
        d->xc_held = f0 > f1 ? f0 - f1 : 0;
        qml_log(QML_LOG_INFO, "runner", "--expert-host: prefill buffers for %u rows before the expert cache: %.2f GiB", m->expert_keep_rows,
                QML_CAST(double, d->xc_held) / 1073741824.0);
        // expert_lend_pass 2 (--expert-host hybrid): lent only when what is left past the buffers holds fewer slots than one
        // decode step's experts over all the layers with experts (they share the cache; each expert its gate, up and down
        // rows; the cache's tables and the vision lending not counted), and with the experts in the model file, where a miss costs
        // the most
        // (not on a GPU that shares memory with the CPU: it makes no cache to lend to, xcache_open)
        bool lend = m->expert_lend_pass == 1;
        if (m->expert_lend_pass == 2 && !m->expert_ram_slots && !(d->dev && d->dev->host_shared))
        {
            uint64_t one = 0, n_moe = 0;
            for (const qml_runner_layer_t & y : d->layers)
            {
                const uint64_t e = y.gate_exps.nb2 + y.up_exps.nb2 + y.down_exps.nb2;
                one = std::max<uint64_t>(one, e), n_moe += e != 0;
            }
            const uint64_t left = f1 > m->expert_keep_bytes ? f1 - m->expert_keep_bytes : 0;
            lend = one && (m->expert_file || left / one < QML_CAST(uint64_t, d->max_seqs) * m->top_k * n_moe);
            qml_log(QML_LOG_INFO, "runner", "--expert-host hybrid: %.2f GiB past the prefill buffers, %llu cache slots: the buffers %s",
                    QML_CAST(double, left) / 1073741824.0, QML_CAST(unsigned long long, one ? left / one : 0),
                    lend ? "lent to the cache (as lend)" : "kept beside the cache");
        }
        if (lend)
        {
            // the buffers' memory goes to the cache's lendable part: freed now, a pass borrows it back (pf_release, xlend_set)
            size_t f2 = 0;
            pf_release(d);
            cudaMemGetInfo(&f2, &t);
            d->xc_pass_bytes = f2 > f1 ? f2 - f1 : 0;
            qml_log(QML_LOG_INFO, "runner", "--expert-host lend: %.2f GiB of them in the expert cache's lendable part (a prefill pass borrows them)",
                    QML_CAST(double, d->xc_pass_bytes) / 1073741824.0);
        }
    }
    for (const qml_runner_layer_t & y : d->layers)
    {
        // a decode step's gathering answered by a host thread (qml_tensor_ple_host_start; RTX 4090 Qwen4 Q8_0 decode 9.84 -> 9.74
        // ms/token against the host function of the stream); the buffers of longer passes keep the
        // host function
        if (y.ple_table_host && !d->ple_hd.max_rows &&
            (!ple_host_alloc(d->ple_hd, QML_CAST(uint64_t, d->max_seqs) * (m->ple_ngram - 1) * m->ple_heads, y.ple_table.nb1) ||
             (y.ple_table.nb1 % 4 == 0 && qml_tensor_ple_host_start(&d->ple_hd) != QML_TENSOR_OK)))
        {
            qml_runner_destroy(d);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode path: host buffers of the n-gram rows");
        }
        // --expert-host hybrid (ple_table_host 2): a row cache, the mapping's pages let go after each gathering
        // (qml_tensor_ple_host_t.fd)
        if (y.ple_table_host == 2 && y.ple_table.data && d->ple_hd.fd <= 0)
        {
            uint64_t off = 0;
            const int fd = ple_file_open(y.ple_table.data, &off);
            if (fd <= 0)
            {
                qml_runner_destroy(d);
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode path: the model file of the n-gram tables");
            }
            const uint64_t rows = k_ple_cache_bytes / (y.ple_table.nb1 + 12);   // a row, its key and its stamp
            d->ple_hd.fd = d->ple_hp.fd = fd, d->ple_hd.file_off = d->ple_hp.file_off = off, d->ple_hd.cache_rows = d->ple_hp.cache_rows = rows;
            qml_log(QML_LOG_INFO, "runner", "--expert-host hybrid: n-gram rows read from the model file at %llu, a row cache of %llu rows (%.2f GiB)",
                    QML_CAST(unsigned long long, off), QML_CAST(unsigned long long, rows), QML_CAST(double, rows * y.ple_table.nb1) / 1073741824.0);
        }
        // the host reads a few rows of the tables at random: no read-ahead around each page fault (pages around every row filled
        // a page cache the tables do not fit); the gathering asks for the rows' own pages (gather_rows, MADV_WILLNEED)
        if (y.ple_table_host && y.ple_table.data)
        {
            const uintptr_t pg = QML_CAST(uintptr_t, sysconf(_SC_PAGESIZE)), a = QML_PTR_CAST(uintptr_t, y.ple_table.data);
            const uintptr_t a0 = a & ~(pg - 1), a1 = (a + QML_CAST(uint64_t, y.ple_table.ne1) * y.ple_table.nb1 + pg - 1) & ~(pg - 1);
            madvise(QML_PTR_CAST(void *, a0), a1 - a0, MADV_RANDOM);
        }
    }
    if (!xcache_open(d))
    {
        qml_runner_destroy(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode path: the expert cache of --expert-host");
    }
    if (!cpu_open(d))
    {
        qml_runner_destroy(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode path: the CPU experts of --expert-host-cpu");
    }
    if (!peer_open(d))
    {
        qml_runner_destroy(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode path: the other GPU's copies of --expert-peer");
    }
    if (!copy_open(d))
    {
        qml_runner_destroy(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode path: the expert cache's copy stream");
    }
    d->step_seqs = step_seqs_of(d);
    *out = d;
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Func : rec_reset
//zeroes the recurrent states of slots (conv and delta net, every recurrent layer): sequences starting at row 0, whether
//their first pass is a prefill pass or a one-token step. All slots in shared launches: one call a slot took about 0.5 ms of a
//pass of 17 new sequences with the GPU idle (B200 Qwen4)
//  in: d; slots (none: nothing)
// out: false on a CUDA error
//------------------------------------------------------------
bool rec_reset(qml_runner * d, std::vector<uint32_t> slots)
{
    const qml_runner_model_t & m = d->m;
    if (slots.empty())
        return true;
    for (uint32_t & slot : slots)
        slot += m.rs_half ? m.rs_half[slot] * m.n_slots : 0u;      // the slot's row in the part it reads (rs_half)
    std::vector<void *> zp;
    std::vector<uint64_t> zn;
    // Mistral 5's gated delta product blocks of this runner (--gpus: its layers' states are on its GPU): the conv over q | k | v
    // and the fp32 [Hv][Sv][Sk] states (wide_layer_why's shapes)
    for (uint32_t slot : slots)
        for (uint32_t l = m.layer_first; l < end_of(m); l++)
            if (const qml_runner_layer_t & y = d->layers[l]; y.attn_kind == QML_RUNNER_ATTN_GDP && y.mix_kind == QML_RUNNER_MIX_WIDE)
            {
                const size_t cb = (QML_CAST(size_t, y.wq.ne1) + y.wk.ne1 + y.wv.ne1) * (y.ssm_conv1d.ne0 - 1) * 4;
                const size_t sb = QML_CAST(size_t, y.ssm_z.ne1) * (y.wq.ne1 / y.ssm_a.ne0) * 4;
                zp.push_back(QML_PTR_CAST(uint8_t *, y.conv_state) + slot * cb), zn.push_back(cb);
                zp.push_back(QML_PTR_CAST(uint8_t *, y.ssm_state) + slot * sb), zn.push_back(sb);
            }
    if (!m.rec.Hv && zp.empty())
        return true;
    // a slot's rows: the gated delta net's conv (fp32) and bf16 [Hv][S][S] state; Nemotron-H's Mamba2 (mamba_p): the conv over x B C
    // and the fp32 [Hv][P][S] state
    const size_t DI = QML_CAST(size_t, m.rec.Hv) * (m.mamba_p ? m.mamba_p : m.rec.S);
    const size_t cb = (DI + 2ull * m.rec.Hk * m.rec.S) * (m.rec.K - 1) * 4, sb = m.mamba_p ? DI * m.rec.S * 4 : QML_CAST(size_t, m.rec.Hv) * m.rec.S * m.rec.S * 2;
    // every state in shared launches: a cudaMemsetAsync call per state (61 a sequence) took 5 ms of host time before a
    // prefill pass of 16 new sequences (B200 Qwen4)
    for (uint32_t slot : slots)
        for (const qml_runner_layer_t & y : d->layers)
            if (y.rec)
            {
                zp.push_back(QML_PTR_CAST(uint8_t *, y.conv_state) + slot * cb), zn.push_back(cb);
                zp.push_back(QML_PTR_CAST(uint8_t *, y.ssm_state) + slot * sb), zn.push_back(sb);
            }
    if (qml_tensor_zero_regions(zp.data(), zn.data(), QML_CAST(uint32_t, zp.size()), d->st) != QML_TENSOR_OK)
        return false;
    // per-layer embedding of kind QML_TENSOR_PLE_NGRAM: the slot's conv history zero, its id history end-of-text ids
    const uint32_t H = m.ple_ngram ? m.ple_ngram - 1 : 0;
    for (uint32_t slot : slots)
        for (const qml_runner_layer_t & y : d->layers)
            if (y.ple_hist)
            {
                const size_t ch = QML_CAST(size_t, m.mhc_n) * m.n_embd * (y.ple_conv.ne0 - 1) * m.ple_ngram * 4;
                if (cudaMemsetAsync(QML_PTR_CAST(uint8_t *, y.ple_conv_state) + slot * ch, 0, ch, d->st) != cudaSuccess ||
                    (H && cuMemsetD32Async(QML_PTR_CAST(CUdeviceptr, y.ple_hist + QML_CAST(size_t, slot) * H), QML_CAST(uint32_t, m.ple_eos), H, d->st) != CUDA_SUCCESS))
                    return false;
            }
    return true;
}
} // namespace

namespace
{
void drop_ahead(qml_runner_t * d);
void stages_drop(qml_runner_t * d);
bool stages_ahead(const qml_runner_t * d);
void stages_free(qml_runner_t * d);

constexpr uint32_t k_step_rows_min = 1024;   // the smallest attention rows a step's graph is made for
constexpr uint32_t k_graph_after = 4;       // a step shape runs on direct launches until met this many times, then gets its graph
constexpr size_t   k_step_graphs_max = 64;    // decode step graphs kept when the model's max_graphs is 0 (least recently used dropped past it)

//------------------------------------------------------------
//Func : gkey_of
//the graph a step runs on: by its size, the sampling kernel and the rows its attention launches cover, the smallest
//k_step_rows_min << n above every position of the step (at most the slots' rows). The attention's split blocks then follow
//the contexts of the step, not what a slot can hold; the bits are the same for any rows above the positions. A
//sliding-window ring keeps the slots' rows (its rows are positions mod the ring)
//  in: d; seqs, n_seqs — the step (positions below the slots' rows); sp — with the sampling kernel; rows (out, may be NULL)
// out: the key in d->graphs
//------------------------------------------------------------
uint32_t gkey_of(const qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n_seqs, bool sp, uint32_t * rows)
{
    const qml_runner_model_t & m = d->m;
    uint32_t top = 0, n = 0;
    for (uint32_t s = 0; s < n_seqs; s++)
        top = std::max(top, seqs[s].pos);
    while (!m.ring && (QML_CAST(uint64_t, k_step_rows_min) << n) <= top && (QML_CAST(uint64_t, k_step_rows_min) << n) < m.max_rows)
        n++;
    if (rows)
        *rows = m.ring ? m.max_rows : QML_CAST(uint32_t, std::min<uint64_t>(QML_CAST(uint64_t, k_step_rows_min) << n, m.max_rows));
    return n_seqs | (sp ? 0x10000u : 0u) | n << 17;
}

//------------------------------------------------------------
//Func : tk_alloc
//the sampling table (device and host) and the second step table and events of the step overlap, made on the first call
//  in: d
// out: false — no memory
//------------------------------------------------------------
bool tk_alloc(qml_runner_t * d)
{
    size_t to[8];
    const size_t bytes = tk_offsets(d->max_seqs, to);
    return d->tk_dev || (cudaMalloc(&d->tk_dev, bytes) == cudaSuccess && cudaMallocHost(&d->tk_host, bytes) == cudaSuccess &&
                         cudaMallocHost(&d->tk_host2, bytes) == cudaSuccess && cudaMallocHost(&d->in_host2, d->in_bytes) == cudaSuccess &&
                         cudaEventCreateWithFlags(&d->tk_ev[0], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&d->tk_ev[1], cudaEventDisableTiming) == cudaSuccess);
}

//------------------------------------------------------------
//Func : run_step
//the work of qml_runner_step and qml_runner_step_tokens: the step table, the step's graph (gkey_of; made on its first use,
//with qml_tensor_sample when tokens), then the logits or the chosen ids to the host
//  in: d; seqs, n_seqs; logits (out, NULL with tokens); sp — the sampling table filled on the host (NULL: logits); tokens (out)
// out: status
//------------------------------------------------------------
qml_status_t run_step(qml_runner_t * d, const qml_runner_seq_t * seqs_in, uint32_t n_in, float * logits, bool sp, int32_t * tokens)
{
    // MTP check: each sequence's token row and its draft's row one on (rows 0 .. n - 1, then n .. 2 n - 1)
    const bool chk = d && seqs_in && n_in && sp && d->m.mtp_layers && seqs_in[0].has_draft;
    std::vector<qml_runner_seq_t> rowv;
    if (chk)
    {
        rowv.assign(seqs_in, seqs_in + n_in);
        for (uint32_t s = 0; s < n_in; s++)
        {
            qml_runner_seq_t q = seqs_in[s];
            if (!q.has_draft || q.pos + 1 >= d->m.max_rows)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: sequence %u without a draft or its row", s);
            q.token = q.draft, q.pos++, q.rope_pos++;
            rowv.push_back(q);
        }
    }
    const qml_runner_seq_t * seqs = chk ? rowv.data() : seqs_in;
    const uint32_t n_seqs = chk ? 2 * n_in : n_in, V = chk ? n_in : 0;
    if (!d || !seqs || (!logits && !tokens) || !n_seqs || n_seqs > d->step_seqs)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step of %u sequences (1 .. %u)", n_seqs, d ? d->step_seqs : 0);
    drop_ahead(d);
    const qml_runner_model_t & m = d->m;
    // a slot once; without recurrent states (rs_half) a slot may come several times at distinct rows: rows of one sequence
    // (--draft-model's check, each row by the decode kernels as alone), every row's K and V stored before the attention reads
    // with rs_rows also rows of one sequence one after another (runs: first row, rows; the state after each kept)
    std::vector<qml_tensor_seq_t> runs;
    std::vector<uint32_t> run_at(n_seqs, 0);                    // a row's place in its run
    uint64_t run_key = 0;
    for (uint32_t s = 0; s < n_seqs && m.rs_rows && !chk; s++)
        if (s && seqs[s].slot == seqs[s - 1].slot && seqs[s].pos == seqs[s - 1].pos + 1)
        {
            runs.back().n_tokens++, run_at[s] = run_at[s - 1] + 1, run_key |= s < 32 ? 1ull << (32 + s) : 0ull;
            if (run_at[s] >= m.rs_rows || s >= 32 || !sp)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: %u rows of slot %u", run_at[s] + 1, seqs[s].slot);
        }
        else
            runs.push_back({ s, 1, QML_CAST(uint32_t, runs.size()) });
    std::vector<std::pair<uint32_t, uint32_t>> slots(n_in);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const qml_runner_seq_t & q = seqs[s];
        if (q.slot >= m.n_slots || q.pos >= m.max_rows || q.token < 0 || QML_CAST(uint32_t, q.token) >= m.n_vocab)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: sequence %u slot %u row %u token %d", s, q.slot, q.pos,
                                 q.token);
        if (s < n_in)
            slots[s] = { q.slot, chk ? 0u : m.rs_half ? run_at[s] : q.pos };
    }
    std::sort(slots.begin(), slots.end());
    if (std::adjacent_find(slots.begin(), slots.end()) != slots.end())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: a slot twice");
    // the step table, then the step's graph
    size_t o_tok, o_rope, o_attn;
    offsets(d->max_seqs, o_tok, o_rope, o_attn);
    int32_t * tok = QML_CAST(int32_t *, QML_CAST(void *, d->in_host + o_tok)), * rope = QML_CAST(int32_t *, QML_CAST(void *, d->in_host + o_rope));
    uint32_t * attn = QML_CAST(uint32_t *, QML_CAST(void *, d->in_host + o_attn));
    int32_t * sel = QML_CAST(int32_t *, QML_CAST(void *, d->in_host + steer_sel_of(d->max_seqs, o_attn)));
    uint32_t * rr = QML_CAST(uint32_t *, QML_CAST(void *, sel + d->max_seqs));   // the recurrent rows (offsets)
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        tok[s] = seqs[s].token;
        rope[3 * s] = QML_CAST(int32_t, seqs[s].slot), rope[3 * s + 1] = QML_CAST(int32_t, seqs[s].pos), rope[3 * s + 2] = seqs[s].rope_pos;
        attn[2 * s] = seqs[s].slot, attn[2 * s + 1] = seqs[s].pos, sel[s] = seqs[s].think_off ? 1 : 0;
        // the part the slot's state is in, then the one written (rs_half); one row a slot: in place. An MTP check's draft row:
        // the part of the state after the token row (rs_mid; record's slot_mid_dev), then the one written
        const uint32_t hf = m.rs_half ? m.rs_half[seqs[s].slot] : 0u;
        rr[2 * s] = seqs[s].slot + (s >= n_in ? rs_mid(m, hf) : hf) * m.n_slots, rr[2 * s + 1] = seqs[s].slot + rs_out(m, hf) * m.n_slots;
        if (run_at[s])
            rr[2 * s + 1] = seqs[s].slot + (hf + 1 + run_at[s]) % rs_parts(m) * m.n_slots;
    }
    if (cudaMemcpyAsync(d->in_dev, d->in_host, d->in_bytes, cudaMemcpyHostToDevice, d->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: input copy");
    std::vector<uint32_t> fresh;                                // one-token prompts: their slots' recurrent states from zero
    for (uint32_t s = 0; s < n_in; s++)
        if (seqs[s].pos == 0)
            fresh.push_back(seqs[s].slot);
    if (!rec_reset(d, fresh))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: state reset");
    size_t to[8];
    const size_t tk_bytes = tk_offsets(d->max_seqs, to);
    for (uint32_t s = 0; s < V; s++)
    {
        // the draft rows draw with their sequence's sampling at their own row (the step after would draw so)
        uint8_t * h = d->tk_host;
        QML_CAST(float *, QML_CAST(void *, h + to[0]))[V + s] = QML_CAST(float *, QML_CAST(void *, h + to[0]))[s];
        QML_CAST(int32_t *, QML_CAST(void *, h + to[1]))[V + s] = QML_CAST(int32_t *, QML_CAST(void *, h + to[1]))[s];
        QML_CAST(float *, QML_CAST(void *, h + to[2]))[V + s] = QML_CAST(float *, QML_CAST(void *, h + to[2]))[s];
        QML_CAST(float *, QML_CAST(void *, h + to[3]))[V + s] = QML_CAST(float *, QML_CAST(void *, h + to[3]))[s];
        QML_CAST(int32_t *, QML_CAST(void *, h + to[4]))[V + s] = QML_CAST(int32_t *, QML_CAST(void *, h + to[4]))[s] + 1;
        QML_CAST(uint64_t *, QML_CAST(void *, h + to[5]))[V + s] = QML_CAST(uint64_t *, QML_CAST(void *, h + to[5]))[s];
        QML_CAST(int32_t *, QML_CAST(void *, h + to[6]))[V + s] = QML_CAST(int32_t *, QML_CAST(void *, h + to[6]))[s];
    }
    if (sp && cudaMemcpyAsync(d->tk_dev, d->tk_host, tk_bytes, cudaMemcpyHostToDevice, d->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: sampling table copy");
    uint32_t rows = 0;
    const uint64_t gkey = gkey_of(d, seqs, n_seqs, sp, &rows) | (chk ? 0x8000u : 0u) | run_key;
    auto it = d->graphs.find(gkey);
    // the step's kernels on d->st: inside the capture of its graph, or launched directly (a step shape met fewer than
    // k_graph_after times: making a graph stops the stream for about 14 ms on H200 with Qwen4's 1,150 kernels, a step of
    // direct launches costs about the launch calls)
    const auto body = [&]() -> qml_tensor_status_t
    {
        qml_tensor_sample_t ts{};
        if (sp)
        {
            ts.logits = d->logits, ts.logits_rs = d->m.n_vocab, ts.S = n_seqs, ts.n_vocab = d->m.n_vocab;
            ts.temperature = QML_CAST(const float *, QML_CAST(const void *, d->tk_dev + to[0])), ts.top_k = QML_CAST(const int32_t *, QML_CAST(const void *, d->tk_dev + to[1]));
            ts.top_p = QML_CAST(const float *, QML_CAST(const void *, d->tk_dev + to[2])), ts.min_p = QML_CAST(const float *, QML_CAST(const void *, d->tk_dev + to[3]));
            ts.pos = QML_CAST(const int32_t *, QML_CAST(const void *, d->tk_dev + to[4])), ts.seed = QML_CAST(const uint64_t *, QML_CAST(const void *, d->tk_dev + to[5])), ts.out = QML_CAST(int32_t *, QML_CAST(void *, d->tk_dev + to[7]));
            ts.eog_ids = d->eog_dev, ts.n_eog = d->eog_dev ? d->m.n_eog : 0, ts.ignore_eog = QML_CAST(const int32_t *, QML_CAST(const void *, d->tk_dev + to[6]));
            ts.ban_ids = d->ban_dev, ts.n_ban = d->ban_dev ? d->m.n_ban : 0, ts.n_ban_first = d->ban_dev ? d->m.n_ban_first : 0;
            ts.n_ban_simplified = d->ban_dev ? d->m.n_ban_simplified : 0, ts.n_ban_other = d->ban_dev ? d->m.n_ban_other : 0;
        }
        // MTP: the step's tokens are drawn inside record (the MTP layer reads them), then the MTP layer's proposal (greedy)
        const bool mtp = sp && m.mtp_layers;
        const std::function<qml_tensor_status_t()> draw = [&]() { return qml_tensor_sample(&ts, d->st); };
        qml_tensor_status_t r = record(d, n_seqs, rows, mtp ? &draw : nullptr, ts.out, V, run_key ? &runs : nullptr);
        if (r == QML_TENSOR_OK && sp && !mtp && end_of(m) == m.n_layer && (r = qml_tensor_sample(&ts, d->st)) != QML_TENSOR_OK)
            d->rec_line = __LINE__;
        if (r == QML_TENSOR_OK && mtp)
        {
            qml_tensor_sample_t tp = ts;
            const float * zf = QML_CAST(const float *, QML_CAST(const void *, d->mtp_zero));
            tp.logits = d->mtp_logits, tp.temperature = zf, tp.top_k = QML_CAST(const int32_t *, QML_CAST(const void *, d->mtp_zero)), tp.top_p = zf, tp.min_p = zf;
            tp.pos = QML_CAST(const int32_t *, QML_CAST(const void *, d->mtp_zero)), tp.seed = QML_CAST(const uint64_t *, QML_CAST(const void *, d->mtp_zero));
            tp.out = d->mtp_ids, tp.ignore_eog = nullptr, tp.n_ban = 0, tp.n_ban_other = 0;   // the proposal: any id
            if ((r = qml_tensor_sample(&tp, d->st)) != QML_TENSOR_OK)
                d->rec_line = __LINE__;
        }
        return r;
    };
    const bool direct = it == d->graphs.end() && ++d->graph_met[gkey] < k_graph_after;
    if (m.layer_first && hand_copy(d, m.wide_n ? d->wd.s : m.mhc_n ? d->mb.x : d->h, n_seqs) != QML_TENSOR_OK)   // qml_serve --gpus: the rows (wide, multi-stream: streams) of the GPU before
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: hidden rows from the GPU before: %s", cudaGetErrorString(cudaGetLastError()));
    if (direct)
    {
        const qml_tensor_status_t r = body();
        if (r != QML_TENSOR_OK)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: %u sequences launched directly (kernel status %d at qml_runner.cpp:%d)", n_seqs,
                                 QML_CAST(int, r), d->rec_line);
    }
    else if (it == d->graphs.end())
    {
        // at most k_step_graphs_max kept: the least recently used one goes (one graph per step size, sampling kernel and
        // attention rows met grew to 512 graphs of host memory with 32 slots and 131,072 rows; a graph still queued is freed
        // by CUDA once it ran)
        if (d->graphs.size() >= (m.max_graphs ? QML_CAST(size_t, m.max_graphs) : k_step_graphs_max))
        {
            auto lru = std::min_element(d->graphs.begin(), d->graphs.end(), [](const auto & a, const auto & b) { return a.second.used < b.second.used; });
            qml_log(QML_LOG_DEBUG, "runner", "decode step graph dropped (least recently used, key %llx)", QML_CAST(unsigned long long, lru->first));
            cudaGraphExecDestroy(lru->second.exec);
            d->graphs.erase(lru);
        }
        const auto t_g = std::chrono::steady_clock::now();
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(d->st, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: capture start");
        const qml_tensor_status_t r = body();
        const cudaError_t ce = cudaStreamEndCapture(d->st, &g);
        cudaError_t ie = r == QML_TENSOR_OK && ce == cudaSuccess ? cudaGraphInstantiate(&ge, g, 0) : cudaSuccess;
        if (ie == cudaErrorMemoryAllocation && !d->graphs.empty())
        {
            // the graphs of the step sizes met so far left no device memory for this one (RTX 4090, 64 slots: the KV pool
            // keeps about 2 GB free, a graph per step size up to 64): the kept ones are dropped (made again when their size
            // comes back) and this one is made once more
            cudaGetLastError();
            cudaStreamSynchronize(d->st);
            for (auto & kg : d->graphs)
                cudaGraphExecDestroy(kg.second.exec);
            d->graphs.clear();
            ie = cudaGraphInstantiate(&ge, g, 0);
        }
        if (r != QML_TENSOR_OK || ce != cudaSuccess || ie != cudaSuccess)
        {
            if (g)
                cudaGraphDestroy(g);
            cudaGetLastError();
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: graph of %u sequences (kernel status %d at qml_runner.cpp:%d, capture %s, instantiate %s)",
                                 n_seqs, QML_CAST(int, r), r != QML_TENSOR_OK ? d->rec_line : 0, cudaGetErrorString(ce), cudaGetErrorString(ie));
        }
        cudaGraphDestroy(g);
        it = d->graphs.emplace(gkey, qml_runner::graph_t{ ge, 0 }).first;
        qml_log(QML_LOG_DEBUG, "runner", "decode step graph: %u sequences, %u attention rows, sampling %d: made in %.1f ms (%zu kept)", n_seqs, rows,
                sp ? 1 : 0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_g).count(), d->graphs.size());
    }
    if (!direct)
        it->second.used = ++d->graph_tick;
    if (end_of(m) < m.n_layer)
    {
        // a GPU before the last: its layers launched, the event the next GPU waits for; no results here
        if ((!direct && cudaGraphLaunch(it->second.exec, d->st) != cudaSuccess) ||
            (!d->out_ev && cudaEventCreateWithFlags(&d->out_ev, cudaEventDisableTiming) != cudaSuccess) || cudaEventRecord(d->out_ev, d->st) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: %s", cudaGetErrorString(cudaGetLastError()));
        return QML_OK;
    }
    if ((!direct && cudaGraphLaunch(it->second.exec, d->st) != cudaSuccess) ||
        (sp ? cudaMemcpyAsync(d->tk_host + to[7], d->tk_dev + to[7], QML_CAST(size_t, n_seqs) * 4, cudaMemcpyDeviceToHost, d->st)
            : cudaMemcpyAsync(logits, d->logits, QML_CAST(size_t, n_seqs) * m.n_vocab * 4, cudaMemcpyDeviceToHost, d->st)) != cudaSuccess ||
        cudaStreamSynchronize(d->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: %s", cudaGetErrorString(cudaGetLastError()));
    if (sp && m.mtp_layers &&
        (cudaMemcpyAsync(d->mtp_host, d->mtp_ids, QML_CAST(size_t, n_seqs) * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess || cudaStreamSynchronize(d->st) != cudaSuccess))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: MTP proposals: %s", cudaGetErrorString(cudaGetLastError()));
    if (sp && !m.mtp_layers)
        memcpy(tokens, d->tk_host + to[7], QML_CAST(size_t, n_seqs) * 4);
    // the step's rows kept: each slot's state now in the half the step wrote (an MTP check: only where the draft held)
    std::vector<uint8_t> keep(n_in, 1);
    if (sp && m.mtp_layers)
    {
        // [3 n]: the token row's id, the proposal for the next call, the draft row's id when the draft held (else -1: its
        // row is dropped and the slot's states stay as after the token row, at the row read)
        const int32_t * got = QML_CAST(const int32_t *, QML_CAST(const void *, d->tk_host + to[7]));
        for (uint32_t s = 0; s < n_in; s++)
        {
            const bool held = chk && got[s] >= 0 && got[s] == seqs_in[s].draft;
            tokens[s] = got[s];
            tokens[n_in + s] = d->mtp_host[held ? V + s : s];
            tokens[2 * n_in + s] = held ? got[V + s] : -1;
            keep[s] = !chk || held ? 1 : 0;
        }
    }
    for (size_t i = 0; i < runs.size() && run_key; i++)
    {
        // the rows kept: the first, and each one after whose token is the id drawn at the row before it
        const uint32_t s0 = runs[i].tok_offset;
        uint32_t k = 1;
        while (k < runs[i].n_tokens && tokens[s0 + k - 1] == seqs[s0 + k].token)
            k++;
        uint8_t & hf = m.rs_half[seqs[s0].slot];
        hf = QML_CAST(uint8_t, (hf + k) % rs_parts(m));
    }
    for (uint32_t s = 0; s < n_in && m.rs_half && !run_key; s++)
    {
        const uint32_t hf = m.rs_half[seqs_in[s].slot];
        m.rs_half[seqs_in[s].slot] = QML_CAST(uint8_t, keep[s] ? rs_out(m, hf) : rs_mid(m, hf));
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : ban_bits
//  in: ban — qml_runner_seq_t.ban
// out: its bits of qml_tensor_sample_t's ignore_eog (2 all ids of block_char_china, 4 the kana, 8 kana and simplified-only, 16
//      simplified-only; 32 the other scripts' ids, flag 8)
//------------------------------------------------------------
namespace
{
int32_t ban_bits(uint32_t ban)
{
    const uint32_t c = ban & 7;
    return (c == 1 ? 2 : c == 2 ? 4 : c == 3 ? 8 : c == 4 ? 16 : 0) | ((ban & 8) ? 32 : 0);
}
} // namespace

//------------------------------------------------------------
//Func : enqueue_step
//queues one step with the tokens chosen on the GPU (its graph must exist: run_step made it): its step table and
//sampling table from host table ib, the tokens of rows with from[s] >= 0 copied on the device from row from[s] of the step
//queued before (what it chose), then the graph and its ids to the host table, the table's event after them
//  in: d; seqs, n_seqs (tokens of chained rows ignored); temperature, top_k, top_p, min_p, seed; ib — 0 / 1; from — [n_seqs]
//      or NULL (no chained row)
// out: status
//------------------------------------------------------------
qml_status_t enqueue_step(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n_seqs, const float * temperature, const int32_t * top_k,
                          const float * top_p, const float * min_p, const uint64_t * seed, int ib, const int32_t * from)
{
    size_t o_tok, o_rope, o_attn, to[8];
    offsets(d->max_seqs, o_tok, o_rope, o_attn);
    const size_t tk_bytes = tk_offsets(d->max_seqs, to);
    uint8_t * ih = ib ? d->in_host2 : d->in_host, * th = ib ? d->tk_host2 : d->tk_host;
    int32_t * tok = QML_CAST(int32_t *, QML_CAST(void *, ih + o_tok)), * rope = QML_CAST(int32_t *, QML_CAST(void *, ih + o_rope));
    uint32_t * attn = QML_CAST(uint32_t *, QML_CAST(void *, ih + o_attn));
    int32_t * sel = QML_CAST(int32_t *, QML_CAST(void *, ih + steer_sel_of(d->max_seqs, o_attn)));
    uint32_t * rr = QML_CAST(uint32_t *, QML_CAST(void *, sel + d->max_seqs));   // the recurrent rows (offsets)
    const qml_runner_model_t & m = d->m;
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        tok[s] = from && from[s] >= 0 ? 0 : seqs[s].token;
        rope[3 * s] = QML_CAST(int32_t, seqs[s].slot), rope[3 * s + 1] = QML_CAST(int32_t, seqs[s].pos), rope[3 * s + 2] = seqs[s].rope_pos;
        attn[2 * s] = seqs[s].slot, attn[2 * s + 1] = seqs[s].pos, sel[s] = seqs[s].think_off ? 1 : 0;
        // a chained row reads the half the step before it writes (that step's row is kept when this one is served)
        const uint32_t hf = m.rs_half ? m.rs_half[seqs[s].slot] ^ (from && from[s] >= 0 ? 1u : 0u) : 0u;
        rr[2 * s] = seqs[s].slot + hf * m.n_slots, rr[2 * s + 1] = m.rs_half ? seqs[s].slot + (1u - hf) * m.n_slots : seqs[s].slot;
        (QML_CAST(float *, QML_CAST(void *, th + to[0])))[s] = temperature[s], (QML_CAST(int32_t *, QML_CAST(void *, th + to[1])))[s] = top_k[s];
        (QML_CAST(float *, QML_CAST(void *, th + to[2])))[s] = top_p[s], (QML_CAST(float *, QML_CAST(void *, th + to[3])))[s] = min_p[s];
        (QML_CAST(int32_t *, QML_CAST(void *, th + to[4])))[s] = QML_CAST(int32_t, seqs[s].pos), (QML_CAST(uint64_t *, QML_CAST(void *, th + to[5])))[s] = seed[s];
        (QML_CAST(int32_t *, QML_CAST(void *, th + to[6])))[s] = (seqs[s].ignore_eog ? 1 : 0) | ban_bits(seqs[s].ban);
    }
    auto it = d->graphs.find(gkey_of(d, seqs, n_seqs, true, nullptr));
    bool ok = it != d->graphs.end() && cudaMemcpyAsync(d->in_dev, ih, d->in_bytes, cudaMemcpyHostToDevice, d->st) == cudaSuccess;
    if (it != d->graphs.end())
        it->second.used = ++d->graph_tick;
    // chained rows: runs of consecutive rows taken from consecutive rows of the step before in one copy each
    for (uint32_t s = 0; s < n_seqs && ok && from; )
    {
        if (from[s] < 0)
        {
            s++;
            continue;
        }
        uint32_t n = 1;
        while (s + n < n_seqs && from[s + n] == from[s] + QML_CAST(int32_t, n))
            n++;
        ok = cudaMemcpyAsync(d->in_dev + o_tok + QML_CAST(size_t, s) * 4, d->tk_dev + to[7] + QML_CAST(size_t, from[s]) * 4, QML_CAST(size_t, n) * 4, cudaMemcpyDeviceToDevice,
                             d->st) == cudaSuccess;
        s += n;
    }
    if (!ok || cudaMemcpyAsync(d->tk_dev, th, to[7], cudaMemcpyHostToDevice, d->st) != cudaSuccess || cudaGraphLaunch(it->second.exec, d->st) != cudaSuccess ||
        cudaMemcpyAsync(th + to[7], d->tk_dev + to[7], QML_CAST(size_t, n_seqs) * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess ||
        cudaEventRecord(d->tk_ev[ib], d->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step queued ahead: %s", cudaGetErrorString(cudaGetLastError()));
    (void) tk_bytes;
    d->queued = true;
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_runner_step_wait
//  in: d
// out: none (every queued step done; the step queued ahead still serves a call that matches it)
//------------------------------------------------------------
void qml_runner_step_wait(qml_runner_t * d)
{
    if (!d || !d->queued)
        return;
    cudaStreamSynchronize(d->st);
    d->queued = false;
}

//------------------------------------------------------------
//Func : qml_runner_step_hold
//  in: d
// out: 1 — a step is queued ahead; the call it serves queues no step after its own. 0 — none queued, or an MTP check (a call
//      beside a prefill pass brings no drafts: the check serves none of its rows)
//------------------------------------------------------------
int qml_runner_step_hold(qml_runner_t * d)
{
    if (!d || ((!stages_ahead(d) || d->m.mtp_layers) && (!d->ahead || d->ahead_chk)))
        return 0;
    d->hold = true;
    return 1;
}

namespace
{
//------------------------------------------------------------
//Func : drop_ahead
//before the runner itself computes rows of a slot again (prefill passes, logits steps): the queued steps done and the step
//queued ahead dropped
//  in: d
// out: none
//------------------------------------------------------------
void drop_ahead(qml_runner_t * d)
{
    qml_runner_step_wait(d);
    if (d)
        d->ahead = false, d->ahead_chk = false, stages_drop(d);
}

//------------------------------------------------------------
//Func : check_seqs
//a call of more sequences than one step takes (step_seqs) runs as consecutive steps: every sequence checked before the
//first of them runs (run_step checks only its own)
//  in: d; seqs, n_seqs
// out: QML_OK, QML_ERR_INVALID_ARG (a slot, row or token out of range, a slot twice)
//------------------------------------------------------------
qml_status_t check_seqs(const qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n_seqs)
{
    const qml_runner_model_t & m = d->m;
    std::vector<uint32_t> slots(n_seqs);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const qml_runner_seq_t & q = seqs[s];
        if (q.slot >= m.n_slots || q.pos >= m.max_rows || q.token < 0 || QML_CAST(uint32_t, q.token) >= m.n_vocab)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: sequence %u slot %u row %u token %d", s, q.slot, q.pos,
                                 q.token);
        slots[s] = q.slot;
    }
    std::sort(slots.begin(), slots.end());
    if (std::adjacent_find(slots.begin(), slots.end()) != slots.end())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: a slot twice");
    return QML_OK;
}

//------------------------------------------------------------
//Func : chk_rows
//an MTP check's rows: each sequence's token row, then its draft's row one on (rows 0 .. n - 1, then n .. 2 n - 1), on rows
//past the sequences' own (1: the table of a check queued after another, made before that one's ids are read; 2: the
//furthest rows that check can take, for its graph's key)
//  in: seqs, n; on
// out: the 2 n rows
//------------------------------------------------------------
std::vector<qml_runner_seq_t> chk_rows(const qml_runner_seq_t * seqs, uint32_t n, uint32_t on)
{
    std::vector<qml_runner_seq_t> v(2 * QML_CAST(size_t, n));
    for (uint32_t s = 0; s < n; s++)
    {
        v[s] = seqs[s], v[s].pos += on, v[s].rope_pos += QML_CAST(int32_t, on);
        v[n + s] = v[s], v[n + s].token = seqs[s].draft, v[n + s].pos++, v[n + s].rope_pos++;
    }
    return v;
}

//------------------------------------------------------------
//Func : enqueue_chk
//queues one MTP check with the tokens chosen on the GPU (its graph made: run_step): its step table and sampling table from
//host tables ib. at NULL: the sequences' own rows, tokens and drafts. Otherwise the check after the step queued before it
//(W sequences, sequence s continues its row at[s]): the tables one row on, then qml_tensor_mtp_next sets the tokens and the
//drafts and, where that step's draft held, the rows one further. Then the graph, its ids and proposals to host tables ib,
//their event
//  in: d; seqs, n; temperature, top_k, top_p, min_p, seed; ib — 0 / 1; ge — the step's graph; at — [n] or NULL; W
// out: status
//------------------------------------------------------------
qml_status_t enqueue_chk(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n, const float * temperature, const int32_t * top_k,
                         const float * top_p, const float * min_p, const uint64_t * seed, int ib, cudaGraphExec_t ge, const int32_t * at, uint32_t W)
{
    const qml_runner_model_t & m = d->m;
    size_t o_tok, o_rope, o_attn, to[8];
    offsets(d->max_seqs, o_tok, o_rope, o_attn);
    tk_offsets(d->max_seqs, to);
    const uint32_t S = d->max_seqs, N = m.n_slots;
    const size_t o_rr = steer_sel_of(S, o_attn) + QML_CAST(size_t, S) * 4;
    uint8_t * ih = ib ? d->in_host2 : d->in_host, * th = ib ? d->tk_host2 : d->tk_host;
    int32_t * tok = QML_CAST(int32_t *, QML_CAST(void *, ih + o_tok)), * rope = QML_CAST(int32_t *, QML_CAST(void *, ih + o_rope));
    uint32_t * attn = QML_CAST(uint32_t *, QML_CAST(void *, ih + o_attn)), * rr = QML_CAST(uint32_t *, QML_CAST(void *, ih + o_rr));
    int32_t * sel = QML_CAST(int32_t *, QML_CAST(void *, ih + steer_sel_of(S, o_attn)));
    int32_t * nx = QML_CAST(int32_t *, QML_CAST(void *, d->nx_host[ib]));   // from [S], draft_prev [S], rows_held [S][4]
    const std::vector<qml_runner_seq_t> rows = chk_rows(seqs, n, at ? 1u : 0u);
    for (uint32_t i = 0; i < 2 * n; i++)
    {
        const qml_runner_seq_t & q = rows[i];
        const uint32_t s = i < n ? i : i - n;
        tok[i] = q.token;                                           // after another check: set on the device
        rope[3 * i] = QML_CAST(int32_t, q.slot), rope[3 * i + 1] = QML_CAST(int32_t, q.pos), rope[3 * i + 2] = q.rope_pos;
        attn[2 * i] = q.slot, attn[2 * i + 1] = q.pos, sel[i] = q.think_off ? 1 : 0;
        // the part the slot's state is read from: the one it is in, or after another check the one that check leaves it in
        // where its draft does not hold (rs_mid; where it holds, rs_out: rows_held); a draft row reads the state after its
        // token row (rs_mid)
        const uint32_t r = m.rs_half ? m.rs_half[q.slot] : 0u, r0 = at ? rs_mid(m, r) : r;
        rr[2 * i] = q.slot + (i >= n ? rs_mid(m, r0) : r0) * N, rr[2 * i + 1] = q.slot + rs_out(m, r0) * N;
        (QML_CAST(float *, QML_CAST(void *, th + to[0])))[i] = temperature[s], (QML_CAST(int32_t *, QML_CAST(void *, th + to[1])))[i] = top_k[s];
        (QML_CAST(float *, QML_CAST(void *, th + to[2])))[i] = top_p[s], (QML_CAST(float *, QML_CAST(void *, th + to[3])))[i] = min_p[s];
        (QML_CAST(int32_t *, QML_CAST(void *, th + to[4])))[i] = QML_CAST(int32_t, q.pos), (QML_CAST(uint64_t *, QML_CAST(void *, th + to[5])))[i] = seed[s];
        (QML_CAST(int32_t *, QML_CAST(void *, th + to[6])))[i] = (q.ignore_eog ? 1 : 0) | ban_bits(q.ban);
    }
    for (uint32_t s = 0; s < n && at; s++)
    {
        const uint32_t slot = seqs[s].slot, r1 = rs_out(m, m.rs_half ? m.rs_half[slot] : 0u);
        nx[s] = at[s], nx[S + s] = seqs[s].draft;
        uint32_t * h = QML_CAST(uint32_t *, QML_CAST(void *, nx + 2 * S + 4 * s));
        h[0] = slot + r1 * N, h[1] = slot + rs_out(m, r1) * N, h[2] = slot + rs_mid(m, r1) * N, h[3] = slot + rs_out(m, r1) * N;
    }
    bool ok = cudaMemcpyAsync(d->in_dev, ih, d->in_bytes, cudaMemcpyHostToDevice, d->st) == cudaSuccess &&
              cudaMemcpyAsync(d->tk_dev, th, to[7], cudaMemcpyHostToDevice, d->st) == cudaSuccess &&
              (!at || cudaMemcpyAsync(d->nx_dev, nx, QML_CAST(size_t, S) * 24, cudaMemcpyHostToDevice, d->st) == cudaSuccess);
    if (ok && at)
    {
        qml_tensor_mtp_next_t p{};
        const int32_t * nd = QML_CAST(const int32_t *, QML_CAST(const void *, d->nx_dev));
        p.V = n, p.V_prev = W, p.from = nd, p.draft_prev = nd + S, p.rows_held = QML_CAST(const uint32_t *, QML_CAST(const void *, nd + 2 * S));
        p.got = QML_CAST(const int32_t *, QML_CAST(const void *, d->tk_dev + to[7])), p.prop = d->mtp_ids;
        p.eog_ids = d->eog_dev, p.n_eog = d->eog_dev ? m.n_eog : 0;
        p.tok = QML_CAST(int32_t *, QML_CAST(void *, d->in_dev + o_tok)), p.rope = QML_CAST(int32_t *, QML_CAST(void *, d->in_dev + o_rope));
        p.attn = QML_CAST(uint32_t *, QML_CAST(void *, d->in_dev + o_attn)), p.pos = QML_CAST(int32_t *, QML_CAST(void *, d->tk_dev + to[4]));
        p.rows = QML_CAST(uint32_t *, QML_CAST(void *, d->in_dev + o_rr));
        ok = qml_tensor_mtp_next(&p, d->st) == QML_TENSOR_OK;
    }
    if (!ok || cudaGraphLaunch(ge, d->st) != cudaSuccess ||
        cudaMemcpyAsync(th + to[7], d->tk_dev + to[7], QML_CAST(size_t, 2 * n) * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess ||
        cudaMemcpyAsync(ib ? d->mtp_host2 : d->mtp_host, d->mtp_ids, QML_CAST(size_t, 2 * n) * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess ||
        cudaEventRecord(d->tk_ev[ib], d->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "MTP check queued: %s", cudaGetErrorString(cudaGetLastError()));
    d->queued = true;
    return QML_OK;
}

//------------------------------------------------------------
//Func : step_chk
//qml_runner_step_tokens for an MTP check with the step overlap: the check queued ahead serves the call when every sequence
//brings what it was made for (slot, rows, token, draft, sampling); otherwise the call's own check is queued. Then the check
//after it is queued before this one's ids are read (its tokens, drafts and rows set on the device: enqueue_chk), unless
//held (qml_runner_step_hold), a row would pass the slot's last, or its graph is not made yet
//  in: d; seqs, n (each with its draft); temperature, top_k, top_p, min_p, seed; tokens (out) [3 n] as run_step's
// out: status
//------------------------------------------------------------
qml_status_t step_chk(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n, const float * temperature, const int32_t * top_k,
                      const float * top_p, const float * min_p, const uint64_t * seed, int32_t * tokens)
{
    const qml_runner_model_t & m = d->m;
    const bool hold = d->hold;
    d->hold = false;
    std::vector<uint32_t> slots(n);
    for (uint32_t s = 0; s < n; s++)
    {
        const qml_runner_seq_t & q = seqs[s];
        if (q.slot >= m.n_slots || q.pos + 1 >= m.max_rows || q.token < 0 || QML_CAST(uint32_t, q.token) >= m.n_vocab || !q.has_draft || q.draft < 0 ||
            QML_CAST(uint32_t, q.draft) >= m.n_vocab || (q.ignore_eog && !d->eog_dev))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: sequence %u", s);
        slots[s] = q.slot;
    }
    std::sort(slots.begin(), slots.end());
    if (std::adjacent_find(slots.begin(), slots.end()) != slots.end())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: a slot twice");
    size_t to[8];
    tk_offsets(d->max_seqs, to);
    // served: every sequence has the row of the check queued ahead it was made for (at)
    std::vector<int32_t> at(n, -1);
    bool served = d->ahead && d->ahead_chk;
    for (uint32_t s = 0; s < n && served; s++)
    {
        served = false;
        for (uint32_t a = 0; a < d->ahead_seqs.size(); a++)
            if (seqs[s].slot == d->ahead_seqs[a].slot)
            {
                served = seqs[s].pos == d->ahead_seqs[a].pos && seqs[s].rope_pos == d->ahead_seqs[a].rope_pos && seqs[s].token == d->ahead_tok[a] &&
                         seqs[s].draft == d->ahead_draft[a] && QML_FLOAT_EQ(temperature[s], d->ahead_t[a]) && top_k[s] == d->ahead_k[a] &&
                         QML_FLOAT_EQ(top_p[s], d->ahead_tp[a]) && QML_FLOAT_EQ(min_p[s], d->ahead_mp[a]) && seed[s] == d->ahead_seed[a] &&
                         seqs[s].think_off == d->ahead_seqs[a].think_off && !seqs[s].ignore_eog == !d->ahead_seqs[a].ignore_eog &&
                         seqs[s].ban == d->ahead_seqs[a].ban;
                at[s] = QML_CAST(int32_t, a);
                break;
            }
    }
    int ib = 0;
    uint32_t W = n;                                                 // sequences of the step that serves the call
    if (served)
        ib = d->ahead_ib, W = QML_CAST(uint32_t, d->ahead_seqs.size());
    else
    {
        drop_ahead(d);
        const std::vector<qml_runner_seq_t> rows = chk_rows(seqs, n, 0);
        auto it = d->graphs.find(gkey_of(d, rows.data(), 2 * n, true, nullptr) | 0x8000u);
        bool first = false;                                         // a sequence at row 0: its states from zero (run_step's rec_reset)
        for (uint32_t s = 0; s < n; s++)
            first = first || seqs[s].pos == 0;
        if (it == d->graphs.end() || first)
        {
            // the step's graph not made yet, or a sequence starting here: run_step (its sampling table from the host table's
            // first n rows)
            for (uint32_t s = 0; s < n; s++)
            {
                (QML_CAST(float *, QML_CAST(void *, d->tk_host + to[0])))[s] = temperature[s], (QML_CAST(int32_t *, QML_CAST(void *, d->tk_host + to[1])))[s] = top_k[s];
                (QML_CAST(float *, QML_CAST(void *, d->tk_host + to[2])))[s] = top_p[s], (QML_CAST(float *, QML_CAST(void *, d->tk_host + to[3])))[s] = min_p[s];
                (QML_CAST(int32_t *, QML_CAST(void *, d->tk_host + to[4])))[s] = QML_CAST(int32_t, seqs[s].pos), (QML_CAST(uint64_t *, QML_CAST(void *, d->tk_host + to[5])))[s] = seed[s];
                (QML_CAST(int32_t *, QML_CAST(void *, d->tk_host + to[6])))[s] = (seqs[s].ignore_eog ? 1 : 0) | ban_bits(seqs[s].ban);
            }
            return run_step(d, seqs, n, nullptr, true, tokens);
        }
        it->second.used = ++d->graph_tick;
        for (uint32_t s = 0; s < n; s++)
            at[s] = QML_CAST(int32_t, s);
        const qml_status_t r = enqueue_chk(d, seqs, n, temperature, top_k, top_p, min_p, seed, 0, it->second.exec, nullptr, 0);
        if (r != QML_OK)
            return r;
    }
    // the check after this call's: its rows one on (two where the draft holds), its graph by the furthest rows it can take
    bool room = !hold;
    for (uint32_t s = 0; s < n && room; s++)
        room = seqs[s].pos + 3 < m.max_rows;
    const std::vector<qml_runner_seq_t> up = chk_rows(seqs, n, 2);
    auto nt = room ? d->graphs.find(gkey_of(d, up.data(), 2 * n, true, nullptr) | 0x8000u) : d->graphs.end();
    d->ahead = false, d->ahead_chk = false;
    if (nt != d->graphs.end() && enqueue_chk(d, seqs, n, temperature, top_k, top_p, min_p, seed, 1 - ib, nt->second.exec, at.data(), W) == QML_OK)
    {
        nt->second.used = ++d->graph_tick;
        d->ahead = true, d->ahead_chk = true, d->ahead_ib = 1 - ib;
        d->ahead_seqs.assign(seqs, seqs + n);
        d->ahead_t.assign(temperature, temperature + n), d->ahead_k.assign(top_k, top_k + n);
        d->ahead_tp.assign(top_p, top_p + n), d->ahead_mp.assign(min_p, min_p + n), d->ahead_seed.assign(seed, seed + n);
        d->ahead_tok.assign(n, -1), d->ahead_draft.assign(n, -1);
    }
    if (cudaEventSynchronize(d->tk_ev[ib]) != cudaSuccess)
    {
        drop_ahead(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: %s", cudaGetErrorString(cudaGetLastError()));
    }
    const int32_t * got = QML_CAST(const int32_t *, QML_CAST(const void *, (ib ? d->tk_host2 : d->tk_host) + to[7]));
    const int32_t * prop = ib ? d->mtp_host2 : d->mtp_host;
    for (uint32_t s = 0; s < n; s++)
    {
        // as run_step's: the token row's id, the proposal for the next call, the draft row's id where the draft held (else -1)
        const uint32_t a = QML_CAST(uint32_t, at[s]);
        const bool held = got[a] >= 0 && got[a] == seqs[s].draft;
        tokens[s] = got[a];
        tokens[n + s] = prop[held ? W + a : a];
        tokens[2 * n + s] = held ? got[W + a] : -1;
        if (m.rs_half)
        {
            const uint32_t hf = m.rs_half[seqs[s].slot];
            m.rs_half[seqs[s].slot] = QML_CAST(uint8_t, held ? rs_out(m, hf) : rs_mid(m, hf));
        }
        if (!d->ahead)
            continue;
        // what the next call must bring for the check queued ahead (the engine's draft: the proposal, or the token where the
        // proposal ends generation); a row with NaN or +inf (-1) matches no call
        qml_runner_seq_t & q = d->ahead_seqs[s];
        const int32_t t = held ? got[W + a] : got[a], p = tokens[n + s];
        q.pos += held ? 2u : 1u, q.rope_pos += held ? 2 : 1;
        const bool e = p < 0 || std::find(d->eog_host.begin(), d->eog_host.end(), p) != d->eog_host.end();
        d->ahead_tok[s] = t >= 0 ? t : -1;
        d->ahead_draft[s] = e ? t : p;
        q.token = d->ahead_tok[s], q.draft = d->ahead_draft[s];
    }
    if (!d->ahead)
        qml_runner_step_wait(d);
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : pass_return
//m.expert_lend_pass: after prefill passes the first decode step frees their buffers and the cache takes their memory back
//  in: d
// out: none
//------------------------------------------------------------
static void pass_return(qml_runner * d)
{
    if (!(d->xc_lend.users & 2u))
        return;
    cudaStreamSynchronize(d->st);
    pf_release(d);
    if (xlend_set(d, 2, false) != QML_OK)
        qml_log(QML_LOG_WARN, "runner", "--expert-host lend: the cache could not take its slots back (%s)", qml_last_error_detail());
}

//------------------------------------------------------------
//Func : qml_runner_step
//  in: d; seqs, n_seqs; logits (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_runner_step(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n_seqs, float * logits)
{
    if (!d || !seqs || !logits || !n_seqs || n_seqs > d->max_seqs)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step of %u sequences (1 .. %u)", n_seqs, d ? d->max_seqs : 0);
    pass_return(d);
    if (n_seqs <= d->step_seqs)
        return run_step(d, seqs, n_seqs, logits, false, nullptr);
    // more sequences than one step takes: consecutive steps of step_seqs
    qml_status_t r = check_seqs(d, seqs, n_seqs);
    for (uint32_t s0 = 0; r == QML_OK && s0 < n_seqs; s0 += d->step_seqs)
        r = run_step(d, seqs + s0, std::min(d->step_seqs, n_seqs - s0), logits + QML_CAST(size_t, s0) * d->m.n_vocab, false, nullptr);
    return r;
}

//------------------------------------------------------------
//Func : qml_runner_step_tokens
//  in: d; seqs, n_seqs; temperature, top_k, top_p, min_p, seed; tokens (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_runner_step_tokens(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n_seqs, const float * temperature, const int32_t * top_k,
                                    const float * top_p, const float * min_p, const uint64_t * seed, int32_t * tokens)
{
    if (!d || !seqs || !temperature || !top_k || !top_p || !min_p || !seed || !tokens || !n_seqs || n_seqs > d->max_seqs)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step with sampling: arguments");
    pass_return(d);
    const uint32_t lim = d->m.mtp_layers && seqs[0].has_draft ? d->step_seqs / 2 : d->step_seqs;   // MTP check: two rows a sequence
    if (n_seqs > lim)
    {
        // more sequences than one step takes: consecutive steps of step_seqs, none of them queued ahead (the step queued
        // for one part would be dropped by the next part's and its rows computed twice)
        qml_status_t r = check_seqs(d, seqs, n_seqs);
        std::vector<int32_t> part(3 * QML_CAST(size_t, lim));      // MTP: a part's ids, proposals, draft rows' ids
        for (uint32_t s0 = 0; r == QML_OK && s0 < n_seqs; s0 += lim)
        {
            d->hold = true;
            const uint32_t n = std::min(lim, n_seqs - s0);
            r = qml_runner_step_tokens(d, seqs + s0, n, temperature + s0, top_k + s0, top_p + s0, min_p + s0, seed + s0,
                                       d->m.mtp_layers ? part.data() : tokens + s0);
            if (r == QML_OK && d->m.mtp_layers)
                for (uint32_t k = 0; k < 3; k++)
                    std::copy(part.begin() + k * n, part.begin() + (k + 1) * n, tokens + k * n_seqs + s0);
        }
        return r;
    }
    size_t to[8];
    tk_offsets(d->max_seqs, to);
    if (!tk_alloc(d))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode step with sampling: table");
    const qml_runner_model_t & m = d->m;
    // an MTP check with the step overlap: step_chk (three state parts, or no recurrent / n-gram state)
    // (a GPU of a layer split: qml_runner_step_stages queues them)
    if (m.mtp_layers && seqs[0].has_draft && m.dec_overlap && !m.layer_first && end_of(m) == m.n_layer && !m.ring && d->nx_dev && (rs_parts(m) == 3 || (!m.rec.S && m.ple_kind != QML_TENSOR_PLE_NGRAM)))
        return step_chk(d, seqs, n_seqs, temperature, top_k, top_p, min_p, seed, tokens);
    if (d->ahead_chk)                                               // a check queued ahead serves only checks
        drop_ahead(d);
    const bool hold = d->hold;
    d->hold = false;
    // steps queued ahead: not with a sliding-window ring or MTP layers (their checks: step_chk); recurrent and n-gram states
    // only in two parts (a step queued ahead writes the part its slot does not read: rs_half)
    // nor after a step with several rows of a sequence (proposals checked: which row the next step follows is not known yet)
    bool several = false;
    for (uint32_t s = 1; s < n_seqs; s++)
        several = several || seqs[s].slot == seqs[s - 1].slot;
    if (several && d->ahead)
        drop_ahead(d);
    const bool overlap = m.dec_overlap && !several && !m.ring && !m.mtp_layers && ((!m.rec.S && !m.ple_ngram) || m.rs_half);
    // rows of the step queued ahead serve the sequences of this call they were made for (same slot, row, RoPE position,
    // token, sampling); a sequence without one is deferred (-3: the caller sends it again) and goes into the next step
    // queued ahead (SGLang's overlap: the next batch is set before the results of the last are read)
    std::vector<int32_t> served(n_seqs, -1);
    uint32_t n_served = 0;
    for (uint32_t s = 0; s < n_seqs && d->ahead; s++)
        for (uint32_t a = 0; a < d->ahead_seqs.size(); a++)
            if (seqs[s].slot == d->ahead_seqs[a].slot)
            {
                if (seqs[s].pos == d->ahead_seqs[a].pos && seqs[s].rope_pos == d->ahead_seqs[a].rope_pos && seqs[s].token == d->ahead_tok[a] &&
                    QML_FLOAT_EQ(temperature[s], d->ahead_t[a]) && top_k[s] == d->ahead_k[a] && QML_FLOAT_EQ(top_p[s], d->ahead_tp[a]) && QML_FLOAT_EQ(min_p[s], d->ahead_mp[a]) &&
                    seed[s] == d->ahead_seed[a] && seqs[s].think_off == d->ahead_seqs[a].think_off && !seqs[s].ignore_eog == !d->ahead_seqs[a].ignore_eog &&
                    seqs[s].ban == d->ahead_seqs[a].ban)
                    served[s] = QML_CAST(int32_t, a), n_served++;
                break;
            }
    for (uint32_t s = 0; s < n_seqs; s++)
        if (seqs[s].slot >= m.n_slots || seqs[s].pos >= m.max_rows || seqs[s].token < 0 || QML_CAST(uint32_t, seqs[s].token) >= m.n_vocab ||
            (seqs[s].ignore_eog && !d->eog_dev))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step: sequence %u", s);
    int ib = 0;
    std::vector<int32_t> from(n_seqs, -1);   // the next step: rows chained from this call's step
    if (n_served)
        ib = d->ahead_ib;
    else
    {
        drop_ahead(d);
        for (uint32_t s = 0; s < n_seqs; s++)
        {
            (QML_CAST(float *, QML_CAST(void *, d->tk_host + to[0])))[s] = temperature[s], (QML_CAST(int32_t *, QML_CAST(void *, d->tk_host + to[1])))[s] = top_k[s];
            (QML_CAST(float *, QML_CAST(void *, d->tk_host + to[2])))[s] = top_p[s], (QML_CAST(float *, QML_CAST(void *, d->tk_host + to[3])))[s] = min_p[s];
            (QML_CAST(int32_t *, QML_CAST(void *, d->tk_host + to[4])))[s] = QML_CAST(int32_t, seqs[s].pos), (QML_CAST(uint64_t *, QML_CAST(void *, d->tk_host + to[5])))[s] = seed[s];
            (QML_CAST(int32_t *, QML_CAST(void *, d->tk_host + to[6])))[s] = (seqs[s].ignore_eog ? 1 : 0) | ban_bits(seqs[s].ban);
        }
        // the first call of a graph makes it; without overlap one step at a time
        if (!overlap || d->graphs.find(gkey_of(d, seqs, n_seqs, true, nullptr)) == d->graphs.end())
            return run_step(d, seqs, n_seqs, nullptr, true, tokens);
        const qml_status_t r = enqueue_step(d, seqs, n_seqs, temperature, top_k, top_p, min_p, seed, 0, nullptr);
        if (r != QML_OK)
            return r;
        for (uint32_t s = 0; s < n_seqs; s++)
            served[s] = QML_CAST(int32_t, s);
    }
    // the next step queued ahead: served rows one row on with the tokens this call's step chooses, deferred ones as sent;
    // not when a row would pass the slot's last or the step's graph is not made yet (the next call makes it)
    bool room = overlap && !hold;
    std::vector<qml_runner_seq_t> next(seqs, seqs + n_seqs);
    for (uint32_t s = 0; s < n_seqs; s++)
        if (served[s] >= 0)
        {
            next[s].pos++, next[s].rope_pos++, from[s] = served[s];
            room = room && next[s].pos < m.max_rows;
        }
    room = room && d->graphs.find(gkey_of(d, next.data(), n_seqs, true, nullptr)) != d->graphs.end();
    const std::vector<int32_t> prev_from = served;
    d->ahead = false;
    if (room && enqueue_step(d, next.data(), n_seqs, temperature, top_k, top_p, min_p, seed, 1 - ib, from.data()) == QML_OK)
    {
        d->ahead = true, d->ahead_ib = 1 - ib;
        d->ahead_seqs = next;
        d->ahead_t.assign(temperature, temperature + n_seqs), d->ahead_k.assign(top_k, top_k + n_seqs);
        d->ahead_tp.assign(top_p, top_p + n_seqs), d->ahead_mp.assign(min_p, min_p + n_seqs), d->ahead_seed.assign(seed, seed + n_seqs);
    }
    if (cudaEventSynchronize(d->tk_ev[ib]) != cudaSuccess)
    {
        drop_ahead(d);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: %s", cudaGetErrorString(cudaGetLastError()));
    }
    const int32_t * got = QML_CAST(const int32_t *, QML_CAST(const void *, (ib ? d->tk_host2 : d->tk_host) + to[7]));
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        tokens[s] = prev_from[s] >= 0 ? got[prev_from[s]] : -3;
        if (prev_from[s] >= 0 && m.rs_half)                    // the row is kept: the slot's state in the half it wrote
            m.rs_half[seqs[s].slot] ^= 1u;
    }
    if (d->ahead)
    {
        // the tokens the next call must bring: the ids returned (served rows), the tokens sent (deferred rows)
        d->ahead_tok.resize(n_seqs);
        for (uint32_t s = 0; s < n_seqs; s++)
            d->ahead_tok[s] = prev_from[s] >= 0 ? tokens[s] : seqs[s].token;
    }
    else
        qml_runner_step_wait(d);
    return QML_OK;
}

//------------------------------------------------------------
//Type : stage_step_t — one decode step queued over the GPUs of a layer split: its host tables, the hidden rows handed to each
//GPU past the first (in that GPU's memory, their event on the GPU before), the ids it chose (last GPU) and what it computes
//------------------------------------------------------------
struct stage_step_t
{
    uint8_t *                     in_host = nullptr, * tk_host = nullptr;   // step table and sampling table (pinned)
    std::vector<float *>          hand;                     // [n_gpus]: rows into GPU g (NULL for GPU 0)
    std::vector<cudaEvent_t>      hand_ev;                  // [n_gpus]: after the copy into GPU g (an event of GPU g - 1)
    int32_t *                     ids = nullptr;            // [step_seqs] the chosen ids (last GPU)
    cudaEvent_t                   ids_ev = nullptr, done = nullptr;   // after ids; after their copy to tk_host
    bool                          busy = false;             // launched since done was last waited for
    int32_t *                     prop = nullptr;           // MTP: [step_seqs] the MTP layer's proposals (pinned)
    bool                          chk = false;              // an MTP check: each sequence's token row and draft row
    std::vector<qml_runner_seq_t> seqs;                     // the sequences (token: valid when tok_set)
    std::vector<float>            t, tp, mp;
    std::vector<int32_t>          k;
    std::vector<uint64_t>         seed;
};

//------------------------------------------------------------
//Type : stage_queue_t — qml_runner_step_stages' state: the runners in layer order, the step records and those queued ahead
//------------------------------------------------------------
struct stage_queue_t
{
    std::vector<qml_runner_t *>   st;
    std::vector<stage_step_t>     step;
    std::vector<uint32_t>         ahead;                    // records of the steps queued for the next call
};

namespace
{
//------------------------------------------------------------
//Func : stages_ahead
//  in: d — GPU 0's runner
// out: true — steps over the GPUs are queued ahead
//------------------------------------------------------------
bool stages_ahead(const qml_runner_t * d)
{
    return d->sq && !d->sq->ahead.empty();
}

//------------------------------------------------------------
//Func : stages_drop
//  in: d — GPU 0's runner (its stream idle)
// out: none (the steps queued ahead serve no call)
//------------------------------------------------------------
void stages_drop(qml_runner_t * d)
{
    if (d->sq)
        d->sq->ahead.clear();
}

//------------------------------------------------------------
//Func : stages_free
//  in: d — GPU 0's runner (the other GPUs' streams idle or gone)
// out: none
//------------------------------------------------------------
void stages_free(qml_runner_t * d)
{
    if (!d->sq)
        return;
    for (stage_step_t & q : d->sq->step)
    {
        if (q.done && q.busy)
            cudaEventSynchronize(q.done);
        cudaFreeHost(q.in_host), cudaFreeHost(q.tk_host), cudaFreeHost(q.prop), cudaFree(q.ids);
        for (float * h : q.hand)
            cudaFree(h);
        for (cudaEvent_t ev : q.hand_ev)
            if (ev)
                cudaEventDestroy(ev);
        if (q.ids_ev)
            cudaEventDestroy(q.ids_ev);
        if (q.done)
            cudaEventDestroy(q.done);
    }
    delete d->sq;
    d->sq = nullptr;
}

//------------------------------------------------------------
//Func : stage_take
//a step record that is neither queued ahead nor in use by this call (its last step waited for), or a new one
//  in: x; used — the records of this call
// out: its index, or -1 (no memory, a CUDA error)
//------------------------------------------------------------
int stage_take(stage_queue_t & x, const std::vector<uint32_t> & used)
{
    const auto in = [](const std::vector<uint32_t> & v, uint32_t i) { return std::find(v.begin(), v.end(), i) != v.end(); };
    for (uint32_t i = 0; i < x.step.size(); i++)
        if (!in(used, i) && !in(x.ahead, i))
        {
            if (x.step[i].busy && cudaEventSynchronize(x.step[i].done) != cudaSuccess)
                return -1;
            x.step[i].busy = false;
            return QML_CAST(int, i);
        }
    const uint32_t G = QML_CAST(uint32_t, x.st.size());
    qml_runner_t * d0 = x.st[0], * dl = x.st[G - 1];
    size_t to[8];
    const size_t rows = QML_CAST(size_t, d0->step_seqs), row_bytes = QML_CAST(size_t, d0->m.n_embd) * (d0->m.wide_n ? d0->m.wide_n : 1) * 4;
    x.step.emplace_back();
    stage_step_t & q = x.step.back();
    q.hand.assign(G, nullptr), q.hand_ev.assign(G, nullptr);
    bool ok = cudaMallocHost(&q.in_host, d0->in_bytes) == cudaSuccess && cudaMallocHost(&q.tk_host, tk_offsets(dl->max_seqs, to)) == cudaSuccess &&
              (!dl->m.mtp_layers || cudaMallocHost(&q.prop, rows * 4) == cudaSuccess);
    for (uint32_t g = 1; g < G && ok; g++)
        ok = cudaSetDevice(QML_CAST(int, g)) == cudaSuccess && cudaMalloc(&q.hand[g], rows * row_bytes) == cudaSuccess &&
             cudaSetDevice(QML_CAST(int, g - 1)) == cudaSuccess && cudaEventCreateWithFlags(&q.hand_ev[g], cudaEventDisableTiming) == cudaSuccess;
    ok = ok && cudaSetDevice(QML_CAST(int, G - 1)) == cudaSuccess && cudaMalloc(&q.ids, rows * 4) == cudaSuccess &&
         cudaEventCreateWithFlags(&q.ids_ev, cudaEventDisableTiming) == cudaSuccess && cudaEventCreateWithFlags(&q.done, cudaEventDisableTiming) == cudaSuccess;
    return ok ? QML_CAST(int, x.step.size() - 1) : -1;          // a half-made record: freed with the others (stages_free)
}

//------------------------------------------------------------
//Func : stage_graph
//  in: d — a GPU's runner; seqs, n — a step's sequences; chk — an MTP check (two rows a sequence: chk_rows)
// out: the step's graph on that GPU, or NULL (not made yet: run_step)
//------------------------------------------------------------
qml_runner::graph_t * stage_graph(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n, bool chk)
{
    const std::vector<qml_runner_seq_t> rows = chk ? chk_rows(seqs, n, 0) : std::vector<qml_runner_seq_t>();
    auto it = d->graphs.find(chk ? gkey_of(d, rows.data(), 2 * n, true, nullptr) | 0x8000u : gkey_of(d, seqs, n, true, nullptr));
    return it == d->graphs.end() ? nullptr : &it->second;
}

//------------------------------------------------------------
//Func : stages_ready
//  in: x; seqs, n — a step's sequences; chk — an MTP check
// out: true — every GPU has the step's graph (run_step made it) and no sequence starts at row 0 (its states from zero: run_step)
//------------------------------------------------------------
bool stages_ready(const stage_queue_t & x, const qml_runner_seq_t * seqs, uint32_t n, bool chk = false)
{
    for (uint32_t s = 0; s < n; s++)
        if (!seqs[s].pos)
            return false;
    for (qml_runner_t * d : x.st)
        if (!stage_graph(d, seqs, n, chk))
            return false;
    return true;
}

//------------------------------------------------------------
//Func : stage_launch
//queues the step of record i over the GPUs in layer order: each GPU's tables, on GPU 0 the tokens of chained rows from the
//last GPU's memory after the step that chooses them, past GPU 0 the hidden rows after their copy, the GPU's graph, then
//its rows to the next GPU's memory or (last GPU) the ids to the record and the host
//  in: x; i — the record (seqs and sampling filled); from — [n][2]: the record and row whose id is the row's token, or
//      record -1 (the row's own token). An MTP check (q.chk): the token rows, then the draft rows (enqueue_chk), none chained
// out: status
//------------------------------------------------------------
qml_status_t stage_launch(stage_queue_t & x, uint32_t i, const std::vector<std::pair<int32_t, uint32_t>> & from)
{
    stage_step_t & q = x.step[i];
    const uint32_t G = QML_CAST(uint32_t, x.st.size()), V = QML_CAST(uint32_t, q.seqs.size()), n = q.chk ? 2 * V : V;
    const std::vector<qml_runner_seq_t> rows = q.chk ? chk_rows(q.seqs.data(), V, 0) : q.seqs;
    const qml_runner_model_t & m = x.st[0]->m;
    const uint32_t S = x.st[0]->max_seqs;
    size_t o_tok, o_rope, o_attn, to[8];
    offsets(S, o_tok, o_rope, o_attn);
    tk_offsets(S, to);
    int32_t * tok = QML_CAST(int32_t *, QML_CAST(void *, q.in_host + o_tok)), * rope = QML_CAST(int32_t *, QML_CAST(void *, q.in_host + o_rope));
    uint32_t * attn = QML_CAST(uint32_t *, QML_CAST(void *, q.in_host + o_attn));
    int32_t * sel = QML_CAST(int32_t *, QML_CAST(void *, q.in_host + steer_sel_of(S, o_attn)));
    uint32_t * rr = QML_CAST(uint32_t *, QML_CAST(void *, sel + S));
    uint8_t * th = q.tk_host;
    for (uint32_t s = 0; s < n; s++)
    {
        const qml_runner_seq_t & a = rows[s];
        const uint32_t c = s < V ? s : s - V;                    // its sequence
        const bool chained = from[s].first >= 0;
        tok[s] = chained ? 0 : a.token;
        rope[3 * s] = QML_CAST(int32_t, a.slot), rope[3 * s + 1] = QML_CAST(int32_t, a.pos), rope[3 * s + 2] = a.rope_pos;
        attn[2 * s] = a.slot, attn[2 * s + 1] = a.pos, sel[s] = a.think_off ? 1 : 0;
        // a chained row reads the half the step before it writes (enqueue_step)
        const uint32_t hf = m.rs_half ? m.rs_half[a.slot] ^ (chained ? 1u : 0u) : 0u;
        rr[2 * s] = a.slot + (s < V ? hf : rs_mid(m, hf)) * m.n_slots, rr[2 * s + 1] = a.slot + rs_out(m, hf) * m.n_slots;
        (QML_CAST(float *, QML_CAST(void *, th + to[0])))[s] = q.t[c], (QML_CAST(int32_t *, QML_CAST(void *, th + to[1])))[s] = q.k[c];
        (QML_CAST(float *, QML_CAST(void *, th + to[2])))[s] = q.tp[c], (QML_CAST(float *, QML_CAST(void *, th + to[3])))[s] = q.mp[c];
        (QML_CAST(int32_t *, QML_CAST(void *, th + to[4])))[s] = QML_CAST(int32_t, a.pos), (QML_CAST(uint64_t *, QML_CAST(void *, th + to[5])))[s] = q.seed[c];
        (QML_CAST(int32_t *, QML_CAST(void *, th + to[6])))[s] = (a.ignore_eog ? 1 : 0) | ban_bits(a.ban);
    }
    const size_t hb = QML_CAST(size_t, n) * m.n_embd * (m.wide_n ? m.wide_n : 1) * 4;
    q.busy = true;
    for (uint32_t g = 0; g < G; g++)
    {
        qml_runner_t * d = x.st[g];
        const bool last = g + 1 == G;
        bool ok = cudaSetDevice(QML_CAST(int, g)) == cudaSuccess;
        qml_runner::graph_t * ge = stage_graph(d, q.seqs.data(), V, q.chk);
        ok = ok && ge && cudaMemcpyAsync(d->in_dev, q.in_host, d->in_bytes, cudaMemcpyHostToDevice, d->st) == cudaSuccess;
        for (uint32_t s = 0; s < n && !g && ok; )
        {
            const int32_t f = from[s].first;
            uint32_t c = 1;
            while (f >= 0 && s + c < n && from[s + c].first == f && from[s + c].second == from[s].second + c)
                c++;
            if (f >= 0)
                ok = cudaStreamWaitEvent(d->st, x.step[QML_CAST(size_t, f)].ids_ev, 0) == cudaSuccess &&
                     cudaMemcpyPeerAsync(d->in_dev + o_tok + QML_CAST(size_t, s) * 4, 0, x.step[QML_CAST(size_t, f)].ids + from[s].second, QML_CAST(int, G - 1), QML_CAST(size_t, c) * 4, d->st) == cudaSuccess;
            s += c;
        }
        if (g && ok)
            ok = cudaStreamWaitEvent(d->st, q.hand_ev[g], 0) == cudaSuccess &&
                 cudaMemcpyAsync(m.wide_n ? d->wd.s : d->h, q.hand[g], hb, cudaMemcpyDeviceToDevice, d->st) == cudaSuccess;
        // each GPU's graph was captured with the sampling table's copy before it on its own stream (run_step): the last GPU draws
        if (last && ok)
            ok = cudaMemcpyAsync(d->tk_dev, th, to[7], cudaMemcpyHostToDevice, d->st) == cudaSuccess;
        ok = ok && cudaGraphLaunch(ge->exec, d->st) == cudaSuccess;
        if (ok)
            ge->used = ++d->graph_tick;
        if (!last && ok)
            ok = cudaMemcpyPeerAsync(q.hand[g + 1], QML_CAST(int, g + 1), m.wide_n ? d->wd.s : d->h, QML_CAST(int, g), hb, d->st) == cudaSuccess &&
                 cudaEventRecord(q.hand_ev[g + 1], d->st) == cudaSuccess;
        else if (ok)
            ok = cudaMemcpyAsync(q.ids, d->tk_dev + to[7], QML_CAST(size_t, n) * 4, cudaMemcpyDeviceToDevice, d->st) == cudaSuccess &&
                 cudaEventRecord(q.ids_ev, d->st) == cudaSuccess &&
                 cudaMemcpyAsync(th + to[7], d->tk_dev + to[7], QML_CAST(size_t, n) * 4, cudaMemcpyDeviceToHost, d->st) == cudaSuccess &&
                 (!q.chk || cudaMemcpyAsync(q.prop, d->mtp_ids, QML_CAST(size_t, n) * 4, cudaMemcpyDeviceToHost, d->st) == cudaSuccess) &&
                 cudaEventRecord(q.done, d->st) == cudaSuccess;
        d->queued = true;
        if (!ok)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step queued on GPU %u: %s", g, cudaGetErrorString(cudaGetLastError()));
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : stages_run
//one step of the sequences over the GPUs, each GPU's call after the one before (run_step: makes the step's graphs)
//  in: x; seqs, n; t, k, tp, mp, seed; tokens (out) — [n], with MTP layers [3 n] (qml_runner_step_tokens)
// out: status
//------------------------------------------------------------
qml_status_t stages_run(stage_queue_t & x, const qml_runner_seq_t * seqs, uint32_t n, const float * t, const int32_t * k, const float * tp,
                        const float * mp, const uint64_t * seed, int32_t * tokens)
{
    std::vector<int32_t> none(QML_CAST(size_t, n) * (x.st[0]->m.mtp_layers ? 3 : 1));                              // the ids of a GPU before the last (none are drawn there)
    qml_status_t r = QML_OK;
    for (uint32_t g = 0; g < x.st.size() && r == QML_OK; g++)
    {
        const bool last = g + 1 == x.st.size();
        if (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step: GPU %u: %s", g, cudaGetErrorString(cudaGetLastError()));
        if (g)
        {
            void * ev = nullptr;
            const float * rows = qml_runner_hand_out(x.st[g - 1], 0, &ev);
            qml_runner_hand_in(x.st[g], rows, QML_CAST(int32_t, g - 1), ev);
        }
        r = qml_runner_step_tokens(x.st[g], seqs, n, t, k, tp, mp, seed, last ? tokens : none.data());
    }
    return r;
}

//------------------------------------------------------------
//Func : stages_chk
//qml_runner_step_stages for MTP checks: the sequences in one part a GPU; as soon as a part's results are on the host, the check
//after it is queued with its tokens, drafts and rows, so GPU 0 starts it while the next GPU still computes another part. A
//check queued ahead writes the two state parts its slot is not in (three parts a slot, rs_parts): one that serves no call costs
//nothing but its time. The answers are those of one check at a time (run_step)
//  in: x (its steps queued ahead: checks); seqs, n_seqs (each with its draft); t, k, tp, mp, seed; hold — queue nothing ahead
//  in: tokens (out) — [3 n_seqs] as run_step's
// out: status (after a failure: the caller waits for the GPUs)
//------------------------------------------------------------
qml_status_t stages_chk(stage_queue_t & x, const qml_runner_seq_t * seqs, uint32_t n_seqs, const float * t, const int32_t * k, const float * tp,
                        const float * mp, const uint64_t * seed, bool hold, int32_t * tokens)
{
    qml_runner_t * d0 = x.st[0], * dl = x.st.back();
    const qml_runner_model_t & m = d0->m;
    const uint32_t G = QML_CAST(uint32_t, x.st.size());
    size_t to[8];
    tk_offsets(d0->max_seqs, to);
    const auto part_of = [&](uint32_t n) { return std::max(1u, std::min((n + G - 1) / G, d0->step_seqs / 2)); };
    const auto fill = [&](stage_step_t & q, const std::vector<uint32_t> & ix, const std::vector<qml_runner_seq_t> & v) {
        q.chk = true, q.seqs = v;
        q.t.clear(), q.k.clear(), q.tp.clear(), q.mp.clear(), q.seed.clear();
        for (uint32_t s : ix)
            q.t.push_back(t[s]), q.k.push_back(k[s]), q.tp.push_back(tp[s]), q.mp.push_back(mp[s]), q.seed.push_back(seed[s]);
    };
    // the row of a check queued ahead that is a sequence of this call: all it was made for the same
    std::vector<std::pair<int32_t, uint32_t>> at(n_seqs, { -1, 0u });
    std::vector<uint32_t> used, late;                          // records this call reads, in the order they were queued
    for (uint32_t i : x.ahead)
    {
        const stage_step_t & q = x.step[i];
        bool any = false;
        for (uint32_t s = 0; s < n_seqs; s++)
            for (uint32_t c = 0; c < q.seqs.size() && at[s].first < 0; c++)
            {
                const qml_runner_seq_t & a = seqs[s], & b = q.seqs[c];
                if (a.slot == b.slot && a.pos == b.pos && a.rope_pos == b.rope_pos && a.token == b.token && a.draft == b.draft && QML_FLOAT_EQ(t[s], q.t[c]) &&
                    k[s] == q.k[c] && QML_FLOAT_EQ(tp[s], q.tp[c]) && QML_FLOAT_EQ(mp[s], q.mp[c]) && seed[s] == q.seed[c] && a.think_off == b.think_off &&
                    !a.ignore_eog == !b.ignore_eog && a.ban == b.ban)
                    at[s] = { QML_CAST(int32_t, i), c }, any = true;
            }
        if (any)
            used.push_back(i);
    }
    x.ahead.clear();
    for (uint32_t s = 0; s < n_seqs; s++)
        if (at[s].first < 0)
            late.push_back(s);
    std::vector<uint8_t> ready(n_seqs, 0);                      // its results are in tokens
    // sequences without a queued check: queued now, or run at once where a graph is missing or a sequence starts at row 0
    const uint32_t nl = QML_CAST(uint32_t, late.size());
    qml_status_t r;
    for (uint32_t s0 = 0; s0 < nl; )
    {
        // the call's part size, not the late ones': a part whose graph is still missing then keeps its size until it is made
        const uint32_t n = std::min(part_of(n_seqs), nl - s0);
        const std::vector<uint32_t> ix(late.begin() + s0, late.begin() + s0 + n);
        std::vector<qml_runner_seq_t> v;
        for (uint32_t s : ix)
            v.push_back(seqs[s]);
        if (stages_ready(x, v.data(), n, true))
        {
            const int i = stage_take(x, used);
            if (i < 0)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "MTP check over the GPUs: tables");
            fill(x.step[QML_CAST(size_t, i)], ix, v);
            used.push_back(QML_CAST(uint32_t, i));
            if ((r = stage_launch(x, QML_CAST(uint32_t, i), std::vector<std::pair<int32_t, uint32_t>>(2 * n, { -1, 0u }))) != QML_OK)
                return r;
            for (uint32_t c = 0; c < n; c++)
                at[ix[c]] = { i, c };
        }
        else
        {
            stage_step_t now;
            fill(now, ix, v);
            std::vector<int32_t> id(3 * QML_CAST(size_t, n));
            if ((r = stages_run(x, v.data(), n, now.t.data(), now.k.data(), now.tp.data(), now.mp.data(), now.seed.data(), id.data())) != QML_OK)
                return r;
            for (uint32_t c = 0; c < n; c++)
                tokens[ix[c]] = id[c], tokens[n_seqs + ix[c]] = id[n + c], tokens[2 * n_seqs + ix[c]] = id[2 * n + c], ready[ix[c]] = 1;
        }
        s0 += n;
    }
    // the checks after this call's, a part at a time once its sequences' results are here
    const uint32_t part = part_of(n_seqs);
    std::vector<uint32_t> next;
    uint32_t from = 0;                                           // first sequence of the next part to queue
    const auto queue_next = [&]() -> qml_status_t {
        while (!hold && from < n_seqs)
        {
            const uint32_t end = std::min(n_seqs, from + part);
            for (uint32_t s = from; s < end; s++)
                if (!ready[s])
                    return QML_OK;
            std::vector<uint32_t> ix;
            std::vector<qml_runner_seq_t> v;
            const auto eog = [&](int32_t id) { return std::find(dl->eog_host.begin(), dl->eog_host.end(), id) != dl->eog_host.end(); };
            for (uint32_t s = from; s < end; s++)
            {
                // what the next call brings (step_chk): the last token, and the proposal or, where it ends generation, the token
                const bool held = tokens[2 * n_seqs + s] >= 0;
                const int32_t tk = held ? tokens[2 * n_seqs + s] : tokens[s], p = tokens[n_seqs + s];
                qml_runner_seq_t q = seqs[s];
                q.pos += held ? 2u : 1u, q.rope_pos += held ? 2 : 1, q.token = tk, q.draft = p < 0 || eog(p) ? tk : p;
                if (tk < 0 || q.pos + 1 >= m.max_rows || (!q.ignore_eog && (eog(tk) || eog(tokens[s]))))
                    continue;                                       // it ends here
                ix.push_back(s), v.push_back(q);
            }
            from = end;
            const uint32_t n = QML_CAST(uint32_t, v.size());
            if (!n || !stages_ready(x, v.data(), n, true))
                continue;
            std::vector<uint32_t> busy = used;
            busy.insert(busy.end(), next.begin(), next.end());
            const int i = stage_take(x, busy);
            if (i < 0)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "MTP check over the GPUs: tables");
            fill(x.step[QML_CAST(size_t, i)], ix, v);
            next.push_back(QML_CAST(uint32_t, i));
            const qml_status_t q = stage_launch(x, QML_CAST(uint32_t, i), std::vector<std::pair<int32_t, uint32_t>>(2 * n, { -1, 0u }));
            if (q != QML_OK)
                return q;
        }
        return QML_OK;
    };
    if ((r = queue_next()) != QML_OK)
        return r;
    for (uint32_t i : used)
    {
        if (cudaEventSynchronize(x.step[i].done) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "MTP check over the GPUs: %s", cudaGetErrorString(cudaGetLastError()));
        x.step[i].busy = false;
        const int32_t * got = QML_CAST(const int32_t *, QML_CAST(const void *, x.step[i].tk_host + to[7])), * prop = x.step[i].prop;
        const uint32_t W = QML_CAST(uint32_t, x.step[i].seqs.size());
        for (uint32_t s = 0; s < n_seqs; s++)
        {
            if (at[s].first != QML_CAST(int32_t, i))
                continue;
            const uint32_t a = at[s].second;
            const bool held = got[a] >= 0 && got[a] == seqs[s].draft;
            tokens[s] = got[a], tokens[n_seqs + s] = prop[held ? W + a : a], tokens[2 * n_seqs + s] = held ? got[W + a] : -1;
            if (m.rs_half)
            {
                const uint32_t hf = m.rs_half[seqs[s].slot];
                m.rs_half[seqs[s].slot] = QML_CAST(uint8_t, held ? rs_out(m, hf) : rs_mid(m, hf));
            }
            ready[s] = 1;
        }
        if ((r = queue_next()) != QML_OK)
            return r;
    }
    x.ahead = next;
    cudaSetDevice(0);
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_runner_step_stages
//  in: d, n_gpus; seqs, n_seqs; temperature, top_k, top_p, min_p, seed; tokens (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_runner_step_stages(qml_runner_t * const * d, uint32_t n_gpus, const qml_runner_seq_t * seqs, uint32_t n_seqs,
                                    const float * temperature, const int32_t * top_k, const float * top_p, const float * min_p,
                                    const uint64_t * seed, int32_t * tokens)
{
    if (!d || n_gpus < 2 || !d[0] || !seqs || !temperature || !top_k || !top_p || !min_p || !seed || !tokens || !n_seqs || n_seqs > d[0]->max_seqs)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "decode step over the GPUs: arguments");
    qml_runner_t * d0 = d[0];
    qml_status_t r = check_seqs(d0, seqs, n_seqs);
    if (r != QML_OK)
        return r;
    if (!d0->sq)
    {
        d0->sq = new (std::nothrow) stage_queue_t;
        if (!d0->sq)
            return QML_ERR_NO_MEMORY;
        d0->sq->st.assign(d, d + n_gpus);
    }
    stage_queue_t & x = *d0->sq;
    const bool hold = d0->hold;
    d0->hold = false;
    size_t to[8];
    tk_offsets(d0->max_seqs, to);
    const auto fail = [&](qml_status_t e) {
        for (uint32_t g = 0; g < n_gpus; g++)
            if (cudaSetDevice(QML_CAST(int, g)) == cudaSuccess)
                qml_runner_step_wait(d[g]);
        x.ahead.clear();
        cudaSetDevice(0);
        return e;
    };
    if (d0->m.mtp_layers)
    {
        for (uint32_t s = 0; s < n_seqs; s++)
            if (rs_parts(d0->m) != 3 || !seqs[s].has_draft || seqs[s].draft < 0 || QML_CAST(uint32_t, seqs[s].draft) >= d0->m.n_vocab || seqs[s].pos + 1 >= d0->m.max_rows)
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "MTP check over the GPUs: sequence %u without a draft or its row", s));
        r = stages_chk(x, seqs, n_seqs, temperature, top_k, top_p, min_p, seed, hold, tokens);
        return r == QML_OK ? r : fail(r);
    }
    // the row of a step queued ahead that is a sequence of this call: the same slot, row, position, token and sampling
    std::vector<std::pair<int32_t, uint32_t>> at(n_seqs, { -1, 0u });
    std::vector<uint32_t> used, late;                          // records this call reads; sequences no queued step serves
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const qml_runner_seq_t & a = seqs[s];
        for (uint32_t i : x.ahead)
            for (uint32_t c = 0; c < x.step[i].seqs.size(); c++)
            {
                const stage_step_t & q = x.step[i];
                const qml_runner_seq_t & b = q.seqs[c];
                if (a.slot == b.slot && a.pos == b.pos && a.rope_pos == b.rope_pos && a.token == b.token && QML_FLOAT_EQ(temperature[s], q.t[c]) &&
                    top_k[s] == q.k[c] && QML_FLOAT_EQ(top_p[s], q.tp[c]) && QML_FLOAT_EQ(min_p[s], q.mp[c]) && seed[s] == q.seed[c] &&
                    a.think_off == b.think_off && !a.ignore_eog == !b.ignore_eog && a.ban == b.ban)
                    at[s] = { QML_CAST(int32_t, i), c };
            }
        if (at[s].first < 0)
            late.push_back(s);
        else if (std::find(used.begin(), used.end(), QML_CAST(uint32_t, at[s].first)) == used.end())
            used.push_back(QML_CAST(uint32_t, at[s].first));
    }
    x.ahead.clear();
    // a step's sequences: one part a GPU, so that every GPU computes a part at the same time (at most step_seqs a part)
    const auto part_of = [&](uint32_t n) { return std::min((n + n_gpus - 1) / n_gpus, d0->step_seqs); };
    const auto fill = [&](stage_step_t & q, const uint32_t * ix, uint32_t n) {
        q.seqs.clear(), q.t.clear(), q.k.clear(), q.tp.clear(), q.mp.clear(), q.seed.clear();
        for (uint32_t c = 0; c < n; c++)
        {
            const uint32_t s = ix[c];
            q.seqs.push_back(seqs[s]), q.t.push_back(temperature[s]), q.k.push_back(top_k[s]), q.tp.push_back(top_p[s]), q.mp.push_back(min_p[s]), q.seed.push_back(seed[s]);
        }
    };
    // sequences without a queued step: queued now behind the others; where a graph is still missing, or a sequence starts at row
    // 0, run at once (their ids then are on the host: ran)
    std::vector<uint8_t> ran(n_seqs, 0);
    const uint32_t nl = QML_CAST(uint32_t, late.size());
    for (uint32_t s0 = 0; s0 < nl; )
    {
        // the call's part size, not the late ones': a part whose graph is still missing then keeps its size until it is made
        const uint32_t n = std::min(part_of(n_seqs), nl - s0);
        stage_step_t now;
        fill(now, late.data() + s0, n);
        if (stages_ready(x, now.seqs.data(), n))
        {
            const int i = stage_take(x, used);
            if (i < 0)
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode step over the GPUs: tables"));
            fill(x.step[QML_CAST(size_t, i)], late.data() + s0, n);
            used.push_back(QML_CAST(uint32_t, i));
            if ((r = stage_launch(x, QML_CAST(uint32_t, i), std::vector<std::pair<int32_t, uint32_t>>(n, { -1, 0u }))) != QML_OK)
                return fail(r);
            for (uint32_t c = 0; c < n; c++)
                at[late[s0 + c]] = { i, c };
        }
        else
        {
            std::vector<int32_t> id(n);
            if ((r = stages_run(x, now.seqs.data(), n, now.t.data(), now.k.data(), now.tp.data(), now.mp.data(), now.seed.data(), id.data())) != QML_OK)
                return fail(r);
            for (uint32_t c = 0; c < n; c++)
                tokens[late[s0 + c]] = id[c], ran[late[s0 + c]] = 1;
        }
        s0 += n;
    }
    // the next step of every sequence queued ahead, one row on with the token this call gives
    std::vector<uint32_t> next;
    const uint32_t part = part_of(n_seqs);
    std::vector<uint32_t> all(n_seqs);
    std::iota(all.begin(), all.end(), 0u);
    std::vector<std::vector<qml_runner_seq_t>> up;
    bool room = !hold;
    for (uint32_t s0 = 0; s0 < n_seqs && room; s0 += part)
    {
        std::vector<qml_runner_seq_t> v(seqs + s0, seqs + std::min(n_seqs, s0 + part));
        for (uint32_t c = 0; c < v.size() && room; c++)
        {
            v[c].pos++, v[c].rope_pos++, v[c].token = ran[s0 + c] ? tokens[s0 + c] : 0;
            room = v[c].pos < d0->m.max_rows && v[c].token >= 0;
        }
        room = room && stages_ready(x, v.data(), QML_CAST(uint32_t, v.size()));
        up.push_back(std::move(v));
    }
    for (uint32_t p = 0; p < up.size() && room; p++)
    {
        const uint32_t s0 = p * part, n = QML_CAST(uint32_t, up[p].size());
        std::vector<uint32_t> busy = used;
        busy.insert(busy.end(), next.begin(), next.end());
        const int i = stage_take(x, busy);
        if (i < 0)
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "decode step over the GPUs: tables"));
        stage_step_t & q = x.step[QML_CAST(size_t, i)];
        fill(q, all.data() + s0, n);
        q.seqs = up[p];
        std::vector<std::pair<int32_t, uint32_t>> from(n);
        for (uint32_t c = 0; c < n; c++)
            from[c] = ran[s0 + c] ? std::pair<int32_t, uint32_t>{ -1, 0u } : at[s0 + c];
        next.push_back(QML_CAST(uint32_t, i));
        if ((r = stage_launch(x, QML_CAST(uint32_t, i), from)) != QML_OK)
            return fail(r);
    }
    // this call's ids
    for (uint32_t i : used)
    {
        if (cudaEventSynchronize(x.step[i].done) != cudaSuccess)
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "decode step over the GPUs: %s", cudaGetErrorString(cudaGetLastError())));
        x.step[i].busy = false;
    }
    for (uint32_t s = 0; s < n_seqs; s++)
        if (!ran[s])
        {
            tokens[s] = QML_CAST(const int32_t *, QML_CAST(const void *, x.step[QML_CAST(size_t, at[s].first)].tk_host + to[7]))[at[s].second];
            if (d0->m.rs_half)                                 // the row is kept: the slot's state in the half it wrote
                d0->m.rs_half[seqs[s].slot] ^= 1u;
        }
    // the tokens the next call must bring
    for (uint32_t p = 0; p < next.size(); p++)
        for (uint32_t c = 0; c < x.step[next[p]].seqs.size(); c++)
            x.step[next[p]].seqs[c].token = tokens[p * part + c];
    x.ahead = next;
    cudaSetDevice(0);
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Func : pf_kv_bpt
//  in: d
// out: bytes from one row to the next of the K and V rows the prefill attention reads: the pool's, or kvf's (rows of codes
//      and scales)
//------------------------------------------------------------
uint64_t pf_kv_bpt(const qml_runner * d)
{
    return d->m.kv_dtype == QML_DTYPE_I8 ? QML_CAST(uint64_t, 4) * d->m.HKV * d->m.D : d->m.bpt;
}

//------------------------------------------------------------
//Type : pf_kv_t — K and V of a slot's position 0 on one layer, rows pf_kv_bpt apart (cuDNN's plans)
//------------------------------------------------------------
struct pf_kv_t
{
    const char * k, * v;
};

//------------------------------------------------------------
//Func : pf_kv_of
//  in: d; y — the layer; slot
// out: the slot's K and V of the layer as the prefill attention reads them (the pool, or kvf after qml_tensor_kv_f16)
//------------------------------------------------------------
pf_kv_t pf_kv_of(const qml_runner * d, const qml_runner_layer_t & y, uint32_t slot)
{
    const qml_runner_model_t & m = d->m;
    if (m.kv_dtype == QML_DTYPE_I8)
    {
        const char * base = QML_PTR_CAST(const char *, d->kvf) + QML_CAST(uint64_t, d->kvf_row0[slot]) * pf_kv_bpt(d);
        return { base, base + QML_CAST(uint64_t, 2) * m.HKV * m.D };
    }
    const char * base = QML_PTR_CAST(const char *, m.pool) + QML_CAST(uint64_t, slot) * m.span;
    return { base + y.k_off, base + y.v_off };
}

//------------------------------------------------------------
//Func : pf_kvf_set
//rows of codes and scales: kvf's blocks for a pass (each slot's positions 0 .. its last of the pass, in blocks of 256 rows one
//after another), the block table the attention kernels read and qml_tensor_kv_f16's table, on d->st
//  in: d; seqs, n_seqs — the pass's attention table (a slot may come more than once); full, causal — its other tables
// out: QML_TENSOR_OK, QML_TENSOR_E_SPACE (kvf does not fit in GPU memory), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t pf_kvf_set(qml_runner * d, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, const std::vector<qml_tensor_seq_pos_t> & full,
                               const std::vector<qml_tensor_seq_pos_t> * causal)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t bps = m.blk ? m.blk_per_slot : (m.max_rows + 255) / 256;
    std::vector<uint32_t> rows(m.n_slots, 0);
    auto take = [&](const qml_tensor_seq_pos_t & a) {
        if (a.slot < m.n_slots)
            rows[a.slot] = std::max(rows[a.slot], a.pos0 + a.n_tokens);
    };
    for (uint32_t s = 0; s < n_seqs; s++)
        take(seqs[s]);
    for (const qml_tensor_seq_pos_t & a : full)
        take(a);
    for (size_t s = 0; causal && s < causal->size(); s++)
        take((*causal)[s]);
    if (!d->kvf_blk)
    {
        if (cudaMalloc(&d->kvf_blk, QML_CAST(size_t, m.n_slots) * bps * 4) != cudaSuccess)
            return cudaGetLastError(), d->kvf_blk = nullptr, QML_TENSOR_E_SPACE;
        d->kvf_bps = bps, d->kvf_blk_host.assign(QML_CAST(size_t, m.n_slots) * bps, 0), d->kvf_row0.assign(m.n_slots, 0);
    }
    d->kvf_tab_host.clear();
    uint32_t nb = 0;
    for (uint32_t s = 0; s < m.n_slots; s++)
    {
        d->kvf_row0[s] = nb * 256;
        for (uint32_t b = 0; b * 256 < rows[s] && b < bps; b++, nb++)
        {
            d->kvf_blk_host[QML_CAST(size_t, s) * bps + b] = nb * 256;
            d->kvf_tab_host.insert(d->kvf_tab_host.end(), { s, b, std::min<uint32_t>(256, rows[s] - b * 256) });
        }
    }
    if (nb > d->kvf_cap)
    {
        if (cudaStreamSynchronize(d->st) != cudaSuccess)        // nothing of an earlier pass reads the buffer that goes
            return QML_TENSOR_E_CUDA;
        cudaFree(d->kvf);
        d->kvf = nullptr, d->kvf_cap = 0;
        const uint32_t cap = std::max(nb, nb / 4 * 5);
        if (cudaMalloc(&d->kvf, QML_CAST(size_t, cap) * 256 * pf_kv_bpt(d)) != cudaSuccess)
            return cudaGetLastError(), d->kvf = nullptr, QML_TENSOR_E_SPACE;
        d->kvf_cap = cap;
        qml_log(QML_LOG_INFO, "dec", "KV dtype int8: f16 rows for prefill attention, %u blocks of 256 rows (%.1f MiB)", cap,
                QML_CAST(double, QML_CAST(uint64_t, cap) * 256 * pf_kv_bpt(d)) / 1048576.0);
    }
    if (nb > d->kvf_tab_cap)
    {
        if (cudaStreamSynchronize(d->st) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        cudaFree(d->kvf_tab);
        d->kvf_tab = nullptr, d->kvf_tab_cap = 0;
        const uint32_t cap = std::max(nb, nb / 4 * 5);
        if (cudaMalloc(&d->kvf_tab, QML_CAST(size_t, cap) * 12) != cudaSuccess)
            return cudaGetLastError(), d->kvf_tab = nullptr, QML_TENSOR_E_SPACE;
        d->kvf_tab_cap = cap;
    }
    d->kvf_n = nb;
    if ((nb && cudaMemcpyAsync(d->kvf_tab, d->kvf_tab_host.data(), QML_CAST(size_t, nb) * 12, cudaMemcpyHostToDevice, d->st) != cudaSuccess) ||
        cudaMemcpyAsync(d->kvf_blk, d->kvf_blk_host.data(), d->kvf_blk_host.size() * 4, cudaMemcpyHostToDevice, d->st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : pf_attn_of
//the attention call of a prefill pass of T rows on one layer
//  in: d; y — the layer; T; q, out — the pass's attention input and output rows
// out: the call
//------------------------------------------------------------
qml_attention_t pf_attn_of(const qml_runner * d, const qml_runner_layer_t & y, uint32_t T, const void * q, float * out)
{
    const qml_runner_model_t & m = d->m;
    const ldims_t ad = dims_of(m, y);
    qml_attention_t at{};
    at.HQ = m.HQ, at.HKV = ad.HKV, at.D = ad.D, at.n_all = T, at.n_slots = m.n_slots, at.scale = m.kq_scale, at.q = q;
    at.pool = m.pool, at.pool_bytes = m.pool_bytes, at.span = m.span, at.bpt = m.bpt, at.k_off = y.k_off, at.v_off = y.v_off;
    at.out = out, at.out_f32 = 1, at.blk = m.blk, at.blk_per_slot = m.blk_per_slot;
    // (dec_fixed too: the device kind's kernel for head width 256 walks every row's keys in one order from the first, whatever the tile)
    at.any_order = m.batch_invariant && !d->dec_fixed ? 0u : 1u;
    if (m.mla_lat)                                              // latent attention: V = the latent of the K row
        at.Dv = m.mla_lat, at.v_off = y.k_off;
    if (m.kv_dtype == QML_DTYPE_I8)                             // rows of codes and scales: the layer's f16 rows in kvf, by its block table
    {
        at.pool = d->kvf, at.bpt = pf_kv_bpt(d), at.span = QML_CAST(uint64_t, m.max_rows) * at.bpt, at.pool_bytes = QML_CAST(uint64_t, d->kvf_cap) * 256 * at.bpt;
        at.k_off = 0, at.v_off = QML_CAST(uint64_t, 2) * at.HKV * at.D, at.blk = d->kvf_blk, at.blk_per_slot = d->kvf_bps;
    }
    return at;
}

//------------------------------------------------------------
//Func : pf_nk_attn
//whether a layer's prefill attention runs on qml_attention_run: sinks, a sliding window or ring, a shape the device's
//tensor-core attention does not take, or a shape other than the model's (Gemma 4's layer kinds: the cuDNN plans are made for
//the model's)
//  in: d; y — the layer
// out: true for qml_attention_run
//------------------------------------------------------------
bool pf_nk_attn(const qml_runner * d, const qml_runner_layer_t & y)
{
    alignas(16) uint8_t q16[16] = {};
    const qml_attention_t at = pf_attn_of(d, y, 1, q16, QML_CAST(float *, QML_CAST(void *, q16)));
    return has(y.sinks) || y.swa || y.ring_k || d->m.mla_lat || at.D != d->m.D || at.HKV != d->m.HKV || !d->dev->attn_supported(&at);
}

//------------------------------------------------------------
//Func : pf_nk_attn_of
//a qml_attention_run call of a prefill pass on one layer: sinks, window, and the ring of a sliding-window layer, as the decode step's
//  in: d; y — the layer; T; q, out — the pass's attention input and output rows
// out: the call
//------------------------------------------------------------
qml_attention_t pf_nk_attn_of(const qml_runner * d, const qml_runner_layer_t & y, uint32_t T, const void * q, float * out)
{
    const qml_runner_model_t & m = d->m;
    qml_attention_t at = pf_attn_of(d, y, T, q, out);
    at.sinks = has(y.sinks) ? QML_PTR_CAST(const float *, y.sinks.data) : nullptr, at.window = y.swa ? m.window : 0;
    if (y.ring_k)
        at.pool = y.ring_k, at.v_pool = y.ring_v, at.span = QML_CAST(uint64_t, m.ring) * y.ring_rb, at.bpt = y.ring_rb, at.k_off = at.v_off = 0,
        at.pool_bytes = at.span * m.n_slots, at.ring = m.ring, at.blk = nullptr;
    return at;
}

//------------------------------------------------------------
//Func : is_block_exps
//F16 / BF16 experts (float_exps) the device's tensor-core block does not take (DeepSeek-V2-Lite BF16: width 1,408): passes
//past the short-pass block's rows (small_rows_of) run on the one-call expert block (qml_tensor_moe_ffn), which reads
//BF16 weights where they are, at any length
//  in: d
// out: true for those experts
//------------------------------------------------------------
bool is_block_exps(const qml_runner * d)
{
    const qml_runner_model_t & m = d->m;
    if (!m.n_expert || !d->small || m.n_embd % 32)
        return false;
    for (const qml_runner_layer_t & y : d->layers)
        if (has(y.gate_exps) && !d->dev->moe_supported(y.gate_exps.type, y.up_exps.type, y.down_exps.type, m.n_embd, y.gate_exps.ne1,
                                                       QML_DEVICE_QUANT_BF16))
            return y.gate_exps.ne1 % 32 == 0;
    return false;
}

//------------------------------------------------------------
//Func : pf_dec_moe
//whether the model's expert layers run on the decode step's expert kernel in pieces: gpt-oss's activation, router
//gating or biases, or expert weights the device's tensor-core block does not take; never F16 / BF16 experts (float_exps),
//which that kernel does not read
//  in: d
// out: true for qml_tensor_moe_decode
//------------------------------------------------------------
bool pf_dec_moe(const qml_runner * d)
{
    const qml_runner_model_t & m = d->m;
    if (!m.n_expert || d->small)
        return false;
    if (m.moe_act || m.gating != QML_TENSOR_MOE_SOFTMAX || m.expert_file)   // experts in the model file: only this kernel fetches them
        return true;
    for (const qml_runner_layer_t & y : d->layers)
        if (has(y.gate_exps) &&                                 // expert layers (deepseek2's leading layers are dense)
            (has(y.gate_inp_b) || has(y.exp_probs_b) || has(y.gate_exps_b) || has(y.up_exps_b) || has(y.down_exps_b) ||
             !d->dev->moe_supported(y.gate_exps.type, y.up_exps.type, y.down_exps.type, m.n_embd, y.gate_exps.ne1, QML_DEVICE_QUANT_BF16)))
            return true;
    return false;
}

// weight matmuls by pass size class: a plan keeps the algorithm chosen for its largest pass, and one made for the buffers
// changed with the largest pass seen so far: after a long pass the questions' short passes got large tiles (B200, 80
// questions: Q / K / V / O 358 ms against 233 ms, response +3 to +4 ms) and other bits than before it. A class fixed by
// the pass's own size keeps both independent of what ran earlier; passes longer than the last class run in pieces of it
const uint32_t k_pf_dense_class[3] = { 256, 1024, 8192 };

//------------------------------------------------------------
//Func : pf_dense_class_of
//the size class of a pass. With batch invariance on compute capability 8.x none past 1,024 rows (longer passes in pieces of
//it): the last class's algorithm gives a row other bits there than the shorter ones' (RTX A6000, Qwen4-35B-A3B Q8_0: the same
//row in passes of 1,213 and of 498 rows); on 9.x the three gave the same bits (H200, test_st's lengths)
//  in: d; T — rows of the pass
// out: index into k_pf_dense_class
//------------------------------------------------------------
int pf_dense_class_of(const qml_runner * d, uint32_t T)
{
    return T <= k_pf_dense_class[0] ? 0 : (T < k_pf_dense_class[1] || (d->m.batch_invariant && is_cc8()) ? 1 : 2);
}

//------------------------------------------------------------
//Func : pf_dense_of
//the weight-matmul object of a pass's size class, made on first use
//  in: d; T — rows of the pass
// out: the object (NULL when it cannot be made)
//------------------------------------------------------------
qml_tensor_dense_t * pf_dense_of(qml_runner * d, uint32_t T)
{
    const int c = pf_dense_class_of(d, T);
    if (!d->pf_dense[c])
    {
        if (qml_tensor_dense_create(k_pf_dense_class[c], &d->pf_dense[c]) != QML_TENSOR_OK)
            d->pf_dense[c] = nullptr;
        else if (!d->m.batch_invariant && (is_cc8() || is_cc10() || (is_cc9() && c == 2)))
            // each pass's own algorithm (is_cc8, is_cc10; is_cc9 in the longest class only: H200 Gemma 4 31B 64 x 483 tokens 3.01 ->
            // 2.93 s, while in the short classes the choice for each new number of rows cost Qwen3-30B-A3B's first tokens 0.022 ->
            // 0.027 .. 0.033 s and 8 concurrent 1,315 -> 1,263 .. 1,316 tok/s)
            qml_tensor_dense_by_rows(d->pf_dense[c]);
    }
    return d->pf_dense[c];
}

//------------------------------------------------------------
//Func : pf_dense_mm
//one weight matmul of a pass through its class's object, in pieces of the last class's size for longer passes
//  in: d; c — the call (n_tokens: the pass's rows); T — rows of the pass
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_dense_mm(qml_runner * d, const qml_tensor_dense_call_t & c, uint32_t T)
{
    qml_tensor_dense_t * dn = pf_dense_of(d, T);
    if (!dn)
        return QML_TENSOR_E_SPACE;
    // weight_cache_mb: a quantized weight's BF16 form is kept after its first conversion and handed on as a BF16 weight (the
    // GEMM's operand as it is: the conversion of the whole weight at every call was most of a short pass. H200,
    // Llama-3.1-8B Q8_0, batch_invariant 1: first token of a 44-token prompt 20 -> 12 ms, of 752 tokens 34 -> 27 ms; the same
    // values, so the same logprobs)
    qml_tensor_dense_call_t cw = c;
    if (d->m.weight_cache_mb && c.w_type != QML_TENSOR_T_BF16)
    {
        const auto key = std::make_tuple(c.w, c.n, c.k);
        auto it = d->pf_wcache.find(key);
        if (it == d->pf_wcache.end())
        {
            const size_t bytes = QML_CAST(size_t, c.n) * c.k * 2;
            void * wb = nullptr;
            if (d->pf_wcache_bytes + bytes <= (QML_CAST(uint64_t, d->m.weight_cache_mb) << 20))
            {
                if (cudaMalloc(&wb, bytes) != cudaSuccess)
                    wb = nullptr, cudaGetLastError();
                else if (qml_tensor_dequant_bf16(c.w_type, c.w, c.w_nb1, c.n, c.k, wb, d->st) != QML_TENSOR_OK)
                    cudaFree(wb), wb = nullptr;
                else
                    d->pf_wcache_bytes += bytes;
                it = d->pf_wcache.emplace(key, wb).first;      // a failure is kept too: no new attempt at every call
            }
        }
        if (it != d->pf_wcache.end() && it->second)
            cw.w_type = QML_TENSOR_T_BF16, cw.w = it->second, cw.w_nb1 = QML_CAST(size_t, c.k) * 2;
    }
    const uint32_t piece = k_pf_dense_class[std::max(1, pf_dense_class_of(d, T))];
    for (uint32_t off = 0; off < c.n_tokens; off += piece)
    {
        qml_tensor_dense_call_t p = cw;
        p.n_tokens = std::min(piece, c.n_tokens - off);
        p.in = QML_CAST(const float *, QML_CAST(const void *, QML_PTR_CAST(const char *, c.in) + QML_CAST(size_t, off) * c.in_nb1));
        p.out = QML_CAST(float *, QML_CAST(void *, QML_PTR_CAST(char *, c.out) + QML_CAST(size_t, off) * c.out_nb1));
        const qml_tensor_status_t r = qml_tensor_dense_matmul(dn, &p, d->st);
        if (r != QML_TENSOR_OK)
            return r;
    }
    return QML_TENSOR_OK;
}

// short passes: Q8_0 weight matmuls of passes of at most this many rows on the set's int8 kernel (one chunk reads the weights
// once; H200, Llama-3.1-8B Q8_0 layer 0, 78 rows: q 0.039 ms against 0.075 by the bf16 path, ffn_down 0.090 against 0.213;
// from 192 rows the bf16 path is as fast or faster)
const uint32_t k_pf_i8_rows = 128;
// compute capability 8.x (RTX 4090), batch_invariant 0: the int8 kernel (sm89_i8_gemm) for every type up to this many rows.
// Qwen3.5-35B-A3B Q3_K_M (Q8_0 dense weights), first token ms, bf16 path / int8 up to 4,096 rows: 123 tokens 66 / 63, 203
// 70 / 68, 385 81 / 80, 735 105 / 106, 1,295 152 / 160, 2,635 282 / 287
const uint32_t k_pf_i8_rows_cc8 = 256;
// rows of a call of a Mamba2 layer's output projection (pf_mamba_out). RTX 4090, Cascade-3, prompts of 2,400 to 3,500 tokens: bf16 path
// 5,880 tokens/s, int8 calls of 64 rows 5,558, 256 5,833, 1,024 5,904; the decode step's matvec 5,072
const uint32_t k_pf_mamba_rows = 256;
// the same on compute capability 10.x (sm100_i8_gemm; B200, 2,688 x 4,096 Q8_0: 1,024 rows in calls of 256 332 us, in one 205; the same bits)
const uint32_t k_pf_mamba_rows_cc10 = 1024;

// shortest passes: weight matmuls of at most this many rows on the decode step's matvec (one read of the weights for all rows,
// no 64-row tile). H200 pass compute, int8 kernel against matvec: 2 rows 7.7 / 6.1 ms (Llama-3.1-8B Q8_0), 8.2 / 5.1
// (Qwen3.5-4B BF16); 4 rows 7.7 / 7.4, 24.5 / 24.8 (Qwen3.5-27B Q8_0); 7 rows 8.0 / 9.3, 24.8 / 32.8 (the matvec's time
// grows with the rows)
// batch_invariant 1: neither this nor the int8 kernel, every weight matmul of a pass on the bf16 path. A pass's rows are those
// of all its sequences, so a choice by the rows gave a prompt other values beside other prompts than alone: the int8 kernels
// read int8 codes of the input rows (H200, first-token logprob of a prompt alone / in a pass of eight:
// Llama-3.1-8B Q8_0 up to 0.036 apart, Qwen3.5-0.8B Q8_0 up to 0.04 and another answer; 0 with every pass on the bf16 path)
const uint32_t k_pf_mv_rows = 4;

//------------------------------------------------------------
//Func : pf_i8_rows
//the most rows of a pass whose matmul of this weight type takes the int8 kernel rather than the bf16 path (the conversion
//of the weight per pass included there). H200, int8 / bf16 ms: Q3_K attention q 16 rows 0.032 /
//0.034, 78 rows 0.047 / 0.031; Q4_K q 16 0.032 / 0.047, 78 0.052 / 0.047, output 78 0.035 / 0.035; Q5_K qkv 16 0.033 / 0.052,
//78 0.054 / 0.049; Q6_K v 16 0.024 / 0.022; Q8_0 128 0.101 / 0.132, 192 0.174 / 0.130 (k_pf_i8_rows)
//  in: type — QML_TENSOR_T_*
// out: rows
//------------------------------------------------------------
uint32_t pf_i8_rows(int type)
{
    if (is_cc8())
        return k_pf_i8_rows_cc8;
    switch (type)
    {
    case QML_TENSOR_T_Q3_K: return 32;
    case QML_TENSOR_T_Q4_K:
    case QML_TENSOR_T_Q5_K: return 64;
    case QML_TENSOR_T_Q6_K: return 0;
    default: return k_pf_i8_rows;
    }
}

//------------------------------------------------------------
//Func : pf_i8_takes
//  in: d; w; k; T
// out: true when the int8 kernel takes this matmul of a pass
//------------------------------------------------------------
bool pf_i8_takes(const qml_runner * d, const qml_runner_w_t & w, uint32_t k, uint32_t T)
{
    // Q8_0 rows the int8 kernel reads 16 bytes at a time (sm90_i8_gemm): an MLA k_b row of 128 values is 136 bytes
    return !d->m.batch_invariant && d->pf_i8q && k <= d->pf_i8_k && T <= pf_i8_rows(w.type) && d->dev && d->dev->i8_supported && !d->dev->i8_long_only && d->dev->i8_supported(w.type, w.ne1, k) &&
           (w.type != QML_TENSOR_T_Q8_0 || (w.nb1 % 16 == 0 && QML_PTR_CAST(uintptr_t, w.data) % 16 == 0));
}

//------------------------------------------------------------
//Func : pf_dense_takes
//  in: d; w; k; T
// out: true when pf_mm runs this matmul of a pass on the bf16 path (pf_dense_mm): not the decode step's matvec, not the int8
//      kernel
//------------------------------------------------------------
bool pf_dense_takes(const qml_runner * d, const qml_runner_w_t & w, uint32_t k, uint32_t T)
{
    return !(!d->m.batch_invariant && T <= k_pf_mv_rows && (!quantized(w) || (d->pf_i8q && k <= d->pf_i8_k))) && !pf_i8_takes(d, w, k, T);
}

//------------------------------------------------------------
//Func : pf_mm
//one weight matmul of a pass: out[t] = W in[t] (n = W's rows, k = its row width), on the int8 kernel for short passes of a
//type it takes, else the bf16 path (pf_dense_mm)
//  in: d; w; in, in_ld (floats); k; T; out, out_ld (floats); coded — the int8 codes of in are in pf_i8q already (the matmul
//      before took the same rows); in_type — QML_TENSOR_T_BF16: in holds bf16 rows of k values in_ld bf16 values apart, the
//      bf16 path's operand as they are (only for a weight pf_dense_takes); out_type — QML_TENSOR_T_BF16: out gets bf16 rows
//      out_ld bf16 values apart, each sum rounded by the GEMM (only for a weight pf_dense_takes)
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_mm(qml_runner * d, const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t k, uint32_t T, float * out, uint32_t out_ld,
                      bool coded = false, int in_type = QML_TENSOR_T_F32, int out_type)
{
    const size_t onb = QML_CAST(size_t, out_ld) * (out_type == QML_TENSOR_T_BF16 ? 2 : 4);
    if (in_type == QML_TENSOR_T_BF16)
    {
        const qml_tensor_dense_call_t c{ w.type, w.data, w.nb1, w.ne1, w.ne0, in, QML_CAST(size_t, in_ld) * 2, T, out, onb, QML_TENSOR_T_BF16, QML_TENSOR_MV_STORE, out_type };
        return pf_dense_mm(d, c, T);
    }
    if (out_type == QML_TENSOR_T_BF16)
    {
        const qml_tensor_dense_call_t c{ w.type, w.data, w.nb1, w.ne1, w.ne0, in, QML_CAST(size_t, in_ld) * 4, T, out, onb, 0, QML_TENSOR_MV_STORE, out_type };
        return pf_dense_mm(d, c, T);
    }
    if (!d->m.batch_invariant && T <= k_pf_mv_rows && (!quantized(w) || (d->pf_i8q && k <= d->pf_i8_k)))
    {
        // the decode step's matvec: int8 rows in pf_i8q (quantized types; the same codes as the int8 kernel's), else fp32
        if (!quantized(w))
            return mv(d, w, in, in_ld, T, out, out_ld, QML_TENSOR_MV_STORE, nullptr);
        if (!coded)
        {
            qml_tensor_quant_t q{};
            q.x = in, q.x_rs = in_ld, q.S = T, q.K = k, q.q = d->pf_i8q, q.d = d->pf_i8d, q.s = d->pf_i8s;
            const qml_tensor_status_t r = qml_tensor_quant_rows(&q, d->st);
            if (r != QML_TENSOR_OK)
                return r;
        }
        qml_tensor_mv_t p{};
        p.w_type = w.type, p.w = w.data, p.nb1 = w.nb1, p.n_out = w.ne1, p.K = k, p.S = T, p.out = out, p.out_rs = out_ld, p.op = QML_TENSOR_MV_STORE;
        p.xq = d->pf_i8q, p.xd = d->pf_i8d, p.xs = d->pf_i8s, p.mma_min_s = d->m.mv_mma_min_s, p.mma_order = d->m.mv_mma_order;
        return qml_tensor_matvec(&p, d->st);
    }
    if (pf_i8_takes(d, w, k, T))
    {
        if (!coded)
        {
            qml_tensor_quant_t q{};
            q.x = in, q.x_rs = in_ld, q.S = T, q.K = k, q.q = d->pf_i8q, q.d = d->pf_i8d, q.s = d->pf_i8s;
            const qml_tensor_status_t r = qml_tensor_quant_rows(&q, d->st);
            if (r != QML_TENSOR_OK)
                return r;
        }
        // xs: the min terms of Q4_K / Q5_K
        // with layer taps (a drafter beside the model: qml_runner_set_taps) the short passes may sum K in parts
        qml_device_i8_gemm_t g{ w.type, w.data, w.nb1, w.ne1, k, d->pf_i8q, d->pf_i8d, T, out, out_ld, d->pf_i8s, d->tap_out ? 1u : 0u };
        return d->dev->i8_gemm(&g, d->st);
    }
    const qml_tensor_dense_call_t c{ w.type, w.data, w.nb1, w.ne1, w.ne0, in, QML_CAST(size_t, in_ld) * 4, T, out, QML_CAST(size_t, out_ld) * 4, 0 };
    return pf_dense_mm(d, c, T);
}

// long passes: a sequence of this many rows or more takes cuDNN attention in pieces of k_pf_sdpa_rows (split-wide: 0.778 ms
// against 0.193 ms for 2,048 rows at 6,144, 2.08 against 0.49 for 4,096 at 7,680; 0.066 against 0.023 at 1,024); without batch
// invariance a pass its router logits as one fp32 GEMM (4,096 rows 0.217 against 0.055 ms, the same experts);
// a pass of k_pf_block_rows rows or more the one-call expert block (the same bits with batch_invariant 1; 4,096 rows 1.48
// against 1.36 ms, 8,192 rows 2.77 against 2.05)
// the decode expert kernel on prefill pieces: expert-major from this many rows (each used expert's weights decoded once
// per piece rather than once per row)
const uint32_t k_pf_em_min_s = 8;
// a long pass's expert block on the device's expert path when GPU memory is short for the one-call block's buffers: calls
// of this many rows (its workspace about 120 MB for Qwen3-30B-A3B against 1 GB for 8,192 rows)
const uint32_t k_pf_moe_piece = 1024;
// rows of a qml_tensor_moe_decode call with the router GEMM's logits (its limit; 1,024 earlier: RTX 4090 Qwen3.5-35B-A3B,
// each call reads and decodes every used expert's weights once, calls of 2,048 rows half as often; the same bits)
const uint32_t k_pf_dmoe_rows = 2048;
const uint32_t k_pf_relu2_rows = 1024;      // rows of an expert call of a Nemotron-H pass (ffn_relu2_pass)
// experts the grouped int8 matmuls do not take (gpt-oss: not pf_dmoe_grouped): the one-call block (the used experts expanded
// to bf16 once per pass, about 28 ms flat) from this many rows; the decode kernel's pieces grow with the rows (H200
// gpt-oss-20b pass compute, pieces / block: 32 rows 25.8 / 26.4 ms, 40 rows 31.7 / 28.1, 64 rows 45.3 / 28.4)
const uint32_t k_pf_dmoe_block_min = 33;
// experts pf_dmoe_grouped takes: the grouped int8 calls up to here, the one-call block from this many rows where it takes the
// types (H200 Qwen3.5-35B-A3B Q4_K_M pass compute, block / grouped: 257 rows 51.0 / 46.3 ms, 512 60.8 / 59.3, 640 68.9 / 68.5,
// 768 72.9 / 74.4, 1,023 82.6 / 88.0, 8,192 278 / 626)
const uint32_t k_pf_dmoe_block_grouped = 640;
// with batch invariance quantized experts of passes of up to this many rows an expert run on the mma.sync block as they are stored
// (qml_tensor_moe_mma_ffn: about one chunk of 64 rows an expert), longer passes on the one-call block (H200, Qwen3-30B-A3B's shape in
// Q4_K / Q6_K, us, the first against the second: 20 rows 296 / 407 against 810 / 846, 250 rows 530 / 601 against 1,172 / 1,224,
// 640 rows 785 / 888 against 1,180 / 1,230, 1,000 rows 1,101 / 1,239 against 1,202 / 1,252)
const uint32_t k_pf_qmma_mean = 48;
// With batch invariance a request that computes k_pf_sdpa_seq rows or more in all takes cuDNN attention for every one of them and
// a shorter one the device's kernel (pf_attn_split), however many of its rows a pass has: that number depends on the requests
// beside it. A row's bits on cuDNN do not depend on the rows of its call or of the plan (test/kernels/sdpa_check.cpp), but a call
// costs what its plan's rows cost: pieces of up to k_pf_sdpa_few rows have plans of their own (H200, 6,144 keys: 332 us a call of
// the 2,048-row plan, 194 of 1,024 rows, 101 of 512).
const uint32_t k_pf_sdpa_few[2] = { 512, 1024 };
const uint32_t k_pf_sdpa_seq = 1024, k_pf_sdpa_rows = 2048, k_pf_route_max = 8192, k_pf_block_rows = 4096;
// query rows of a call of the full-attention plan; the pass buffers then hold this many rows past the pass (the plan reads
// max_q rows from each call's start: qml_attention_sdpa_prefill_h)
const uint32_t k_pf_full_q = 256;
// 64-token chunks of a recurrent layer's delta net per workspace window (qml_tensor_gdn_aligned: longer passes in several windows)
const uint32_t k_pf_gdn_chunks = 64;
// device memory a pass leaves free beside its optional buffers (pf_ws_grow)
const size_t k_pf_free_min = QML_CAST(size_t, 512) << 20;
const uint32_t k_pf_gdp_chunks = 16;     // the same for a gated delta product (Mistral 5, 157 MB; 48 chunks: 0.88 against 0.96 ms)

//------------------------------------------------------------
//Func : pf_dmoe_grouped
//whether a layer's experts can run on the decode step's expert kernel with the router GEMM's logits in calls of
//k_pf_dmoe_rows rows: an fp32 router without bias, SwiGLU, no expert biases, the three matrices on the device set's grouped
//int8 matmuls. Such layers keep that kernel below k_pf_dmoe_block_grouped rows
//  in: d; y — layer
// out: true when they can
//------------------------------------------------------------
bool pf_dmoe_grouped(const qml_runner * d, const qml_runner_layer_t & y)
{
    const uint32_t E = d->m.n_embd, F = y.gate_exps.ne1;
    return !d->xc_slots && (d->pf_route || d->m.batch_invariant) && d->dev->i8_group_gemm && y.gate_inp.type == QML_TENSOR_T_F32 && !has(y.gate_inp_b) &&
           !d->m.moe_act && !has(y.gate_exps_b) && !has(y.up_exps_b) && !has(y.down_exps_b) && d->dev->i8_group_supported(y.gate_exps.type, F, E) &&
           d->dev->i8_group_supported(y.up_exps.type, F, E) && d->dev->i8_group_supported(y.down_exps.type, E, F) &&
           y.gate_exps.nb2 == QML_CAST(uint64_t, F) * y.gate_exps.nb1 && y.up_exps.nb2 == QML_CAST(uint64_t, F) * y.up_exps.nb1 &&
           y.down_exps.nb2 == QML_CAST(uint64_t, E) * y.down_exps.nb1;
}

//------------------------------------------------------------
//Func : pf_dmoe_long
//whether a pass past QML_TENSOR_MV_MAX_S rows runs the layer's experts in calls of k_pf_dmoe_rows rows (pf_dmoe_grouped, the
//workspace made for calls of the pass's rows up to that; else calls of QML_TENSOR_MV_MAX_S rows, the kernel's own router)
//  in: d; y — layer; T — rows of the pass
// out: true for the long calls
//------------------------------------------------------------
bool pf_dmoe_long(const qml_runner * d, const qml_runner_layer_t & y, uint32_t T)
{
    return d->pf_dmoe_rows >= std::min(T, k_pf_dmoe_rows) && pf_dmoe_grouped(d, y);
}

//------------------------------------------------------------
//Func : pf_qmma_check
//whether the mma.sync block on quantized experts gives the bits of the one-call block, compared once on the first rows of a pass
//the latter just computed (d->pf_qmma_same). The one-call block's sums are in the order of the GEMM algorithm cuBLASLt picks for
//the device, the weight shape and the largest pass: mostly k ascending as in the mma.sync block, not always (RTX A6000,
//512 x 1,024 weights, plans of 4,096 rows)
//  in: d; f — the pass, computed into f.sum
// out: none
//------------------------------------------------------------
void pf_qmma_check(qml_runner * d, const qml_tensor_moe_ffn_t & f)
{
    qml_tensor_moe_ffn_t g = f;
    g.n_tokens = std::min<uint32_t>(f.n_tokens, 8);
    const size_t n = QML_CAST(size_t, g.n_tokens) * f.hidden;
    void * buf = nullptr;
    if (cudaMalloc(&buf, n * 4) != cudaSuccess)
    {
        cudaGetLastError();                                       // compared at a later pass
        return;
    }
    g.sum = QML_PTR_CAST(float *, buf), g.sum_nb1 = QML_CAST(size_t, f.hidden) * 4;
    std::vector<float> a(n), b(n);
    const qml_tensor_status_t r = qml_tensor_moe_mma_ffn(d->pf_qmma, &g, d->st);
    if (r == QML_TENSOR_OK && cudaMemcpy2DAsync(a.data(), g.sum_nb1, f.sum, f.sum_nb1, g.sum_nb1, g.n_tokens, cudaMemcpyDeviceToHost, d->st) == cudaSuccess &&
        cudaMemcpyAsync(b.data(), buf, n * 4, cudaMemcpyDeviceToHost, d->st) == cudaSuccess && cudaStreamSynchronize(d->st) == cudaSuccess)
    {
        d->pf_qmma_same = std::memcmp(a.data(), b.data(), n * 4) == 0 ? 1 : 0;
        qml_log(QML_LOG_INFO, "dec", "quantized experts of short prefill passes: %s", d->pf_qmma_same ? "decoded in the kernel (the bits of the one-call block)" :
                "by the one-call block (the kernels that decode them give other bits on this device)");
    }
    else if (r == QML_TENSOR_E_ARG)
        d->pf_qmma_same = 0;
    cudaFree(buf);
}

//------------------------------------------------------------
//Func : pf_dmoe_min
//the fewest rows of a pass that take the one-call block with experts of pf_dec_moe or a Gemma 4 layer: with batch invariance
//every pass (the block's bits are not the pieces', and a pass's rows depend on the requests beside it)
//  in: d
// out: rows
//------------------------------------------------------------
uint32_t pf_dmoe_min(const qml_runner * d)
{
    return d->m.batch_invariant ? 1 : k_pf_dmoe_block_min;
}

//------------------------------------------------------------
//Func : pf_dmoe_block_rows
//rows from which a layer the decode expert kernel takes (pf_dec_moe) runs on the one-call block instead
//  in: d; y
// out: k_pf_dmoe_block_grouped for layers on the grouped int8 matmuls (none on compute capability 8.x: is_cc8), else
//      k_pf_dmoe_block_min
//------------------------------------------------------------
uint32_t pf_dmoe_block_rows(const qml_runner * d, const qml_runner_layer_t & y)
{
    if (d->m.batch_invariant && !(is_cc8() && pf_dmoe_grouped(d, y)))   // (8.x: the grouped calls take every pass)
        return pf_dmoe_min(d);
    if (!pf_dmoe_grouped(d, y))
        return k_pf_dmoe_block_min;
    return is_cc8() ? UINT32_MAX : k_pf_dmoe_block_grouped;
}

//------------------------------------------------------------
//Func : pf_grow
//the prefill buffers for passes of T rows (grown to a multiple of 256, kept)
//  in: d; T
// out: true when they hold T rows
//------------------------------------------------------------
bool pf_grow(qml_runner * d, uint32_t T)
{
    if (T <= d->pf_cap)
        return true;
    const qml_runner_model_t & m = d->m;
    const uint32_t Sv = m.rec.S, DI = m.rec.Hv * Sv, CH = DI + 2 * m.rec.Hk * Sv;
    const ldims_t mx = dims_max(m);
    const uint32_t cap = (T + 255) / 256 * 256, E = m.n_embd, HQD = mx.HQD, C = std::max(mx.C, CH);
    const uint32_t OD = std::max(HQD, DI);                     // attention output or delta net output rows
    for (void * p : { QML_PTR_CAST(void *, d->pf_h), QML_PTR_CAST(void *, d->pf_x), QML_PTR_CAST(void *, d->pf_c), QML_PTR_CAST(void *, d->pf_o), QML_PTR_CAST(void *, d->pf_t), QML_PTR_CAST(void *, d->pf_w), d->pf_qh,
                      QML_PTR_CAST(void *, d->pf_ids), QML_PTR_CAST(void *, d->pf_lg), QML_PTR_CAST(void *, d->pf_in), QML_PTR_CAST(void *, d->pf_rc), QML_PTR_CAST(void *, d->pf_rqk), QML_PTR_CAST(void *, d->pf_rz),
                      QML_PTR_CAST(void *, d->pf_rab), d->pf_gate, QML_PTR_CAST(void *, d->pf_sh), QML_PTR_CAST(void *, d->pf_shs), QML_PTR_CAST(void *, d->pf_ple), QML_PTR_CAST(void *, d->pf_ple_e),
                      QML_PTR_CAST(void *, d->pf_g4), d->pf_mla_gq, QML_PTR_CAST(void *, d->pf_mla_go), d->pf_xb })
        cudaFree(p);
    d->pf_xb = nullptr;
    d->pf_rc = d->pf_rqk = d->pf_rz = d->pf_rab = d->pf_sh = d->pf_shs = d->pf_ple = d->pf_ple_e = d->pf_g4 = nullptr, d->pf_gate = nullptr;
    d->pf_mla_gq = nullptr, d->pf_mla_go = nullptr;
    cudaFreeHost(d->pf_in_host);
    d->pf_lg = nullptr;
    d->pf_h = d->pf_x = d->pf_c = d->pf_o = d->pf_t = d->pf_w = nullptr, d->pf_qh = nullptr, d->pf_ids = nullptr, d->pf_in = d->pf_in_host = nullptr;
    d->pf_cap = 0;
    const size_t k = std::max<uint32_t>(m.top_k, 1);
    bool ok = cudaMalloc(&d->pf_h, QML_CAST(size_t, cap) * E * 4) == cudaSuccess && cudaMalloc(&d->pf_x, QML_CAST(size_t, cap) * E * 4) == cudaSuccess &&
              cudaMalloc(&d->pf_c, QML_CAST(size_t, cap) * C * 4) == cudaSuccess && cudaMalloc(&d->pf_o, QML_CAST(size_t, cap) * OD * 4) == cudaSuccess &&
              cudaMalloc(&d->pf_t, QML_CAST(size_t, cap) * E * 4) == cudaSuccess && cudaMalloc(&d->pf_w, QML_CAST(size_t, cap) * k * 4) == cudaSuccess &&
              // the queries hold one piece of k_pf_sdpa_rows more than the pass: a long pass's later piece starts inside them and the
              // cuDNN plan reads its queries as k_pf_sdpa_rows rows from there (before: an illegal address on the second piece
              // when nothing was mapped past the buffer, the context lost; H200, ctx 8192 one slot, 2,290 rows)
              cudaMalloc(&d->pf_qh, QML_CAST(size_t, cap + k_pf_sdpa_rows) * HQD * 2) == cudaSuccess && cudaMalloc(&d->pf_ids, QML_CAST(size_t, cap) * k * 4) == cudaSuccess &&
              cudaMalloc(&d->pf_lg, QML_CAST(size_t, cap) * std::max<uint32_t>(m.n_expert, 1) * 4) == cudaSuccess &&
              cudaMalloc(&d->pf_in, QML_CAST(size_t, cap) * 24) == cudaSuccess && cudaMallocHost(&d->pf_in_host, QML_CAST(size_t, cap) * 24) == cudaSuccess;
    if (ok && m.rec.Hv)
        ok = cudaMalloc(&d->pf_rc, QML_CAST(size_t, cap) * CH * 4) == cudaSuccess && cudaMalloc(&d->pf_rqk, QML_CAST(size_t, cap) * 2 * m.rec.Hk * Sv * 4) == cudaSuccess &&
             cudaMalloc(&d->pf_rz, QML_CAST(size_t, cap) * DI * 4) == cudaSuccess && cudaMalloc(&d->pf_rab, QML_CAST(size_t, cap) * 4 * m.rec.Hv * 4) == cudaSuccess;
    ok = ok && alloc_mhc(m, cap, d->pf_mb);
    if (ok && m.q_gate)
        ok = cudaMalloc(&d->pf_gate, QML_CAST(size_t, cap) * HQD * 2) == cudaSuccess;
    if (ok && m.shared_expert)
        ok = cudaMalloc(&d->pf_sh, QML_CAST(size_t, cap) * E * 4) == cudaSuccess && cudaMalloc(&d->pf_shs, QML_CAST(size_t, cap) * 4) == cudaSuccess;
    if (ok && m.n_expert)
        ok = cudaMalloc(&d->pf_xb, QML_CAST(size_t, cap) * E * 2) == cudaSuccess;
    if (ok && d->g4m)
        ok = cudaMalloc(&d->pf_g4, QML_CAST(size_t, cap) * E * 8) == cudaSuccess;
    if (ok && mla_groups_of(m) > 1)
    {
        const size_t HG = m.HQ / mla_groups_of(m);
        ok = cudaMalloc(&d->pf_mla_gq, QML_CAST(size_t, cap) * HG * m.D * 2) == cudaSuccess &&
             cudaMalloc(&d->pf_mla_go, QML_CAST(size_t, cap) * HG * m.mla_lat * 4) == cudaSuccess;
    }
    if (ok && m.n_embd_per_layer)
        ok = cudaMalloc(&d->pf_ple, QML_CAST(size_t, cap) * m.n_layer * m.n_embd_per_layer * 4) == cudaSuccess &&
             cudaMalloc(&d->pf_ple_e, QML_CAST(size_t, cap) * m.n_layer * m.n_embd_per_layer * 4) == cudaSuccess;
    if (ok && d->ff)
    {
        // dense FFN: gate and up rows
        cudaFree(d->pf_g), cudaFree(d->pf_u);
        d->pf_g = d->pf_u = nullptr;
        ok = cudaMalloc(&d->pf_g, QML_CAST(size_t, cap) * d->ff * 4) == cudaSuccess && cudaMalloc(&d->pf_u, QML_CAST(size_t, cap) * d->ff * 4) == cudaSuccess;
    }
    if (ok && !d->pf_i8q && ((d->dev && d->dev->i8_gemm && !d->dev->i8_long_only) || m.mamba_p))
    {
        // short passes' int8 input rows, the widest input of a matmul, once
        const uint32_t most = std::max(std::max(k_pf_i8_rows, is_cc8() ? k_pf_i8_rows_cc8 : 0u), m.mamba_p ? (is_cc10() ? k_pf_mamba_rows_cc10 : k_pf_mamba_rows) : 0u);
        d->pf_i8_k = std::max(std::max(std::max(E, OD), d->ff), m.mamba_p ? m.rec.Hv * m.mamba_p : 0u);
        const uint32_t R = d->dev && d->dev->i8_gemm ? d->dev->i8_rows(most) : most;
        if (cudaMalloc(&d->pf_i8q, QML_CAST(size_t, R) * d->pf_i8_k) != cudaSuccess || cudaMalloc(&d->pf_i8d, QML_CAST(size_t, R) * d->pf_i8_k / 32 * 4) != cudaSuccess ||
            cudaMalloc(&d->pf_i8s, QML_CAST(size_t, R) * d->pf_i8_k / 32 * 4) != cudaSuccess || cudaMemset(d->pf_i8q, 0, QML_CAST(size_t, R) * d->pf_i8_k) != cudaSuccess ||
            cudaMemset(d->pf_i8d, 0, QML_CAST(size_t, R) * d->pf_i8_k / 32 * 4) != cudaSuccess)
        {
            cudaFree(d->pf_i8q), cudaFree(d->pf_i8d), cudaFree(d->pf_i8s);
            d->pf_i8q = nullptr, d->pf_i8d = d->pf_i8s = nullptr, d->pf_i8_k = 0;   // no int8 path: every pass on the bf16 one
        }
    }
    if (ok && m.wide_n)
        ok = wide_alloc(d, cap, d->pw) && (end_of(m) == m.n_layer || (cudaFree(d->pf_s2), d->pf_s2 = nullptr,
             cudaMalloc(&d->pf_s2, QML_CAST(size_t, cap) * m.wide_n * E * 4) == cudaSuccess));                          // Mistral 5: the pass's wide block rows
    if (ok)
        d->pf_cap = cap;
    else
        cudaGetLastError();   // an out-of-memory error is not left for the next launch check
    return ok;
}


//------------------------------------------------------------
//Func : pf_identity
//whether the KV pool's blocks are the identity layout (a slot's rows contiguous from slot * span), as cuDNN's plans read K / V;
//checked once
//  in: d
// out: true for the identity layout
//------------------------------------------------------------
bool pf_identity(qml_runner * d)
{
    if (d->pf_ident >= 0)
        return d->pf_ident == 1;
    const qml_runner_model_t & m = d->m;
    if (m.kv_dtype == QML_DTYPE_I8)                             // the plans read kvf, where a slot's rows follow one another (pf_kvf_set)
        return d->pf_ident = 1, true;
    bool identity = m.span % m.bpt == 0;
    const uint32_t rps = QML_CAST(uint32_t, m.span / m.bpt);
    if (identity && m.blk)
    {
        std::vector<uint32_t> b(QML_CAST(size_t, m.n_slots) * m.blk_per_slot);
        identity = cudaMemcpy(b.data(), m.blk, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (size_t i = 0; identity && i < b.size(); i++)
            identity = b[i] == QML_CAST(uint32_t, i / m.blk_per_slot) * rps + QML_CAST(uint32_t, i % m.blk_per_slot) * 256u;
    }
    d->pf_ident = identity ? 1 : 0;
    return identity;
}

//------------------------------------------------------------
//Func : pf_full_plan
//the cuDNN plan without a causal mask for full-attention sequences (OpenVLA-OFT), made once; NULL when cuDNN or the
//identity layout is missing (the one-token entries of the device's kernel then take them)
//  in: d
// out: the plan or NULL
//------------------------------------------------------------
qml_attention_sdpa_t * pf_full_plan(qml_runner * d)
{
    if (!d->pf_full_tried)
    {
        d->pf_full_tried = true;
        const qml_runner_model_t & m = d->m;
        qml_attention_sdpa_params_t sp = { m.HQ, m.HKV, m.D, k_pf_full_q, m.max_rows, QML_CAST(int64_t, pf_kv_bpt(d) / 2), QML_CAST(int64_t, m.D),
                                    pf_attn_of(d, d->layers[0], 1, nullptr, nullptr).scale, 0, 0, 0, 0 };
        sp.full = 1;
        if (m.mla_lat || !pf_identity(d) || qml_attention_sdpa_create(&sp, &d->pf_sdpa_full) != QML_TENSOR_OK)
            d->pf_sdpa_full = nullptr;
        qml_log(QML_LOG_INFO, "dec", "full-attention sequences: %s", d->pf_sdpa_full ? "on cuDNN without a causal mask" : "one-token entries of the "
                "device's attention kernel (no cuDNN plan)");
    }
    return d->pf_sdpa_full;
}

//------------------------------------------------------------
//Func : pf_sdpa_of
//the cuDNN plan of a call: the one of the fewest rows that hold it (all give the same bits)
//  in: d; sinks — a layer with sink logits; n — rows of the call
// out: the plan
//------------------------------------------------------------
qml_attention_sdpa_t * pf_sdpa_of(const qml_runner * d, bool sinks, uint32_t n)
{
    for (int i = 0; i < 2; i++)
        if (n <= k_pf_sdpa_few[i] && (sinks ? d->pf_sdpa_sink_few : d->pf_sdpa_few)[i])
            return (sinks ? d->pf_sdpa_sink_few : d->pf_sdpa_few)[i];
    return sinks ? d->pf_sdpa_sink : d->pf_sdpa;
}

//------------------------------------------------------------
//Func : pf_attn_split
//the entries of a pass's attention table by kernel: the device's (shorts) or cuDNN (longs). Without batch invariance an entry of
//k_pf_sdpa_seq rows or more is long. With it an entry of a request that computes that many rows in all its passes (pf_own), but
//rows that attend each other both ways (input rows, one-row entries) never
//  in: d; seqs, n — the table; rows, n_rows — the pass's input rows; shorts, longs (out)
// out: none
//------------------------------------------------------------
void pf_attn_split(const qml_runner * d, const qml_tensor_seq_pos_t * seqs, size_t n, const qml_runner_rows_t * rows, uint32_t n_rows,
                   std::vector<qml_tensor_seq_pos_t> & shorts, std::vector<qml_tensor_seq_pos_t> & longs)
{
    for (size_t s = 0; s < n; s++)
    {
        const qml_tensor_seq_pos_t & q = seqs[s];
        if (!d->m.batch_invariant)
        {
            (q.n_tokens < k_pf_sdpa_seq ? shorts : longs).push_back(q);
            continue;
        }
        bool both = false;
        for (uint32_t i = 0; i < n_rows; i++)
            both = both || (rows[i].bidir && q.n_tokens == 1 && q.tok_offset >= rows[i].row && q.tok_offset < rows[i].row + rows[i].n);
        const uint32_t own = q.slot < d->pf_own.size() && d->pf_own[q.slot] ? d->pf_own[q.slot] : q.n_tokens;
        (both || own < k_pf_sdpa_seq ? shorts : longs).push_back(q);
    }
}

//------------------------------------------------------------
//Func : pf_long
//the long-pass kernels' state, made on the first long pass: the cuDNN plan only over identity blocks (a slot's rows one
//span, as the plan reads them) and with cuDNN built in, the router GEMM plan for an fp32 router, the expert block
//  in: d; T — rows of the pass
// out: false when the expert block cannot hold the pass
//------------------------------------------------------------
bool pf_long(qml_runner * d, uint32_t T)
{
    const qml_runner_model_t & m = d->m;
    if (!d->pf_long_tried)
    {
        d->pf_long_tried = true;
        const bool identity = pf_identity(d);
        const qml_runner_layer_t & y = d->layers[0];
        const qml_runner_layer_t * ye = &y;                        // the first expert layer (deepseek2's leading layers are dense)
        for (const qml_runner_layer_t & z : d->layers)
            if (has(z.gate_exps))
            {
                ye = &z;
                break;
            }
        const qml_attention_sdpa_params_t sp = { m.HQ, m.HKV, m.D, k_pf_sdpa_rows, m.max_rows, QML_CAST(int64_t, pf_kv_bpt(d) / 2), QML_CAST(int64_t, m.D),
                                          pf_attn_of(d, y, 1, nullptr, nullptr).scale, 0, 0, 0, 0 };
        if (m.mla_lat)
        {
            // latent attention: long sequences with each head's K (attn_kv_b's K rows times the latent | rope part) and V (v_b)
            // on a plan of HQ heads of width D, the next of 64 / 128 / 256 that holds nope + rope part; f16 KV rows; the
            // latent rows in pieces of the dense matmul's largest class (mla_long)
            const uint32_t HQ = m.HQ, lat = m.mla_lat, nope = m.mla_nope, dk = nope + m.n_rot, dv = m.mla_dv, P = k_pf_dense_class[2];
            const uint32_t D = dk <= 64 ? 64 : dk <= 128 ? 128 : 256;
            auto plain = [](int t) { return t == QML_TENSOR_T_F32 || t == QML_TENSOR_T_F16 || t == QML_TENSOR_T_BF16; };
            // (batch invariance: the latent kernel for every row; mla_long makes the whole slot's K and V again for each piece)
            // only for latent attention without position rotation (Raon-1; exec passes freq_scale 0 for rope "none"): DeepSeek-V2 /
            // GLM keep the latent kernel and its bits (this path rounds the latent to bf16 and has no rotation of the rope part)
            bool ok = !m.batch_invariant && identity && m.kv_dtype == QML_DTYPE_F16 && dk <= 256 && dv <= D && !QML_FLOAT_NOT_EQ(m.freq_scale, 0.0f);
            const qml_runner_layer_t * y0 = nullptr;
            for (const qml_runner_layer_t & z : d->layers)
                if (has(z.wk_b))
                {
                    ok = ok && has(z.wkv_b) && plain(z.wkv_b.type) && plain(z.wv_b.type);
                    y0 = y0 ? y0 : &z;
                }
            if (ok && y0)
            {
                const qml_attention_sdpa_params_t ms = { HQ, HQ, D, k_pf_sdpa_rows, m.max_rows, QML_CAST(int64_t, HQ) * D, QML_CAST(int64_t, D),
                                                         pf_nk_attn_of(d, *y0, 1, nullptr, nullptr).scale, 0, 0, 0, 0 };
                const size_t kvb = QML_CAST(size_t, m.max_rows) * HQ * D * 2;
                ok = qml_attention_sdpa_create(&ms, &d->pf_sdpa) == QML_TENSOR_OK && cudaMalloc(&d->mla_lb, QML_CAST(size_t, P) * lat * 2) == cudaSuccess &&
                     cudaMalloc(&d->mla_kn, QML_CAST(size_t, P) * HQ * nope * 4) == cudaSuccess && cudaMalloc(&d->mla_vn, QML_CAST(size_t, P) * HQ * dv * 4) == cudaSuccess &&
                     cudaMalloc(&d->mla_kx, kvb) == cudaSuccess && cudaMalloc(&d->mla_vx, kvb) == cudaSuccess &&
                     cudaMalloc(&d->mla_qx, QML_CAST(size_t, 2) * k_pf_sdpa_rows * HQ * D * 2) == cudaSuccess &&
                     cudaMalloc(&d->mla_o, QML_CAST(size_t, k_pf_sdpa_rows) * HQ * D * 4) == cudaSuccess;
                d->mla_D = D;
            }
            if (!ok || !y0)
            {
                qml_attention_sdpa_destroy(d->pf_sdpa);
                for (void * p : { d->mla_lb, d->mla_kx, d->mla_vx, d->mla_qx, QML_PTR_CAST(void *, d->mla_kn), QML_PTR_CAST(void *, d->mla_vn), QML_PTR_CAST(void *, d->mla_o) })
                    cudaFree(p);
                d->pf_sdpa = nullptr, d->mla_lb = d->mla_kx = d->mla_vx = d->mla_qx = nullptr, d->mla_kn = d->mla_vn = d->mla_o = nullptr;
                cudaGetLastError();
            }
        }
        else if (!identity || qml_attention_sdpa_create(&sp, &d->pf_sdpa) != QML_TENSOR_OK)
            d->pf_sdpa = nullptr;
        // full attention layers with sinks (gpt-oss): their own plan; sliding-window layers stay on qml_attention_run (ring)
        bool full_sinks = false;
        for (const qml_runner_layer_t & z : d->layers)
            full_sinks = full_sinks || (has(z.sinks) && !z.swa && !z.ring_k);
        qml_attention_sdpa_params_t ss = sp;
        ss.sinks = 1;
        if (!identity || !full_sinks || qml_attention_sdpa_create(&ss, &d->pf_sdpa_sink) != QML_TENSOR_OK)
            d->pf_sdpa_sink = nullptr;
        for (int i = 0; i < 4 && m.batch_invariant && !m.mla_lat; i++)
        {
            const bool sinks = i >= 2;
            qml_attention_sdpa_params_t sf = sinks ? ss : sp;
            qml_attention_sdpa_t *& few = (sinks ? d->pf_sdpa_sink_few : d->pf_sdpa_few)[i % 2];
            sf.max_q = k_pf_sdpa_few[i % 2];
            if (!(sinks ? d->pf_sdpa_sink : d->pf_sdpa) || qml_attention_sdpa_create(&sf, &few) != QML_TENSOR_OK)
                few = nullptr;
        }
        // batch invariance: the router kernel for every pass (short passes have it in their block; the GEMM's bits are others)
        if (m.batch_invariant || !m.n_expert || ye->gate_inp.type != QML_TENSOR_T_F32 || qml_tensor_gemm_plan_create_f32(m.n_expert, m.n_embd, k_pf_route_max, 0, &d->pf_route) != QML_TENSOR_OK)
            d->pf_route = nullptr;
        if (d->pf_route && !m.batch_invariant)
            qml_tensor_gemm_plan_by_rows(d->pf_route);
        // gated hyper-connections: the pass's W_down / W_inj / W_up products on cuBLASLt, an algorithm per number of rows (H200 Qwen4: the
        // kernels with the decode step's bits ran at about a tenth of the tensor cores' rate)
        // (dec_fixed: one plan for every number of rows)
        if (m.mhc_rank && (!m.batch_invariant || d->dec_fixed) && !is_cc8())
        {
            const uint32_t nE = m.mhc_n * m.n_embd;
            if (qml_tensor_dense_create(k_pf_hc_rows, &d->pf_hc) != QML_TENSOR_OK)
                d->pf_hc = nullptr;
            else if (d->dec_fixed)
                qml_tensor_dense_one_plan(d->pf_hc);
            else
                qml_tensor_dense_by_rows(d->pf_hc);
            // the streams as bf16 (what the route's products read; vLLM and SGLang store them so): the shapes the fused
            // route and its GEMM path take, with the per-layer embedding's buffer for the fp32 reads (--gpus: the same on every
            // GPU, also one without a table: the streams handed over have one type)
            d->hc_bf = d->pf_hc && m.mhc_n == 4 && m.mhc_rank == 256 && nE == 8192 && m.ple_kind == QML_TENSOR_PLE_NGRAM;
        }
        // decode steps of more than k_lg_gemm_rows rows take the plan too (small_block's lg_gemm): the algorithm of each such
        // number of rows chosen here, outside any capture
        for (uint32_t r = k_lg_gemm_rows + 1; d->pf_route && !m.batch_invariant && !is_cc8() && d->h && d->sm_lg && r <= std::min<uint32_t>(k_rec_step_rows, d->max_seqs); r++)
            if (qml_tensor_gemm_run(d->pf_route, d->h, m.n_embd, ye->gate_inp.data, d->sm_lg, m.n_expert, r, d->st) != QML_TENSOR_OK || cudaStreamSynchronize(d->st) != cudaSuccess)
            {
                qml_tensor_gemm_plan_destroy(d->pf_route);
                d->pf_route = nullptr;
            }
        qml_log(QML_LOG_INFO, "dec", "long prefill passes: attention %s%s, router logits %s, experts from %u rows by the one-call block",
                d->pf_sdpa ? (m.mla_lat ? "on cuDNN with each head's K and V" : "on cuDNN") : m.mla_lat ? "on the latent kernel" :
                (identity ? "split-wide (cuDNN refused)" : "split-wide (not identity blocks)"),
                d->pf_sdpa_sink ? " (full layers with sinks too)" : "",
                d->pf_route ? "as one GEMM" : "by the router kernel", k_pf_block_rows);
    }
    // the one-call expert block: long passes; with gpt-oss style experts every pass past the decode kernel's piece. Amazon
    // Ergo: passes past one decode piece without batch invariance (pf_ergo_ffn), k_pf_ergo_rows tokens and k_pf_ergo_chunk
    // experts a call (all experts at once took 38 GiB a GPU from the expert cache)
    // (dec_fixed: every pass on the device kind's long-pass flow)
    if (!m.n_expert || m.expert_file || m.mamba_p || d->dec_fixed || (m.ergo && (m.batch_invariant || T <= QML_TENSOR_MV_MAX_S)) ||
        T < (m.ergo ? k_pf_dmoe_block_min : pf_dec_moe(d) ? pf_dmoe_min(d) : is_block_exps(d) ? 1 : k_pf_block_rows) || T <= d->pf_bmoe_cap)
        return true;
    qml_tensor_moe_destroy(d->pf_bmoe);
    d->pf_bmoe = nullptr, d->pf_bmoe_cap = 0, d->pf_qmma_same = -1;
    const uint32_t cap = std::max<uint32_t>(T, 8192);
    if (qml_tensor_moe_create(cap, &d->pf_bmoe) != QML_TENSOR_OK)
        return false;
    d->pf_bmoe_cap = cap;
    // m.expert_lend_pass with Amazon Ergo's other-GPU copies (pf_ergo_ffn's peer_gpu): the block made again after pf_release takes
    // the reserve of create, so its stage does not grow within the pass (a growth freed a stage the other GPU's copies still
    // wrote: --gpus 2 --expert-peer on, 3,180 tokens). Not for the other models: their reserve's stage holds every expert, and
    // making it again each pass took a 3,650-token prefill 5.4 -> 25.6 s (RTX 4070 Laptop, Qwen4-35B-A3B, --expert-host lend)
    if (d->xc_pass_bytes && d->pf_bmoe_rstage && m.ergo && m.expert_peer &&
        qml_tensor_moe_reserve(d->pf_bmoe, d->pf_bmoe_rtok, m.n_embd, d->pf_bmoe_rF, d->pf_bmoe_rexp, m.top_k, d->pf_bmoe_rstage) != QML_TENSOR_OK)
        return false;
    return true;
}

// a full-attention sequence's one-token entries per call of the device's attention kernel (its launch takes at most 128;
// the workspace grows with the entries of a call)
constexpr uint32_t k_full_attn_call = 64;

//------------------------------------------------------------
//Func : pf_fail
//notes where a prefill pass's kernel failed (qml_runner_prefill's error names the line)
//  in: d; line; r — the kernel's status
// out: r
//------------------------------------------------------------
qml_tensor_status_t pf_fail(qml_runner * d, int line, qml_tensor_status_t r)
{
    d->pf_fail_line = line;
    return r;
}

//------------------------------------------------------------
//Func : nk_attn_rounds
//qml_attention_run over entries that may name a slot more than once (the one-token entries of rows that attend each other both
//ways): calls in which each slot appears once, in the entries' order (each entry's result is the same whatever call takes
//it)
//  in: an — call; seqs, n_seqs — entries; ws, ws_bytes; st
// out: the first failing call's status
//------------------------------------------------------------
qml_tensor_status_t nk_attn_rounds(const qml_attention_t * an, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st)
{
    std::vector<qml_tensor_seq_pos_t> left(seqs, seqs + n_seqs), now, later;
    const uint32_t k_max = std::min<uint32_t>(an->n_slots, 128);      // qml_attention_run's entries a call
    while (!left.empty())
    {
        now.clear(), later.clear();
        for (const qml_tensor_seq_pos_t & e : left)
        {
            bool taken = now.size() >= k_max;
            for (const qml_tensor_seq_pos_t & x : now)
                taken = taken || x.slot == e.slot;
            (taken ? later : now).push_back(e);
        }
        const qml_tensor_status_t r = qml_attention_run(an, now.data(), QML_CAST(uint32_t, now.size()), ws, ws_bytes, st);
        if (r != QML_TENSOR_OK)
            return r;
        left.swap(later);
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : pf_route
//a prefill pass's or a decode step's site read: the device kind's (qml_device_ops_t.mhc_route) when it takes the site and batch
//invariance is off (its sums run in the tensor cores' order) or the site asks one order for any rows (fixed_order), else
//qml_tensor_mhc_route
//  in: d; p — the site
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_route(qml_runner * d, const qml_tensor_mhc_t * p)
{
    if ((!d->m.batch_invariant || p->fixed_order) && d->dev && d->dev->mhc_route && d->dev->mhc_supported && d->dev->mhc_supported(p))
        return d->dev->mhc_route(p, d->st);
    if (p->h)
        return qml_tensor_mhc_route(p, d->st);
    qml_tensor_mhc_t q = *p;                                    // h_bf alone asked (mhc_branch_only): the tensor library writes h too
    q.h = d->pf_h;
    return qml_tensor_mhc_route(&q, d->st);
}

//------------------------------------------------------------
//Func : mhc_branch_only
//a gated site of a prefill pass whose h nothing changes before its mix: a is h itself (the read writes the same mean into
//both: the same bits); on cc 10 (vLLM's form) a NULL instead, the mix adding the branch outputs alone ((h + adds) - h's
//rounding left out, h not read), and with h_bf read by the branch h not written either (bf16 alone)
//  in: p (in/out) — the site; bf_only — nothing reads the site's fp32 h
// out: none
//------------------------------------------------------------
void mhc_branch_only(qml_tensor_mhc_t & p, bool bf_only)
{
    if (!is_cc10())
    {
        p.a = p.h;
        return;
    }
    p.a = nullptr;
    if (bf_only && p.h_bf)
        p.h = nullptr;
}

//------------------------------------------------------------
//Func : pf_out_scale
//a prefill pass's h after a layer times the layer's output scale (Gemma 4): the pending FFN residual added first
//  in: d; y — the layer; T — rows; pend (in/out) — pf_t holds a residual not yet in pf_h (false after)
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_out_scale(qml_runner * d, const qml_runner_layer_t & y, uint32_t T, bool & pend)
{
    const uint32_t E = d->m.n_embd;
    qml_tensor_status_t r = pend ? ew_add(d->pf_h, E, d->pf_t, E, T, E, d->st) : QML_TENSOR_OK;
    pend = false;
    qml_tensor_eltwise_t ew{};
    ew.rows = T, ew.N = E, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_NONE, ew.a = d->pf_h, ew.a_rs = E;
    ew.b = y.out_scale.data, ew.b_rs = 0, ew.b_cs = 0, ew.out = d->pf_h, ew.out_rs = E;
    return r != QML_TENSOR_OK ? r : qml_tensor_eltwise(&ew, d->st);
}

//------------------------------------------------------------
//Func : pf_ple
//a prefill pass's per-layer embedding part of a layer (Gemma 4, ple_add): the pending FFN residual added first, pf_x and the
//dense FFN's gate rows (pf_g) as scratch
//  in: d; y — the layer; l — its index; T — rows; pend (in/out) — pf_t holds a residual not yet in pf_h (false after)
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_ple(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, uint32_t T, bool & pend)
{
    const uint32_t E = d->m.n_embd;
    qml_tensor_status_t r = pend ? ew_add(d->pf_h, E, d->pf_t, E, T, E, d->st) : QML_TENSOR_OK;
    pend = false;
    auto mm = [&](const qml_runner_w_t & w, const float * x, uint32_t K, float * out, uint32_t out_rs) {
        return pf_mm(d, w, x, K, K, T, out, out_rs);
    };
    return r != QML_TENSOR_OK ? r : ple_add(d, y, l, d->pf_h, d->pf_ple, d->pf_g, d->pf_x, T, mm);
}

//------------------------------------------------------------
//Func : pf_heads
//each head's matmul of a pass (k_b, v_b): head h's own matrix of w ([H][n][K]) times the head's part of the rows, by pf_mm
//  in: d; w; in, in_ld, in_hs (floats); T; out, out_ld, out_hs (floats)
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_heads(qml_runner * d, const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t in_hs, uint32_t T, float * out, uint32_t out_ld,
                         uint32_t out_hs)
{
    for (uint32_t h = 0; h < w.ne2; h++)
    {
        qml_runner_w_t v = w;
        v.data = QML_PTR_CAST(const char *, w.data) + QML_CAST(size_t, h) * w.nb2, v.ne2 = 1;
        const qml_tensor_status_t r = pf_mm(d, v, in + QML_CAST(size_t, h) * in_hs, in_ld, w.ne0, T, out + QML_CAST(size_t, h) * out_hs, out_ld);
        if (r != QML_TENSOR_OK)
            return r;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mla_long
//one long sequence's latent attention with each head's K and V: its slot's latent rows 0 .. pos0 + n - 1 (bf16, by
//qml_tensor_dequant_bf16) through each head's K rows of attn_kv_b and v_b in pieces into f16 K | rope part and V (padded
//to D), then its rows' Q (nope part | rotated rope part) on pf_sdpa; each head's V output (dv values) into pf_o's rows (row
//stride HQD, the heads dv apart)
//  in: d; y; s — the sequence; C — pf_c's row stride; HQD — pf_o's
// out: status
//------------------------------------------------------------
qml_tensor_status_t mla_long(qml_runner * d, const qml_runner_layer_t & y, const qml_tensor_seq_pos_t & s, uint32_t C, uint32_t HQD)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t HQ = m.HQ, lat = m.mla_lat, nope = m.mla_nope, nr = m.n_rot, dv = m.mla_dv, D = d->mla_D, n_kv = s.pos0 + s.n_tokens;
    const char * rows = QML_PTR_CAST(const char *, m.pool) + QML_CAST(uint64_t, s.slot) * m.span + y.k_off;
    qml_tensor_status_t r;
    for (uint32_t off = 0; off < n_kv;)
    {
        const uint32_t np = std::min(k_pf_dense_class[2], n_kv - off);
        if ((r = qml_tensor_dequant_bf16(QML_TENSOR_T_F16, rows + QML_CAST(uint64_t, off) * m.bpt, m.bpt, np, lat, d->mla_lb, d->st)) != QML_TENSOR_OK)
            return r;
        for (uint32_t h = 0; h < HQ; h++)
        {
            qml_runner_w_t kt = y.wkv_b;                         // head h's K rows: nope rows of lat values
            kt.data = QML_PTR_CAST(const char *, y.wkv_b.data) + QML_CAST(size_t, h) * (nope + dv) * y.wkv_b.nb1, kt.ne1 = nope, kt.ne2 = 1;
            qml_runner_w_t vb = y.wv_b;
            vb.data = QML_PTR_CAST(const char *, y.wv_b.data) + QML_CAST(size_t, h) * y.wv_b.nb2, vb.ne2 = 1;
            if ((r = pf_mm(d, kt, QML_PTR_CAST(const float *, d->mla_lb), lat, lat, np, d->mla_kn + QML_CAST(size_t, h) * nope, HQ * nope, false,
                           QML_TENSOR_T_BF16)) != QML_TENSOR_OK ||
                (r = pf_mm(d, vb, QML_PTR_CAST(const float *, d->mla_lb), lat, lat, np, d->mla_vn + QML_CAST(size_t, h) * dv, HQ * dv, false,
                           QML_TENSOR_T_BF16)) != QML_TENSOR_OK)
                return r;
        }
        qml_tensor_mla_expand_t e{};
        e.kind = QML_TENSOR_MLA_EXPAND_KV, e.n = np, e.hq = HQ, e.lat = lat, e.rows = rows + QML_CAST(uint64_t, off) * m.bpt, e.rows_rs = m.bpt;
        e.nope = nope, e.n_rot = nr, e.dv = dv, e.D = D;
        e.a = d->mla_kn, e.a_rs = QML_CAST(uint64_t, HQ) * nope, e.a_hs = nope, e.b = d->mla_vn, e.b_rs = QML_CAST(uint64_t, HQ) * dv, e.b_hs = dv;
        e.out = QML_PTR_CAST(char *, d->mla_kx) + QML_CAST(size_t, off) * HQ * D * 2, e.out2 = QML_PTR_CAST(char *, d->mla_vx) + QML_CAST(size_t, off) * HQ * D * 2;
        if ((r = qml_tensor_mla_expand(&e, d->st)) != QML_TENSOR_OK)
            return r;
        off += np;
    }
    for (uint32_t off = 0; off < s.n_tokens; off += k_pf_sdpa_rows)
    {
        const uint32_t nn = std::min(k_pf_sdpa_rows, s.n_tokens - off), row = s.tok_offset + off;
        qml_tensor_mla_expand_t e{};
        e.kind = QML_TENSOR_MLA_EXPAND_Q, e.n = nn, e.hq = HQ, e.lat = lat, e.nope = nope, e.n_rot = nr, e.D = D;
        e.rows = QML_PTR_CAST(const char *, d->pf_qh) + QML_CAST(size_t, row) * HQ * (lat + nr) * 2, e.rows_rs = QML_CAST(uint64_t, HQ) * (lat + nr) * 2;
        e.a = d->pf_c + QML_CAST(size_t, row) * C, e.a_rs = C, e.a_hs = nope + nr, e.out = d->mla_qx;
        if ((r = qml_tensor_mla_expand(&e, d->st)) != QML_TENSOR_OK ||
            (r = qml_attention_sdpa_prefill_hf(d->pf_sdpa, d->mla_qx, d->mla_kx, d->mla_vx, d->mla_o, nn, s.pos0 + off + nn, d->st)) != QML_TENSOR_OK)
            return r;
        for (uint32_t i = 0; i < nn; i++)                       // heads dv apart in the row (wv_b's output layout)
            if (cudaMemcpy2DAsync(d->pf_o + QML_CAST(size_t, row + i) * HQD, QML_CAST(size_t, dv) * 4, d->mla_o + QML_CAST(size_t, i) * HQ * D,
                                  QML_CAST(size_t, D) * 4, QML_CAST(size_t, dv) * 4, HQ, cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : pf_mla
//a prefill pass's latent attention into pf_t (as mla_dec): Q and latent | rope part of the normed rows (pf_x) into pf_c, the
//low-rank Q's norm and wq_b, each head's k_b into pf_o, qml_tensor_mla_post, qml_attention_run (V = the latent of the K row), each head's
//v_b into pf_c, wo
//  in: d; y — the layer; T; seqs, n_seqs — the pass's sequences; rope — its RoPE table
// out: status (pf_fail_line set)
//------------------------------------------------------------
qml_tensor_status_t pf_mla(qml_runner * d, const qml_runner_layer_t & y, uint32_t T, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, const int32_t * rope)
{
    const qml_runner_model_t & m = d->m;
    const ldims_t ad = dims_of(m, y);
    const uint32_t E = m.n_embd, C = ad.C, lat = m.mla_lat, VD = m.HQ * m.mla_dv, dk = m.mla_nope + m.n_rot;
    float * q = d->pf_c, * kv = d->pf_c + ad.QD, * ql = kv + ad.D;
    const qml_runner_w_t & w0 = has(y.wq) ? y.wq : y.wq_a;
    qml_tensor_status_t r;
    if ((r = pf_mm(d, w0, d->pf_x, E, E, T, has(y.wq) ? q : ql, C)) != QML_TENSOR_OK ||
        (r = pf_mm(d, y.wkv_a, d->pf_x, E, E, T, kv, C, pf_i8_takes(d, w0, E, T))) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    if (!has(y.wq) && ((r = qml_tensor_rmsnorm(ql, C, T, y.wq_a.ne1, QML_PTR_CAST(const float *, y.q_a_norm.data), m.eps, ql, C, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
                       (r = pf_mm(d, y.wq_b, ql, C, y.wq_a.ne1, T, q, C)) != QML_TENSOR_OK))
        return pf_fail(d, __LINE__, r);
    const qml_tensor_mla_post_t a = mla_post_of(d, y, T, d->pf_c, C, d->pf_o, ad.HQD, rope, d->pf_qh);
    if ((r = pf_heads(d, y.wk_b, q, C, dk, T, d->pf_o, ad.HQD, lat)) != QML_TENSOR_OK || (r = qml_tensor_mla_post(&a, d->st)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    // long sequences (k_pf_sdpa_seq rows and more) with each head's K and V on cuDNN, their outputs in pf_o; the rest on the
    // latent kernel, then each head's v_b; the long rows' outputs replace what v_b made of them
    std::vector<qml_tensor_seq_pos_t> shorts, longs;
    const bool lok = T >= k_pf_sdpa_seq && d->pf_sdpa;
    for (uint32_t s = 0; s < n_seqs; s++)
        (lok && seqs[s].n_tokens >= k_pf_sdpa_seq ? longs : shorts).push_back(seqs[s]);
    for (const qml_tensor_seq_pos_t & s : longs)
        if ((r = mla_long(d, y, s, C, ad.HQD)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
    const qml_attention_t an = pf_nk_attn_of(d, y, T, d->pf_qh, d->pf_o);
    const uint32_t G = mla_groups_of(m), HG = m.HQ / G;
    for (uint32_t g = 0; G > 1 && g < G; g++)
    {
        // more heads than the kernel takes: as mla_dec, a group at a time (the long sequences' rows are replaced below)
        const size_t qb = QML_CAST(size_t, ad.D) * 2;
        qml_attention_t ag = an;
        ag.HQ = HG, ag.q = d->pf_mla_gq, ag.out = d->pf_mla_go;
        qml_runner_w_t vb = y.wv_b;
        vb.data = QML_PTR_CAST(const char *, y.wv_b.data) + QML_CAST(size_t, g) * HG * y.wv_b.nb2, vb.ne2 = HG;
        if (!shorts.empty() &&
            cudaMemcpy2DAsync(d->pf_mla_gq, HG * qb, QML_PTR_CAST(const char *, d->pf_qh) + QML_CAST(size_t, g) * HG * qb, QML_CAST(size_t, m.HQ) * qb, HG * qb, T,
                              cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
            return pf_fail(d, __LINE__, QML_TENSOR_E_CUDA);
        if ((!shorts.empty() && (r = nk_attn_rounds(&ag, shorts.data(), QML_CAST(uint32_t, shorts.size()), d->pf_nk_ws, d->pf_nk_ws_bytes, d->st)) != QML_TENSOR_OK) ||
            (r = pf_heads(d, vb, d->pf_mla_go, HG * lat, lat, T, d->pf_c + QML_CAST(size_t, g) * HG * m.mla_dv, VD, m.mla_dv)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
    }
    if (G == 1 &&
        ((!shorts.empty() && (r = nk_attn_rounds(&an, shorts.data(), QML_CAST(uint32_t, shorts.size()), d->pf_nk_ws, d->pf_nk_ws_bytes, d->st)) != QML_TENSOR_OK) ||
         (r = pf_heads(d, y.wv_b, d->pf_o, m.HQ * lat, lat, T, d->pf_c, VD, m.mla_dv)) != QML_TENSOR_OK))
        return pf_fail(d, __LINE__, r);
    for (const qml_tensor_seq_pos_t & s : longs)
        if (cudaMemcpy2DAsync(d->pf_c + QML_CAST(size_t, s.tok_offset) * VD, QML_CAST(size_t, VD) * 4, d->pf_o + QML_CAST(size_t, s.tok_offset) * ad.HQD,
                              QML_CAST(size_t, ad.HQD) * 4, QML_CAST(size_t, VD) * 4, s.n_tokens, cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
            return pf_fail(d, __LINE__, QML_TENSOR_E_CUDA);
    if (
        (has(y.attn_gate) && ((r = pf_mm(d, y.attn_gate, d->pf_x, E, E, T, d->pf_o, VD)) != QML_TENSOR_OK ||
                              (r = out_gate(d, d->pf_c, VD, d->pf_o, VD, 0, VD, T)) != QML_TENSOR_OK)) ||
        (r = pf_mm(d, y.wo, d->pf_c, VD, VD, T, d->pf_t, E)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : pf_g4_ffn
//a pass's Gemma 4 layer FFN with experts (as g4_ffn) from pf_h (the attention residual added) and pf_x (its ffn_norm rows): the
//dense FFN into pf_t normed by ffn_post_norm_1; the router logits (RMS norm with gate_inp_s / sqrt(E), one fp32 GEMM per
//k_pf_route_max rows, or the router kernel); the experts of the ffn_pre_norm_2 rows by the one-call block from
//pf_dmoe_min rows, else the decode kernel on pieces; normed by ffn_post_norm_2, plus pf_t, normed by ffn_post_norm into pf_t
//  in: d; y; l; T
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_g4_ffn(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, uint32_t T)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, F = d->ff, Fl = y.w_gate.ne1, K = m.top_k;
    float * xe = d->pf_g4, * ys = d->pf_g4 + QML_CAST(size_t, d->pf_cap) * E;
    qml_tensor_eltwise_t ew{};
    ew.rows = T, ew.N = Fl, ew.op = QML_TENSOR_EW_MUL, ew.f = QML_TENSOR_EW_F_GELU, ew.a = d->pf_u, ew.a_rs = F;
    ew.b = d->pf_g, ew.b_rs = F, ew.b_cs = 1, ew.out = d->pf_g, ew.out_rs = F;
    qml_tensor_status_t r;
    if ((r = pf_mm(d, y.w_gate, d->pf_x, E, E, T, d->pf_g, F)) != QML_TENSOR_OK ||
        (r = pf_mm(d, y.w_up, d->pf_x, E, E, T, d->pf_u, F, pf_i8_takes(d, y.w_gate, E, T))) != QML_TENSOR_OK ||
        (r = qml_tensor_eltwise(&ew, d->st)) != QML_TENSOR_OK || (r = pf_mm(d, y.w_down, d->pf_g, F, Fl, T, d->pf_t, E)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->pf_t, E, T, E, QML_PTR_CAST(const float *, y.ffn_post_norm_1.data), m.eps, d->pf_t, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->pf_h, E, T, E, d->g4_rs[l], m.eps, xe, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    qml_tensor_route_t ro{};
    ro.x = xe, ro.x_rs = E, ro.T = T, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = K;
    ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->pf_ids, ro.weights = d->pf_w, ro.logits = d->pf_lg, ro.gating = m.gating;
    ro.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
    ro.n_expert_groups = m.n_expert_groups, ro.n_group_used = m.n_group_used;
    if (d->pf_route)
    {
        for (uint32_t off = 0; off < T; off += k_pf_route_max)
            if ((r = qml_tensor_gemm_run(d->pf_route, xe + QML_CAST(size_t, off) * E, E, y.gate_inp.data, d->pf_lg + QML_CAST(size_t, off) * m.n_expert, m.n_expert,
                                     std::min(k_pf_route_max, T - off), d->st)) != QML_TENSOR_OK)
                return r;
        ro.logits_ready = 1;
    }
    if ((r = qml_tensor_route(&ro, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->pf_h, E, T, E, QML_PTR_CAST(const float *, y.ffn_pre_norm_2.data), m.eps, xe, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
        return r;
    bool done = false;
    if (d->pf_bmoe && T >= pf_dmoe_min(d) && xexp_ok(d, y.gate_exps.type) && xexp_ok(d, y.up_exps.type) && xexp_ok(d, y.down_exps.type))
    {
        // the one-call block (the used experts' weights expanded once per pass) on the router's choice
        qml_tensor_moe_ffn_t f{};
        f.gate_type = y.gate_exps.type, f.up_type = y.up_exps.type, f.down_type = y.down_exps.type;
        f.exp_gscale = gscale_of(y);
        f.gate = y.gate_exps.data, f.up = y.up_exps.data, f.down = y.down_exps.data;
        f.gate_nb1 = y.gate_exps.nb1, f.up_nb1 = y.up_exps.nb1, f.down_nb1 = y.down_exps.nb1;
        f.hidden = E, f.width = y.gate_exps.ne1, f.n_expert = m.n_expert, f.in = xe, f.in_nb2 = QML_CAST(size_t, E) * 4;
        f.ids = d->pf_ids, f.ids_nb1 = QML_CAST(size_t, K) * 4, f.k_used = K, f.n_tokens = T;
        f.wsum = d->pf_w, f.wsum_nb1 = 4, f.wsum_nb2 = QML_CAST(size_t, K) * 4, f.sum = ys, f.sum_nb1 = QML_CAST(size_t, E) * 4, f.act = m.moe_act;
        xcache_set_ffn(d, l, f);
        r = qml_tensor_moe_ffn(d->pf_bmoe, &f, d->st);
        if (r != QML_TENSOR_OK && r != QML_TENSOR_E_SPACE)
            return r;
        done = r == QML_TENSOR_OK;
        if (!done)
            qml_log(QML_LOG_WARN, "dec", "prefill pass of %u rows: the expert block's buffers did not fit in GPU memory, the layer runs in pieces", T);
    }
    for (uint32_t off = 0; !done && off < T; off += QML_TENSOR_MV_MAX_S)
        if ((r = g4_moe_dec(d, y, l, xe + QML_CAST(size_t, off) * E, E, std::min<uint32_t>(QML_TENSOR_MV_MAX_S, T - off), d->pf_lg + QML_CAST(size_t, off) * m.n_expert,
                            ys + QML_CAST(size_t, off) * E, E, d->pf_dmoe_ws, d->pf_dmoe_ws_bytes, k_pf_em_min_s)) != QML_TENSOR_OK)
            return r;
    if ((r = qml_tensor_rmsnorm(ys, E, T, E, QML_PTR_CAST(const float *, y.ffn_post_norm_2.data), m.eps, ys, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = ew_add(ys, E, d->pf_t, E, T, E, d->st)) != QML_TENSOR_OK)
        return r;
    return qml_tensor_rmsnorm(ys, E, T, E, QML_PTR_CAST(const float *, y.ffn_post_norm.data), m.eps, d->pf_t, E, QML_TENSOR_T_F32, d->st);
}

//------------------------------------------------------------
//Func : pf_ergo_ffn
//a pass's Amazon Ergo FFN (as ergo_ffn) from pf_x (the ffn_norm rows, fp32) into pf_h: the dense first layer's MLP, or the
//shared expert normed by ffn_post_norm_1 plus the routed experts by the decode kernel on pieces; normed by ffn_post_norm,
//pf_h = pf_h * res_ffn + it (nothing left pending for the next layer)
//  in: d; y; l; T
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_ergo_ffn(qml_runner * d, const qml_runner_layer_t & y, uint32_t l, uint32_t T)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd, F = d->ff;
    qml_tensor_status_t r;
    auto mlp = [&](const qml_runner_w_t & up, const qml_runner_w_t & down, float * out) {
        const uint32_t Fl = up.ne1;
        qml_tensor_status_t q;
        if ((q = pf_mm(d, up, d->pf_x, E, E, T, d->pf_u, F, false, QML_TENSOR_T_F32)) != QML_TENSOR_OK ||
            (q = ergo_relu2(d->pf_u, F, T, Fl, d->st)) != QML_TENSOR_OK)
            return q;
        return pf_mm(d, down, d->pf_u, F, Fl, T, out, E, false, QML_TENSOR_T_F32);
    };
    if (!has(y.up_exps))
        r = mlp(y.w_up, y.w_down, d->pf_t);
    else if ((r = mlp(y.sh_up, y.sh_down, d->pf_sh)) == QML_TENSOR_OK &&
             (r = qml_tensor_rmsnorm(d->pf_sh, E, T, E, QML_PTR_CAST(const float *, y.ffn_post_norm_1.data), m.eps, d->pf_sh, E, QML_TENSOR_T_F32, d->st)) == QML_TENSOR_OK)
    {
        if (d->pf_bmoe && !m.batch_invariant && T > QML_TENSOR_MV_MAX_S)
            // past one decode piece without batch invariance: the router over k_pf_ergo_rows tokens at a time, then the one-call
            // block (tokens grouped by expert, row groups of k_pf_ergo_chunk experts expanded to bf16, tensor-core GEMMs,
            // ReLU^2, each slot's output normed by its expert's weight): each uncached expert copied once a call instead of once
            // a piece, and GEMMs instead of the decode kernel on 64 rows (B200 x 2, 465 tokens: 4.0 s of the 7.4 s first token
            // was the decode kernel)
            for (uint32_t off = 0; r == QML_TENSOR_OK && off < T; off += k_pf_ergo_rows)
            {
                const uint32_t n = std::min(k_pf_ergo_rows, T - off), K = m.top_k;
                const float * xo = d->pf_x + QML_CAST(size_t, off) * E;
                qml_tensor_route_t ro{};
                ro.x = xo, ro.x_rs = E, ro.T = n, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = K;
                ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->pf_ids, ro.weights = d->pf_w, ro.logits = d->pf_lg, ro.gating = m.gating;
                ro.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
                ro.n_expert_groups = m.n_expert_groups, ro.n_group_used = m.n_group_used;
                if (d->pf_route && y.gate_inp.type == QML_TENSOR_T_F32)
                {
                    if ((r = qml_tensor_gemm_run(d->pf_route, xo, E, y.gate_inp.data, d->pf_lg, m.n_expert, n, d->st)) != QML_TENSOR_OK)
                        break;
                    ro.logits_ready = 1;
                }
                if ((r = qml_tensor_route(&ro, d->st)) != QML_TENSOR_OK)
                    break;
                qml_tensor_moe_ffn_t f{};
                f.gate_type = f.up_type = y.up_exps.type, f.down_type = y.down_exps.type;
                f.gate = f.up = y.up_exps.data, f.down = y.down_exps.data;   // act 4: no gate rows (never read)
                f.gate_nb1 = f.up_nb1 = y.up_exps.nb1, f.down_nb1 = y.down_exps.nb1;
                f.hidden = E, f.width = y.up_exps.ne1, f.n_expert = m.n_expert, f.in = xo, f.in_nb2 = QML_CAST(size_t, E) * 4;
                f.ids = d->pf_ids, f.ids_nb1 = QML_CAST(size_t, K) * 4, f.k_used = K, f.n_tokens = n;
                f.wsum = d->pf_w, f.wsum_nb1 = 4, f.wsum_nb2 = QML_CAST(size_t, K) * 4, f.sum = d->pf_t + QML_CAST(size_t, off) * E, f.sum_nb1 = QML_CAST(size_t, E) * 4;
                f.act = 4, f.exp_out_norm = QML_PTR_CAST(const float *, y.exp_out_norm.data), f.norm_eps = m.eps, f.chunk_experts = k_pf_ergo_chunk;
                f.peer_gpu = m.expert_peer;   // --expert-peer: the other GPU's PCIe takes every second uncached expert of the pass too
                xcache_set_ffn(d, l, f);
                r = qml_tensor_moe_ffn(d->pf_bmoe, &f, d->st);
            }
        else
            for (uint32_t off = 0; r == QML_TENSOR_OK && off < T; off += QML_TENSOR_MV_MAX_S)
                r = ergo_moe(d, y, l, d->pf_x + QML_CAST(size_t, off) * E, std::min<uint32_t>(QML_TENSOR_MV_MAX_S, T - off), d->pf_t + QML_CAST(size_t, off) * E,
                             d->pf_dmoe_ws, d->pf_dmoe_ws_bytes, k_pf_em_min_s);
        if (r == QML_TENSOR_OK)
            r = ew_add(d->pf_t, E, d->pf_sh, E, T, E, d->st);
    }
    if (r != QML_TENSOR_OK ||
        (r = qml_tensor_rmsnorm(d->pf_t, E, T, E, QML_PTR_CAST(const float *, y.ffn_post_norm.data), m.eps, d->pf_t, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
        (r = ergo_scale(d->pf_h, y.res_ffn, T, E, d->st)) != QML_TENSOR_OK)
        return r;
    return ew_add(d->pf_h, E, d->pf_t, E, T, E, d->st);
}

//------------------------------------------------------------
//Func : attn_gdn_pass
//the prefill pass's gated delta net of layer l (qml_runner_attn_ops; the body of pf_layer as it was): its output in pf_t
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_gdn_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, K = m.top_k, T = c.T, n_seqs = c.n_seqs, st_rows = c.st_rows;
    [[maybe_unused]] const qml_tensor_seq_pos_t * seqs = c.seqs;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> * causal = c.causal;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> & full = c.full;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    [[maybe_unused]] std::vector<qml_tensor_seq_pos_t> & gseq = c.gseq;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> & short_seqs = c.short_seqs, & short_c = c.short_c, & long_seqs = c.long_seqs, & long_c = c.long_c;
    [[maybe_unused]] const bool sdpa_long = c.sdpa_long, sdpa_long_c = c.sdpa_long_c;
    [[maybe_unused]] const int32_t * tok = c.tok, * rope = c.rope, * hw = c.hw;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] const bool x_bf = c.x_bf, post_ffn_norm = c.post_ffn_norm;
            // gated delta net (as the decode step's, record): the four projections of the normed rows, the causal conv from the
            // slot's history (zero at position 0: qml_runner_prefill_out), L2-normed Q / K, the gates, the delta net in 64-token
            // chunks at absolute positions, the gated RMS norm, the output projection into pf_t
            const uint32_t Sv = m.rec.S, Hv = m.rec.Hv, HK = m.rec.Hk * Sv, DI = Hv * Sv, CH = DI + 2 * HK;
            float * gt = d->pf_rab + QML_CAST(size_t, T) * 2 * Hv, * bt = gt + QML_CAST(size_t, T) * Hv;
            const bool ch = m.rec.decay_rank != 0;                // a decay per key channel (Raon-1 RDA, as the decode step's)
            // the normed rows as bf16 (x_bf), the gated norm's rows as bf16 when the output projection runs on the bf16 path
            const int xt = x_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32;
            const bool on_bf = pf_dense_takes(d, y.ssm_out, DI, T);
            if (ch ? (r = pf_mm(d, y.ssm_qkv, d->pf_x, E, E, T, d->pf_c, CH)) != QML_TENSOR_OK ||
                     (r = pf_mm(d, y.ssm_z, d->pf_x, E, E, T, d->pf_rz, DI)) != QML_TENSOR_OK ||
                     (r = pf_mm(d, y.ssm_write, d->pf_x, E, E, T, d->pf_rab, 2 * Hv)) != QML_TENSOR_OK ||
                     (r = pf_mm(d, y.ssm_beta, d->pf_x, E, E, T, d->pf_rab + Hv, 2 * Hv)) != QML_TENSOR_OK ||
                     (r = pf_mm(d, y.ssm_decay_a, d->pf_x, E, E, T, d->pf_mb.dec, m.rec.decay_rank)) != QML_TENSOR_OK ||
                     (r = pf_mm(d, y.ssm_decay_b, d->pf_mb.dec, m.rec.decay_rank, m.rec.decay_rank, T, d->pf_mb.gch, Hv * Sv)) != QML_TENSOR_OK
                   : (r = pf_mm(d, y.ssm_qkv, d->pf_x, E, E, T, d->pf_c, CH, false, xt)) != QML_TENSOR_OK ||
                (r = pf_mm(d, y.ssm_z, d->pf_x, E, E, T, d->pf_rz, DI, pf_i8_takes(d, y.ssm_qkv, E, T), xt)) != QML_TENSOR_OK ||
                (r = pf_mm(d, y.ssm_alpha, d->pf_x, E, E, T, d->pf_rab, 2 * Hv, pf_i8_takes(d, y.ssm_z, E, T), xt)) != QML_TENSOR_OK ||
                (r = pf_mm(d, y.ssm_beta, d->pf_x, E, E, T, d->pf_rab + Hv, 2 * Hv, pf_i8_takes(d, y.ssm_alpha, E, T), xt)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
            qml_tensor_conv_t cv{};
            cv.ch = CH, cv.K = m.rec.K, cv.n_slots = st_rows, cv.n_all = T, cv.silu = 1, cv.x = d->pf_c, cv.x_ts = CH;
            cv.w = QML_PTR_CAST(const float *, y.ssm_conv1d.data), cv.state_in = y.conv_state, cv.state_out = y.conv_state, cv.out = d->pf_rc, cv.out_ts = CH;
            const bool l2f = Sv == 128;                          // Q and K L2-normed in the conv's kernel (as the decode step's)
            if (l2f)
                cv.l2_heads = m.rec.Hk, cv.l2_eps = m.eps, cv.l2_q = d->pf_rqk, cv.l2_k = d->pf_rqk + QML_CAST(size_t, T) * HK;
            // on cc 10 without batch invariance the conv writes q, k and v as bf16 for the device kind's gated delta net (vLLM's
            // layout: half the conv's writes and the chunk kernel's reads; TMA boxes into its tiles); the conv refuses passes its
            // bf16 kernel does not take, which then run in fp32
            static const bool gdn_dev = [] { const char * e = qml_env_get(QML_ENV_NK_GDN_PATH); return !e || !strcmp(e, "dev"); }();
            // (dec_fixed: at any number of rows, one kernel for every pass)
            bool qkv_bf = l2f && !ch && is_cc10() && gdn_dev && d->dev && d->dev->gdn && d->dev->gdn_supported && (d->dec_fixed || (!m.batch_invariant && T > 64));
            if (qkv_bf)
            {
                uint16_t * qb = QML_PTR_CAST(uint16_t *, d->pf_rqk);
                cv.out_type = QML_TENSOR_T_BF16, cv.l2_k = QML_PTR_CAST(float *, qb + QML_CAST(size_t, T) * HK);
                if ((r = qml_tensor_conv(&cv, rseq.data(), n_seqs, d->st)) == QML_TENSOR_E_ARG)
                    qkv_bf = false, cv.out_type = QML_TENSOR_T_F32, cv.l2_k = d->pf_rqk + QML_CAST(size_t, T) * HK;
                else if (r != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
            }
            if ((!qkv_bf && (r = qml_tensor_conv(&cv, rseq.data(), n_seqs, d->st)) != QML_TENSOR_OK) ||
                (!l2f && (r = qml_tensor_l2norm(d->pf_rc, CH, T, m.rec.Hk, Sv, m.eps, d->pf_rqk, d->st)) != QML_TENSOR_OK) ||
                (!l2f && (r = qml_tensor_l2norm(d->pf_rc + HK, CH, T, m.rec.Hk, Sv, m.eps, d->pf_rqk + QML_CAST(size_t, T) * HK, d->st)) != QML_TENSOR_OK) ||
                (r = qml_tensor_gdn_gates(ch ? d->pf_mb.gch : d->pf_rab, d->pf_rab + Hv, 2 * Hv, QML_PTR_CAST(const float *, y.ssm_dt_b.data), QML_PTR_CAST(const float *, y.ssm_a.data), T, Hv,
                                      ch ? Sv : 0u, m.rec.floor, ch ? d->pf_rab : nullptr, ch ? d->pf_mb.gch : gt, bt, ch ? d->pf_mb.vs : nullptr, d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
            qml_tensor_gdn_t g{};
            g.Hk = m.rec.Hk, g.Hv = Hv, g.Sk = g.Sv = Sv, g.head_map = m.rec.head_map, g.n_slots = st_rows, g.n_all = T;
            g.q = d->pf_rqk, g.q_ts = HK, g.k = d->pf_rqk + QML_CAST(size_t, T) * HK, g.k_ts = HK, g.v = d->pf_rc + QML_CAST(size_t, 2) * HK, g.v_ts = CH;
            if (qkv_bf)
                g.in_type = QML_TENSOR_T_BF16, g.k = QML_PTR_CAST(const float *, QML_PTR_CAST(const uint16_t *, d->pf_rqk) + QML_CAST(size_t, T) * HK),
                g.v = QML_PTR_CAST(const float *, QML_PTR_CAST(const uint16_t *, d->pf_rc) + QML_CAST(size_t, 2) * HK);
            g.g = gt, g.beta = bt, g.state_in = y.ssm_state, g.state_out = y.ssm_state, g.state_type = QML_TENSOR_T_BF16, g.out = d->pf_o;
            if (ch)
                g.g = d->pf_mb.gch, g.g_ch = 1, g.v_scale = d->pf_mb.vs;
            // the device kernel set's chunk kernel where the set has one and it takes the call (H200: sm90_gdn, default since
            //; QML_NK_GDN_PATH=simt / tc (diagnosis) keep the tensor library's kernels
            g.any_order = m.batch_invariant && !d->dec_fixed ? 0u : 1u, g.fixed_order = d->dec_fixed && qkv_bf ? 1u : 0u;
            const bool on_dev = gdn_dev && d->dev && d->dev->gdn && d->dev->gdn_supported && d->dev->gdn_supported(&g);
            if (qkv_bf && !on_dev)
                return pf_fail(d, __LINE__, QML_TENSOR_E_ARG);    // bf16 inputs only for the device kind (checked above)
            if ((r = on_dev ? d->dev->gdn(&g, gseq.data(), n_seqs, d->st) : qml_tensor_gdn_aligned(&g, gseq.data(), n_seqs, d->pf_gdn_ws, d->pf_gdn_ws_bytes, d->st)) != QML_TENSOR_OK ||
                (r = qml_tensor_gated_rmsnorm(d->pf_o, d->pf_rz, T * Hv, Sv, QML_PTR_CAST(const float *, y.ssm_norm.data), m.eps, ch || m.rec.gate_sigmoid ? 1 : 0, d->pf_rc,
                                              on_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
                (r = pf_mm(d, y.ssm_out, d->pf_rc, DI, DI, T, d->pf_t, E, false, on_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : pf_mamba_out
//the Mamba2 layer's output projection of a pass, out[t] = W in[t], from int8 codes of the rows for every number of rows, as the decode
//step (and llama.cpp) computes it: a quantized Nemotron-H answers well only that way. Cascade-3 Q4_0 / Q8_0, "1 to N" and the question for
//the last number, 34 lengths: 17 right with the bf16 path, 32 with the decode step's matvec, 31 with the int8 kernel; llama.cpp 34, and 18 of 31
//with this one product computed in fp32. The device kind's int8 kernel, else the decode step's matvec. The choice does not depend on the
//rows of the pass
//  in: d; w; in — [T][k] fp32 rows; k; T; out (out) — [T][w.ne1]
// out: status
//------------------------------------------------------------
qml_tensor_status_t pf_mamba_out(qml_runner * d, const qml_runner_w_t & w, const float * in, uint32_t k, uint32_t T, float * out)
{
    if (!quantized(w) || !d->pf_i8q || k > d->pf_i8_k)
        return pf_mm(d, w, in, k, k, T, out, w.ne1, false, QML_TENSOR_T_F32);
    const bool dev = d->dev && d->dev->i8_gemm && d->dev->i8_supported && d->dev->i8_supported(w.type, w.ne1, k) &&
                     (w.type != QML_TENSOR_T_Q8_0 || (w.nb1 % 16 == 0 && QML_PTR_CAST(uintptr_t, w.data) % 16 == 0));
    const uint32_t piece = !dev ? QML_TENSOR_MV_MAX_S : is_cc10() ? k_pf_mamba_rows_cc10 : k_pf_mamba_rows;
    for (uint32_t off = 0; off < T; off += piece)
    {
        const uint32_t n = std::min(piece, T - off);
        float * o = out + QML_CAST(size_t, off) * w.ne1;
        qml_tensor_quant_t q{};
        q.x = in + QML_CAST(size_t, off) * k, q.x_rs = k, q.S = n, q.K = k, q.q = d->pf_i8q, q.d = d->pf_i8d, q.s = d->pf_i8s;
        qml_tensor_status_t r = qml_tensor_quant_rows(&q, d->st);
        if (r != QML_TENSOR_OK)
            return r;
        if (dev)
        {
            qml_device_i8_gemm_t g{ w.type, w.data, w.nb1, w.ne1, k, d->pf_i8q, d->pf_i8d, n, o, w.ne1, d->pf_i8s, 0u };
            r = d->dev->i8_gemm(&g, d->st);
        }
        else
        {
            qml_tensor_mv_t p{};
            p.w_type = w.type, p.w = w.data, p.nb1 = w.nb1, p.n_out = w.ne1, p.K = k, p.S = n, p.out = o, p.out_rs = w.ne1, p.op = QML_TENSOR_MV_STORE;
            p.xq = d->pf_i8q, p.xd = d->pf_i8d, p.xs = d->pf_i8s, p.mma_min_s = d->m.mv_mma_min_s, p.mma_order = d->m.mv_mma_order;
            r = qml_tensor_matvec(&p, d->st);
        }
        if (r != QML_TENSOR_OK)
            return r;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : attn_mamba2_pass
//the prefill pass's Mamba2 layer of l (Nemotron-H; as attn_mamba2_step): the projections of the normed rows, the causal conv
//from the slot's history (zero at position 0), the scan token by token (the decode step's sums), the gated group norm, the
//output projection into pf_t
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_mamba2_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, T = c.T, H = m.rec.Hv, G = m.rec.Hk, N = m.rec.S, P = m.mamba_p, DI = H * P, CH = DI + 2 * G * N;
    qml_tensor_status_t & r = c.r;
    const int xt = c.x_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32;
    if ((r = pf_mm(d, y.ssm_qkv, d->pf_x, E, E, T, d->pf_c, CH, false, xt)) != QML_TENSOR_OK ||
        (r = pf_mm(d, y.ssm_z, d->pf_x, E, E, T, d->pf_rz, DI, pf_i8_takes(d, y.ssm_qkv, E, T), xt)) != QML_TENSOR_OK ||
        (r = pf_mm(d, y.ssm_alpha, d->pf_x, E, E, T, d->pf_rab, H, pf_i8_takes(d, y.ssm_z, E, T), xt)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    qml_tensor_conv_t cv{};
    cv.ch = CH, cv.K = m.rec.K, cv.n_slots = c.st_rows, cv.n_all = T, cv.silu = 0, cv.x = d->pf_c, cv.x_ts = CH;
    cv.w = QML_PTR_CAST(const float *, y.ssm_conv1d.data), cv.state_in = y.conv_state, cv.state_out = y.conv_state, cv.out = d->pf_rc, cv.out_ts = CH;
    qml_tensor_ssm_t sc{};
    sc.H = H, sc.P = P, sc.N = N, sc.G = G, sc.n_slots = c.st_rows, sc.n_all = T, sc.xbc = d->pf_rc, sc.xbc_ts = CH;
    sc.conv_b = QML_PTR_CAST(const float *, y.ssm_conv1d_b.data), sc.dt = d->pf_rab, sc.dt_ts = H;
    sc.dt_bias = QML_PTR_CAST(const float *, y.ssm_dt_b.data), sc.A = QML_PTR_CAST(const float *, y.ssm_a.data), sc.D = QML_PTR_CAST(const float *, y.ssm_d.data);
    sc.state_in = y.ssm_state, sc.state_out = y.ssm_state, sc.out = d->pf_o, sc.out_ts = DI;
    // the gated norm's rows into pf_rc (the conv's rows are read by then), fp32 for the output projection
    if ((r = qml_tensor_conv(&cv, c.rseq.data(), c.n_seqs, d->st)) != QML_TENSOR_OK || (r = qml_tensor_ssm_scan(&sc, c.rseq.data(), c.n_seqs, d->st)) != QML_TENSOR_OK ||
        (r = qml_tensor_ssm_norm(d->pf_o, DI, d->pf_rz, DI, T, G, DI / G, QML_PTR_CAST(const float *, y.ssm_norm.data), m.eps, d->pf_rc, DI, QML_TENSOR_T_F32,
                                 d->st)) != QML_TENSOR_OK ||
        (r = pf_mamba_out(d, y.ssm_out, d->pf_rc, DI, T, d->pf_t)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : attn_mla_pass
//the prefill pass's latent attention of layer l (qml_runner_attn_ops; the body of pf_layer as it was): its output in pf_t
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_mla_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, K = m.top_k, T = c.T, n_seqs = c.n_seqs, st_rows = c.st_rows;
    [[maybe_unused]] const qml_tensor_seq_pos_t * seqs = c.seqs;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> * causal = c.causal;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> & full = c.full;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    [[maybe_unused]] std::vector<qml_tensor_seq_pos_t> & gseq = c.gseq;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> & short_seqs = c.short_seqs, & short_c = c.short_c, & long_seqs = c.long_seqs, & long_c = c.long_c;
    [[maybe_unused]] const bool sdpa_long = c.sdpa_long, sdpa_long_c = c.sdpa_long_c;
    [[maybe_unused]] const int32_t * tok = c.tok, * rope = c.rope, * hw = c.hw;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] const bool x_bf = c.x_bf, post_ffn_norm = c.post_ffn_norm;
            if (!full.empty())                                  // latent attention: no full-attention sequences
                return pf_fail(d, __LINE__, QML_TENSOR_E_ARG);
            if ((r = pf_mla(d, y, T, seqs, n_seqs, rope)) != QML_TENSOR_OK)
                return r;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : idx_low
//Mistral 5's sparse attention in a pass: the sequences' rows below m.idx_topk, which attend to every row before them as other
//models' (the rows from there on: idx_attn)
//  in: m; seqs, n
// out: the sequences cut there (none left: no entry)
//------------------------------------------------------------
std::vector<qml_tensor_seq_pos_t> idx_low(const qml_runner_model_t & m, const qml_tensor_seq_pos_t * seqs, uint32_t n)
{
    std::vector<qml_tensor_seq_pos_t> v;
    for (uint32_t s = 0; s < n; s++)
        if (!m.idx_topk || seqs[s].pos0 < m.idx_topk)
        {
            v.push_back(seqs[s]);
            if (m.idx_topk)
                v.back().n_tokens = std::min(v.back().n_tokens, m.idx_topk - v.back().pos0);
        }
    return v;
}

//------------------------------------------------------------
//Func : attn_std_pass
//the prefill pass's attention of layer l (qml_runner_attn_ops; the body of pf_layer as it was): its output in pf_t
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t attn_std_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, K = m.top_k, T = c.T, n_seqs = c.n_seqs, st_rows = c.st_rows;
    [[maybe_unused]] const qml_tensor_seq_pos_t * seqs = c.seqs;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> * causal = c.causal;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> & full = c.full;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    [[maybe_unused]] std::vector<qml_tensor_seq_pos_t> & gseq = c.gseq;
    [[maybe_unused]] const std::vector<qml_tensor_seq_pos_t> & short_seqs = c.short_seqs, & short_c = c.short_c, & long_seqs = c.long_seqs, & long_c = c.long_c;
    [[maybe_unused]] const bool sdpa_long = c.sdpa_long, sdpa_long_c = c.sdpa_long_c;
    [[maybe_unused]] const int32_t * tok = c.tok, * rope = c.rope, * hw = c.hw;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] const bool x_bf = c.x_bf, post_ffn_norm = c.post_ffn_norm;
        // the layer's own shape (Gemma 4's layer kinds); without a V projection V is the K projection (rk.v_is_k)
        const ldims_t ad = dims_of(m, y);
        const uint32_t HQD = ad.HQD, KVD = ad.KVD, QD = ad.QD, C = ad.C, nqkv = !has(y.wk) ? 1 : has(y.wv) ? 3 : 2;   // no wk: Q only
        const qml_runner_w_t * ws[3] = { &y.wq, &y.wk, &y.wv }, * bs[3] = { &y.bq, &y.bk, &y.bv };
        const uint32_t at0[3] = { 0, QD, QD + KVD }, wd[3] = { QD, KVD, KVD };
        for (uint32_t j = 0; j < nqkv; j++)                     // the rows' int8 codes made once for the three
            if ((r = pf_mm(d, *ws[j], d->pf_x, E, E, T, d->pf_c + at0[j], C, j > 0 && pf_i8_takes(d, *ws[j - 1], E, T),
                           x_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        for (uint32_t j = 0; j < nqkv; j++)                     // projection biases (qwen2, gpt-oss)
            if (has(*bs[j]) && (r = qml_tensor_bias_rows(d->pf_c + at0[j], QML_PTR_CAST(const float *, bs[j]->data), T, wd[j], C, d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        qml_tensor_rope_kv_t rk{};
        rk.c = d->pf_c, rk.T = T, rk.hq = m.HQ, rk.hkv = has(y.wk) ? ad.HKV : 0u, rk.d = ad.D, rk.n_rot = ad.n_rot, rk.neox = m.neox;
        rk.v_norm = m.v_norm, rk.v_is_k = has(y.wv) ? 0u : 1u;
        rk.theta_scale = y.theta_scale > 0.0f ? y.theta_scale : y.swa && m.theta_scale_swa > 0.0f ? m.theta_scale_swa : m.theta_scale;
        rk.freq_scale = y.swa && m.theta_scale_swa > 0.0f ? m.freq_scale_swa : m.freq_scale, rk.eps = m.eps;
        rk.q_norm = has(y.q_norm) ? QML_PTR_CAST(const float *, y.q_norm.data) : nullptr;
        rk.k_norm = has(y.k_norm) ? QML_PTR_CAST(const float *, y.k_norm.data) : nullptr, rk.freq_factors = y.rope_freqs, rk.tok = rope, rk.qh = d->pf_qh;
        rk.q_norm_hw = has(y.q_norm_hw) ? QML_PTR_CAST(const float *, y.q_norm_hw.data) : nullptr;
        rk.k_norm_hw = has(y.k_norm_hw) ? QML_PTR_CAST(const float *, y.k_norm_hw.data) : nullptr;
        rk.pool = m.pool, rk.span = m.span, rk.bpt = m.bpt, rk.k_off = y.k_off, rk.v_off = y.v_off, rk.mscale = m.mscale, rk.kv_dtype = m.kv_dtype;
        rk.blk = m.blk, rk.blk_per_slot = m.blk_per_slot, rk.q_gate = m.q_gate, rk.gate = m.q_gate ? d->pf_gate : nullptr;
        rk.pos_hw = hw, rk.theta_scale_hw = m.theta_scale_hw;
        std::copy(m.sections, m.sections + 4, rk.sections), rk.mrope = m.mrope;
        if (y.ring_k)                                           // sliding-window ring: row = position mod ring (the scheduler cuts
            rk.pool = y.ring_k, rk.v_pool = y.ring_v, rk.span = QML_CAST(uint64_t, m.ring) * y.ring_rb, rk.bpt = y.ring_rb, rk.k_off = rk.v_off = 0,
            rk.ring = m.ring, rk.blk = nullptr;                 //   passes so that the window and the pass fit the ring)
        if ((r = qml_tensor_rope_kv(&rk, d->st)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        if (m.kv_dtype == QML_DTYPE_I8)
        {
            // rows of codes and scales: the layer's K and V of the pass's sequences as f16 into kvf, where the attention below reads
            qml_tensor_kv_f16_t kf{};
            kf.pool = m.pool, kf.span = m.span, kf.bpt = m.bpt, kf.k_off = y.k_off, kf.v_off = y.v_off, kf.blk = m.blk, kf.blk_per_slot = m.blk_per_slot;
            kf.hkv = m.HKV, kf.d = m.D, kf.tab = d->kvf_tab, kf.n = d->kvf_n, kf.out = d->kvf;
            if ((r = qml_tensor_kv_f16(&kf, d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        }
        // Mistral 5's sparse attention: every row's indexer key first, then the scores of the rows from the budget on
        std::vector<qml_tensor_seq_pos_t> low;
        bool sparse = false;
        for (uint32_t s = 0; m.idx_topk && s < n_seqs; s++)
            sparse = sparse || seqs[s].pos0 + seqs[s].n_tokens > m.idx_topk;
        if (m.idx_topk)
        {
            low = idx_low(m, seqs, n_seqs);
            if (causal || !full.empty() || x_bf ||
                (r = idx_rows(d, y, d->pw, d->pf_x, T,
                              [&](const qml_runner_w_t & w, const float * in, uint32_t in_ld, uint32_t k, float * out, uint32_t out_ld) {
                                  return pf_mm(d, w, in, in_ld, k, T, out, out_ld, false, QML_TENSOR_T_F32);
                              }, rope, sparse)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r != QML_TENSOR_OK ? r : QML_TENSOR_E_ARG);
        }
        // the attention table of this layer: a full layer of a model whose image rows attend each other both ways on the
        // sliding-window layers only (Gemma 4, qml_runner_rows_t.bidir 2) takes the causal table
        const bool use_c = causal && !y.swa;
        const qml_tensor_seq_pos_t * ls = use_c ? causal->data() : m.idx_topk ? low.data() : seqs;
        const uint32_t ln = use_c ? QML_CAST(uint32_t, causal->size()) : m.idx_topk ? QML_CAST(uint32_t, low.size()) : n_seqs;
        const std::vector<qml_tensor_seq_pos_t> * lshort = use_c ? &short_c : &short_seqs;
        const std::vector<qml_tensor_seq_pos_t> & llist = use_c ? long_c : long_seqs;
        const bool llong = use_c ? sdpa_long_c : sdpa_long;
        qml_attention_t at = pf_attn_of(d, y, T, d->pf_qh, d->pf_o);
        // the device's attention alone writes the layer's output and the output projection runs on the bf16 path: bf16 rows
        // into pf_o (the values that path made of the fp32 rows)
        // a layer of the engine's kernel (pf_nk_attn) that the device kind takes (sums in any order: every sequence on it)
        const bool nk = pf_nk_attn(d, y);
        bool nk_dev = false;
        if (nk && !m.batch_invariant && d->dev && d->dev->attn_supported)
        {
            const qml_attention_t a = pf_nk_attn_of(d, y, T, d->pf_qh, d->pf_o);
            nk_dev = a.any_order && d->dev->attn_supported(&a);
        }
        const bool o_bf = (nk ? nk_dev : !llong) && full.empty() && !m.q_gate && pf_dense_takes(d, y.wo, HQD, T);
        at.out_f32 = o_bf ? 0u : 1u;
        if (!ln)
            ;                                                       // (every row past the sparse attention's budget)
        else if (pf_nk_attn(d, y))
        {
            // sinks, window or ring: the engine's attention kernel; a full layer with sinks takes its long sequences
            // to cuDNN with the sinks as the other long passes (gpt-oss 24,000 tokens: 1,250 against 1,000 ms on ggml's path)
            qml_attention_t an = pf_nk_attn_of(d, y, T, d->pf_qh, d->pf_o);
            // (a full layer the device's kernel does not take, Qwen3.5's head width 256: its long sequences to cuDNN too)
            const bool sink_long = (has(y.sinks) ? d->pf_sdpa_sink != nullptr : d->pf_sdpa != nullptr) && !y.swa && !y.ring_k &&
                                   !llist.empty();
            // sums in any order where the device's kernel takes the call (H200: head width 256 / 512 with a window or ring,
            // Gemma 4's layer kinds): every sequence on it
            if (nk_dev)
            {
                an.out_f32 = at.out_f32;                            // bf16 rows for the output matmul (o_bf)
                for (uint32_t o = 0; o < ln; o += k_full_attn_call)
                    if ((r = d->dev->attn(&an, ls + o, std::min(k_full_attn_call, ln - o), d->pf_attn_ws, d->pf_attn_ws_bytes, d->st)) != QML_TENSOR_OK)
                        return pf_fail(d, __LINE__, r);
            }
            else if (!sink_long)
            {
                if ((r = nk_attn_rounds(&an, ls, ln, d->pf_nk_ws, d->pf_nk_ws_bytes, d->st)) != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
            }
            else
            {
                if (!(*lshort).empty() &&
                    (r = nk_attn_rounds(&an, (*lshort).data(), QML_CAST(uint32_t, (*lshort).size()), d->pf_nk_ws, d->pf_nk_ws_bytes, d->st)) != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
                for (const qml_tensor_seq_pos_t & q1 : llist)
                {
                    const pf_kv_t kv = pf_kv_of(d, y, q1.slot);
                    for (uint32_t off = 0; off < q1.n_tokens; off += k_pf_sdpa_rows)
                    {
                        const uint32_t nn = std::min(k_pf_sdpa_rows, q1.n_tokens - off), row = q1.tok_offset + off;
                        const char * q = QML_PTR_CAST(const char *, d->pf_qh) + QML_CAST(size_t, row) * HQD * 2;
                        if ((r = has(y.sinks) ? qml_attention_sdpa_prefill_hfs(pf_sdpa_of(d, true, nn), q, kv.k, kv.v, QML_PTR_CAST(const float *, y.sinks.data),
                                                                        d->pf_o + QML_CAST(size_t, row) * HQD, nn, q1.pos0 + off + nn, d->st)
                                              : qml_attention_sdpa_prefill_hf(pf_sdpa_of(d, false, nn), q, kv.k, kv.v, d->pf_o + QML_CAST(size_t, row) * HQD, nn,
                                                                       q1.pos0 + off + nn, d->st)) != QML_TENSOR_OK)
                            return pf_fail(d, __LINE__, r);
                    }
                }
            }
        }
        else if (llong)
        {
            // long sequences on cuDNN (their slot's rows from position 0), the others split-wide
            for (size_t o = 0; o < (*lshort).size(); o += k_full_attn_call)
                if ((r = d->dev->attn(&at, (*lshort).data() + o, QML_CAST(uint32_t, std::min<size_t>(k_full_attn_call, (*lshort).size() - o)), d->pf_attn_ws,
                                      d->pf_attn_ws_bytes, d->st)) != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
            for (const qml_tensor_seq_pos_t & q1 : llist)
            {
                const pf_kv_t kv = pf_kv_of(d, y, q1.slot);
                for (uint32_t off = 0; off < q1.n_tokens; off += k_pf_sdpa_rows)
                {
                    const uint32_t nn = std::min(k_pf_sdpa_rows, q1.n_tokens - off), row = q1.tok_offset + off;
                    if ((r = qml_attention_sdpa_prefill_hf(pf_sdpa_of(d, false, nn), QML_PTR_CAST(const char *, d->pf_qh) + QML_CAST(size_t, row) * HQD * 2, kv.k, kv.v,
                                                    d->pf_o + QML_CAST(size_t, row) * HQD, nn, q1.pos0 + off + nn, d->st)) != QML_TENSOR_OK)
                        return pf_fail(d, __LINE__, r);
                }
            }
        }
        else
            for (uint32_t o = 0; o < ln; o += k_full_attn_call)   // pieces: a full-attention sequence's entries (ln past the path's)
                if ((r = d->dev->attn(&at, ls + o, std::min(k_full_attn_call, ln - o), d->pf_attn_ws, d->pf_attn_ws_bytes, d->st)) != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
        for (uint32_t s = 0; sparse && s < n_seqs; s++)
        {
            // the rows from the budget on, d->idx_cap a call: the decode step's kernels
            const uint32_t end = seqs[s].tok_offset + seqs[s].n_tokens;
            for (uint32_t row = seqs[s].tok_offset + (seqs[s].pos0 < m.idx_topk ? m.idx_topk - seqs[s].pos0 : 0u); row < end; row += d->idx_cap)
            {
                const uint32_t n = std::min(d->idx_cap, end - row), last = seqs[s].pos0 + (row + n - 1 - seqs[s].tok_offset);
                qml_attention_t a = at;
                a.q = QML_PTR_CAST(const char *, d->pf_qh) + QML_CAST(size_t, row) * HQD * 2;
                a.out = QML_PTR_CAST(char *, d->pf_o) + QML_CAST(size_t, row) * HQD * (o_bf ? 2 : 4);
                if (cudaMemcpy2DAsync(d->idx_dev, 8, rope + QML_CAST(size_t, row) * 3, 12, 8, n, cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
                    return pf_fail(d, __LINE__, QML_TENSOR_E_CUDA);
                if ((r = idx_attn(d, y, d->pw, row, a, n, d->idx_dev, std::min(m.max_rows, last + 1))) != QML_TENSOR_OK)
                    return pf_fail(d, d->rec_line, r);
            }
        }
        // full-attention sequences (OpenVLA-OFT): every row against all of the sequence's keys, k_pf_full_q rows a call
        for (const qml_tensor_seq_pos_t & f : full)
        {
            const pf_kv_t kv = pf_kv_of(d, y, f.slot);
            for (uint32_t off = 0; off < f.n_tokens; off += k_pf_full_q)
            {
                const uint32_t nn = std::min(k_pf_full_q, f.n_tokens - off), row = f.tok_offset + off;
                if ((r = qml_attention_sdpa_prefill_hf(d->pf_sdpa_full, QML_PTR_CAST(const char *, d->pf_qh) + QML_CAST(size_t, row) * HQD * 2, kv.k, kv.v,
                                                d->pf_o + QML_CAST(size_t, row) * HQD, nn, f.pos0 + f.n_tokens, d->st)) != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
            }
        }
        // the output gate on every row after attention, whichever kernel ran it (cuDNN and the tensor-core attention
        // have none): the values qml_attention_run's gate gives
        if (m.q_gate && (r = out_gate(d, d->pf_o, HQD, d->pf_gate, HQD, 1, HQD, T)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        if ((r = pf_mm(d, y.wo, d->pf_o, HQD, HQD, T, d->pf_t, E, false, o_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32)) != QML_TENSOR_OK ||
            (has(y.bo) && (r = qml_tensor_bias_rows(d->pf_t, QML_PTR_CAST(const float *, y.bo.data), T, E, E, d->st)) != QML_TENSOR_OK) ||
            (has(y.attn_post_norm) && !post_ffn_norm &&           // Gemma 3: the output normed before the residual add
             (r = qml_tensor_rmsnorm(d->pf_t, E, T, E, QML_PTR_CAST(const float *, y.attn_post_norm.data), m.eps, d->pf_t, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK) ||
            (has(y.res_attn) && (r = ergo_scale(d->pf_h, y.res_attn, T, E, d->st)) != QML_TENSOR_OK))   // Ergo: the blend (pf_t added below)
            return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_ergo_pass
//the prefill pass's Amazon Ergo FFN and blend of layer l (qml_runner_ffn_ops; the end of pf_layer as it was)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_ergo_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, K = m.top_k, T = c.T, n_seqs = c.n_seqs, st_rows = c.st_rows;
    [[maybe_unused]] const qml_tensor_seq_pos_t * seqs = c.seqs;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& pf_post = *c.pf_post;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool block_exps = c.block_exps, dmoe = c.dmoe, route_gemm = c.route_gemm, block_moe = c.block_moe;
    [[maybe_unused]] const float * fx = c.fx;
    [[maybe_unused]] const bool ffn_bf = c.ffn_bf, ex_bf = c.ex_bf, xb_on = c.xb_on, short_block = c.short_block;
        // Amazon Ergo: its FFN and the blend into pf_h (nothing pending)
        if ((r = pf_ergo_ffn(d, y, l, T)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        pend = false;
        return QML_TENSOR_OK;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_relu2_pass
//the prefill pass's Nemotron-H FFN of layer l (as ffn_relu2_step; the layer's end, nothing pending): from pf_x (the ffn_norm
//rows), the gate-less ReLU^2 shared expert into pf_sh, the routed experts added into pf_h by the decode kernel on pieces, then
//pf_sh added
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_relu2_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[l];
    const uint32_t E = m.n_embd, T = c.T, F = d->ff;
    qml_tensor_status_t & r = c.r;
    *c.pend = false;
    if (!has(y.up_exps))
        return QML_TENSOR_OK;
    const bool sh = has(y.sh_up);
    if (sh && ((r = pf_mm(d, y.sh_up, d->pf_x, E, E, T, d->pf_u, F, false, QML_TENSOR_T_F32)) != QML_TENSOR_OK ||
               (r = ergo_relu2(d->pf_u, F, T, y.sh_up.ne1, d->st)) != QML_TENSOR_OK ||
               (r = pf_mm(d, y.sh_down, d->pf_u, F, y.sh_up.ne1, T, d->pf_sh, E, false, QML_TENSOR_T_F32)) != QML_TENSOR_OK))
        return pf_fail(d, __LINE__, r);
    // --expert-host, a pass past k_pf_relu2_cached rows: the layer's experts copied once, not read over PCIe again by every piece (the
    // same rows, the same bits); the cache keeps what the decode steps put there
    const void * stage = nullptr;
    if (const size_t dn = relu2_stage_down(y), db = QML_CAST(size_t, y.down_exps.ne2) * y.down_exps.nb2;
        T > k_pf_relu2_cached && d->pf_xstage && relu2_on_host(d, y) && dn + db <= d->pf_xstage_bytes)
    {
        if (cudaMemcpyAsync(d->pf_xstage, y.up_exps.data, QML_CAST(size_t, y.up_exps.ne2) * y.up_exps.nb2, cudaMemcpyDefault, d->st) != cudaSuccess ||
            cudaMemcpyAsync(QML_PTR_CAST(uint8_t *, d->pf_xstage) + dn, y.down_exps.data, db, cudaMemcpyDefault, d->st) != cudaSuccess)
            return pf_fail(d, __LINE__, r = QML_TENSOR_E_CUDA);
        stage = d->pf_xstage;
    }
    // the experts in device memory (theirs or the copy): calls of the rows the workspace holds, each expert read once a call (the
    // same bits); through the cache pieces of the kernel's row limit
    const uint32_t piece = !d->xc_slots || stage ? std::max<uint32_t>(d->pf_dmoe_rows, QML_TENSOR_MV_MAX_S) : QML_TENSOR_MV_MAX_S;
    for (uint32_t off = 0; off < T; off += piece)
        if ((r = relu2_moe(d, y, l, d->pf_x + QML_CAST(size_t, off) * E, std::min<uint32_t>(piece, T - off), d->pf_h + QML_CAST(size_t, off) * E,
                           d->pf_dmoe_ws, d->pf_dmoe_ws_bytes, k_pf_em_min_s, stage)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
    if (sh && (r = ew_add(d->pf_h, E, d->pf_sh, E, T, E, d->st)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_g4_pass
//the prefill pass's Gemma 4 FFN of layer l (qml_runner_ffn_ops; the end of pf_layer as it was)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_g4_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, K = m.top_k, T = c.T, n_seqs = c.n_seqs, st_rows = c.st_rows;
    [[maybe_unused]] const qml_tensor_seq_pos_t * seqs = c.seqs;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& pf_post = *c.pf_post;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool block_exps = c.block_exps, dmoe = c.dmoe, route_gemm = c.route_gemm, block_moe = c.block_moe;
    [[maybe_unused]] const float * fx = c.fx;
    [[maybe_unused]] const bool ffn_bf = c.ffn_bf, ex_bf = c.ex_bf, xb_on = c.xb_on, short_block = c.short_block;
        // Gemma 4: the dense FFN and the experts (as g4_ffn) into pf_t, added at the next layer's norm
        if ((r = pf_g4_ffn(d, y, l, T)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        pend = true;
        return QML_TENSOR_OK;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_dense_pass
//the prefill pass's dense FFN of layer l (qml_runner_ffn_ops; the end of pf_layer as it was)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_dense_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, K = m.top_k, T = c.T, n_seqs = c.n_seqs, st_rows = c.st_rows;
    [[maybe_unused]] const qml_tensor_seq_pos_t * seqs = c.seqs;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& pf_post = *c.pf_post;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool block_exps = c.block_exps, dmoe = c.dmoe, route_gemm = c.route_gemm, block_moe = c.block_moe;
    [[maybe_unused]] const float * fx = c.fx;
    [[maybe_unused]] const bool ffn_bf = c.ffn_bf, ex_bf = c.ex_bf, xb_on = c.xb_on, short_block = c.short_block;
    // a dense FFN (deepseek2's leading layers beside expert layers): gate and up, the activation in place, down into pf_t
    // (added at the next layer's norm)
        const uint32_t F = d->ff, Fl = y.w_gate.ne1;              // rows F apart, the layer's own width Fl (Gemma 4 E2B / E4B)
        // GELU gate (Gemma 3) or SiTU-GLU (Raon-1 mini): act(gate) * up into the gate rows
        const qml_tensor_eltwise_t ew = glu_ew_of(m, T, Fl, d->pf_u, F, d->pf_g, F);
        // down on the bf16 path: SwiGLU writes its rows as bf16 over the first half of each gate row (2 F bf16 values apart),
        // the values the bf16 path made of the fp32 rows (the same bits, no conversion before down; SGLang / vLLM act_and_mul)
        // without batch invariance a GELU gate whose three matmuls run on the bf16 path keeps bf16 rows from gate and up to
        // down (each GEMM's sums rounded by it; GELU and the product in fp32 per value, rounded once; vLLM's GeluAndMul on
        // bf16 rows): no fp32 rows of F values written, read and converted
        const bool glu_bf = !m.batch_invariant && m.ffn_act == 1 && ffn_bf && F % 4 == 0 && pf_dense_takes(d, y.w_down, Fl, T);
        const bool down_bf = (!m.ffn_act || glu_bf) && F % 4 == 0 && pf_dense_takes(d, y.w_down, Fl, T);
        // the post norm left to the next layer's start (pf_post): nothing between reads h (no per-layer embedding, steering
        // or deepstack rows there, no streams)
        const bool post_next = !m.batch_invariant && has(y.ffn_post_norm) && !m.mhc_n && l + 1 < m.n_layer && !has(y.ple_inp_gate) &&
                               !has(d->layers[l + 1].ple_table) && !(l + 1 <= ds_max) && !pend;
        qml_tensor_eltwise_t ewb = ew;
        if (glu_bf)
            ewb.a_type = ewb.b_type = ewb.out_type = QML_TENSOR_T_BF16, ewb.a_rs = ewb.b_rs = ewb.out_rs = 2 * QML_CAST(uint64_t, F);
        const int gu_out = glu_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32;
        if ((r = pf_mm(d, y.w_gate, d->pf_x, E, E, T, d->pf_g, glu_bf ? 2 * F : F, false, ffn_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, gu_out)) != QML_TENSOR_OK ||
            (r = pf_mm(d, y.w_up, d->pf_x, E, E, T, d->pf_u, glu_bf ? 2 * F : F, pf_i8_takes(d, y.w_gate, E, T), ffn_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, gu_out)) != QML_TENSOR_OK ||
            (r = m.ffn_act ? qml_tensor_eltwise(&ewb, d->st)
                           : qml_tensor_swiglu_rows(d->pf_g, d->pf_u, T, Fl, F, nullptr, 0, down_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
            (r = pf_mm(d, y.w_down, d->pf_g, down_bf ? 2 * F : F, Fl, T, d->pf_t, E, false, down_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32)) != QML_TENSOR_OK ||
            (has(y.ffn_post_norm) && !post_next &&
             (r = qml_tensor_rmsnorm(d->pf_t, E, T, E, QML_PTR_CAST(const float *, y.ffn_post_norm.data), m.eps, d->pf_t, E, QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK))
            return pf_fail(d, __LINE__, r);
        if (post_next)
            pf_post = &y;                                   // normed, added and scaled with the next layer's attention norm
        else
            pend = true;
        return QML_TENSOR_OK;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : ffn_moe_pass
//the prefill pass's experts of layer l (qml_runner_ffn_ops; the end of pf_layer as it was)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t ffn_moe_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, K = m.top_k, T = c.T, n_seqs = c.n_seqs, st_rows = c.st_rows;
    [[maybe_unused]] const qml_tensor_seq_pos_t * seqs = c.seqs;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const qml_runner_layer_t *& pf_post = *c.pf_post;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool block_exps = c.block_exps, dmoe = c.dmoe, route_gemm = c.route_gemm, block_moe = c.block_moe;
    [[maybe_unused]] const float * fx = c.fx;
    [[maybe_unused]] const bool ffn_bf = c.ffn_bf, ex_bf = c.ex_bf, xb_on = c.xb_on, short_block = c.short_block;
    const bool lg_fx = xb_on && pf_lg_fixed(d, y, l);           // the router logits from the rows' bf16 copy (pf_xb)
    // without batch invariance BF16 experts of every pass go to the device's block (H200 bf16_k, Qwen3-30B-A3B's shape, ms
    // per layer against the mma.sync block: 2,435 rows 0.83 / 1.15, 4,096 1.20 / 1.81)
    if (short_block)
    {
        // F16 / BF16 experts, a short pass: the router and the weight-major block into pf_t (as a decode step of the rows);
        // without batch invariance the router logits as the long passes' GEMM (route_gemm; B200 Qwen4-35B-A3B, 3,761 rows:
        // route_logits_k 232 us a layer, one prompt 123.6 -> 118.7 ms until the reply)
        if ((r = small_block(d, y, fx, E, T, d->pf_t, E, nullptr, nullptr, nullptr,
                             !m.batch_invariant && route_gemm && y.gate_inp.type == QML_TENSOR_T_F32 && !has(y.gate_inp_b))) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        pend = true;
        return QML_TENSOR_OK;
    }
    if (dmoe && d->pf_bmoe && !m.expert_file && T >= pf_dmoe_block_rows(d, y) && y.gate_inp.type == QML_TENSOR_T_F32 &&
        ((!has(y.exp_probs_b) && m.gating != QML_TENSOR_MOE_SIGMOID) || m.moe_act == 3) &&
        xexp_ok(d, y.gate_exps.type) && xexp_ok(d, y.up_exps.type) && xexp_ok(d, y.down_exps.type))
    {
        // (sigmoid gating with a selection bias: qml_tensor_route takes it since sel_bias; open for the SiTU-GLU experts of
        // Raon-1 mini — the GGUF models with that router, GLM-4.7-Flash, keep the pieces until measured on it)
        // gpt-oss style experts past one piece: router with its bias and gating, then the one-call block with the
        // expert biases and the activation (the used experts' weights expanded once per pass, GEMMs) into pf_t; types the
        // block does not expand to bf16 (IQ3_XXS, IQ4_XS) go to the pieces below
        qml_tensor_route_t ro{};
        ro.x = d->pf_x, ro.x_rs = E, ro.T = T, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = K;
        ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->pf_ids, ro.weights = d->pf_w, ro.logits = d->pf_lg;
        ro.router_b = has(y.gate_inp_b) ? QML_PTR_CAST(const float *, y.gate_inp_b.data) : nullptr, ro.gating = m.gating;
        ro.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
        ro.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
        ro.n_expert_groups = m.n_expert_groups, ro.n_group_used = m.n_group_used;
        if (route_gemm && !has(y.gate_inp_b))
        {
            // router logits as one fp32 GEMM (as the tensor-core block's path below; a router bias stays in the kernel)
            for (uint32_t off = 0; off < T; off += k_pf_route_max)
                if ((r = qml_tensor_gemm_run(d->pf_route, d->pf_x + QML_CAST(size_t, off) * E, E, y.gate_inp.data, d->pf_lg + QML_CAST(size_t, off) * m.n_expert,
                                         m.n_expert, std::min(k_pf_route_max, T - off), d->st)) != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
            ro.logits_ready = 1;
        }
        if ((r = qml_tensor_route(&ro, d->st)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        qml_tensor_moe_ffn_t f{};
        f.gate_type = y.gate_exps.type, f.up_type = y.up_exps.type, f.down_type = y.down_exps.type;
        f.exp_gscale = gscale_of(y);
        f.gate = y.gate_exps.data, f.up = y.up_exps.data, f.down = y.down_exps.data;
        f.gate_nb1 = y.gate_exps.nb1, f.up_nb1 = y.up_exps.nb1, f.down_nb1 = y.down_exps.nb1;
        f.hidden = E, f.width = y.gate_exps.ne1, f.n_expert = m.n_expert, f.in = d->pf_x, f.in_nb2 = QML_CAST(size_t, E) * 4;
        f.ids = d->pf_ids, f.ids_nb1 = QML_CAST(size_t, K) * 4, f.k_used = K, f.n_tokens = T;
        f.wsum = d->pf_w, f.wsum_nb1 = 4, f.wsum_nb2 = QML_CAST(size_t, K) * 4, f.sum = d->pf_t, f.sum_nb1 = QML_CAST(size_t, E) * 4;
        f.gate_b = has(y.gate_exps_b) ? QML_PTR_CAST(const float *, y.gate_exps_b.data) : nullptr;
        f.up_b = has(y.up_exps_b) ? QML_PTR_CAST(const float *, y.up_exps_b.data) : nullptr;
        f.down_b = has(y.down_exps_b) ? QML_PTR_CAST(const float *, y.down_exps_b.data) : nullptr;
        f.act = m.moe_act, f.act_alpha = m.act_alpha, f.act_limit = m.act_limit, f.act_beta = m.act_beta, f.act_value_beta = m.act_value_beta;
        xcache_set_ffn(d, l, f);
        // batch invariance, up to k_pf_qmma_mean rows an expert: the mma.sync block on the experts as stored, where its bits are the
        // one-call block's (else, or without space for its workspace: that block)
        const bool few = m.batch_invariant && T * K <= k_pf_qmma_mean * m.n_expert && d->pf_qmma_same && !f.cache_slot && !f.gate_b && !f.up_b && !f.down_b && !f.act &&
                         !f.exp_gscale && quantized(y.gate_exps) && qml_tensor_moe_mma_supported(f.gate_type, f.up_type, f.down_type, E, f.width) &&
                         (d->pf_qmma || qml_tensor_moe_mma_create(&d->pf_qmma) == QML_TENSOR_OK);
        r = few && d->pf_qmma_same > 0 ? qml_tensor_moe_mma_ffn(d->pf_qmma, &f, d->st) : QML_TENSOR_E_SPACE;
        if (r == QML_TENSOR_E_SPACE || r == QML_TENSOR_E_ARG)
            r = qml_tensor_moe_ffn(d->pf_bmoe, &f, d->st);
        if (r == QML_TENSOR_OK && few && d->pf_qmma_same < 0)
            pf_qmma_check(d, f);
        if (r == QML_TENSOR_OK)
        {
            pend = true;
            return QML_TENSOR_OK;
        }
        if (r != QML_TENSOR_E_SPACE)
            return pf_fail(d, __LINE__, r);
        // GPU memory short for the block's buffers: this layer by the pieces below
        qml_log(QML_LOG_WARN, "dec", "prefill pass of %u rows: the expert block's buffers did not fit in GPU memory, the layer runs "
                "in pieces", T);
    }
    if (dmoe && y.gate_exps.type == QML_TENSOR_T_MXFP8)
    {
        // MXFP8 experts (mx_exps) of a short pass, or past the one-call block's buffers: the decode step's router and
        // expert block on pieces of QML_TENSOR_MV_MAX_S rows (x normed above), h += the block, each row's bits as in a
        // decode step of it
        for (uint32_t off = 0; off < T; off += QML_TENSOR_MV_MAX_S)
            if ((r = mx_block(d, y, d->pf_x + QML_CAST(size_t, off) * E, std::min<uint32_t>(QML_TENSOR_MV_MAX_S, T - off),
                              d->pf_h + QML_CAST(size_t, off) * E)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        pend = false;
        return QML_TENSOR_OK;
    }
    if (dmoe)
    {
        // gpt-oss style experts: the decode step's kernel on pieces of its row limit, router to residual (h += the
        // block), each row's bits as in a decode step of it; past that limit where the grouped int8 matmuls take the
        // layer: the router logits as one fp32 GEMM, calls of k_pf_dmoe_rows rows
        // with batch invariance the logits of such a layer are the router kernel's in every pass (the expert kernel's own router
        // gives other bits), and every piece takes the grouped matmuls
        const bool longer = T > QML_TENSOR_MV_MAX_S && pf_dmoe_long(d, y, T), lg = longer || (m.batch_invariant && pf_dmoe_grouped(d, y));
        const uint32_t piece = longer ? k_pf_dmoe_rows : QML_TENSOR_MV_MAX_S;
        if (lg && !d->pf_route)
        {
            qml_tensor_route_t ro{};
            ro.x = d->pf_x, ro.x_rs = E, ro.T = T, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = K;
            ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->pf_ids, ro.weights = d->pf_w, ro.logits = d->pf_lg;
            if ((r = qml_tensor_route(&ro, d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        }
        for (uint32_t off = 0; lg && d->pf_route && off < T; off += k_pf_route_max)
            if ((r = qml_tensor_gemm_run(d->pf_route, d->pf_x + QML_CAST(size_t, off) * E, E, y.gate_inp.data, d->pf_lg + QML_CAST(size_t, off) * m.n_expert,
                                     m.n_expert, std::min(k_pf_route_max, T - off), d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        for (uint32_t off = 0; off < T; off += piece)
        {
            qml_tensor_moe_dec_t e{};
            e.E = E, e.F = y.gate_exps.ne1, e.n_expert = m.n_expert, e.top_k = m.top_k, e.S = std::min<uint32_t>(piece, T - off);
            e.gating = m.gating, e.norm_topk = m.norm_topk, e.w_scale = m.w_scale, e.router = QML_PTR_CAST(const float *, y.gate_inp.data);
            e.router_b = has(y.gate_inp_b) ? QML_PTR_CAST(const float *, y.gate_inp_b.data) : nullptr;
            e.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
            e.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
            e.n_expert_groups = m.n_expert_groups, e.n_group_used = m.n_group_used;
            e.gate_type = y.gate_exps.type, e.up_type = y.up_exps.type, e.down_type = y.down_exps.type;
            e.exp_gscale = gscale_of(y);
            e.gate = y.gate_exps.data, e.gate_nb1 = y.gate_exps.nb1, e.gate_nb2 = y.gate_exps.nb2;
            e.up = y.up_exps.data, e.up_nb1 = y.up_exps.nb1, e.up_nb2 = y.up_exps.nb2;
            e.down = y.down_exps.data, e.down_nb1 = y.down_exps.nb1, e.down_nb2 = y.down_exps.nb2;
            e.x = d->pf_x + QML_CAST(size_t, off) * E, e.x_rs = E, e.h = d->pf_h + QML_CAST(size_t, off) * E, e.h_rs = E;   // x normed above
            e.ws = d->pf_dmoe_ws, e.ws_bytes = d->pf_dmoe_ws_bytes, e.norm_w = nullptr, e.norm_eps = m.eps;
            e.em_min_s = lg ? 1 : k_pf_em_min_s;
            xcache_set(d, l, e);
            e.gate_b = has(y.gate_exps_b) ? QML_PTR_CAST(const float *, y.gate_exps_b.data) : nullptr;
            e.up_b = has(y.up_exps_b) ? QML_PTR_CAST(const float *, y.up_exps_b.data) : nullptr;
            e.down_b = has(y.down_exps_b) ? QML_PTR_CAST(const float *, y.down_exps_b.data) : nullptr;
            e.act = m.moe_act, e.act_alpha = m.act_alpha, e.act_limit = m.act_limit, e.act_beta = m.act_beta, e.act_value_beta = m.act_value_beta;
            // the expert-major matmuls on the device set's grouped int8 kernel where it has one
            e.i8_group_supported = d->dev->i8_group_supported, e.i8_group_gemm = d->dev->i8_group_gemm;
            e.logits = lg ? d->pf_lg + QML_CAST(size_t, off) * m.n_expert : nullptr;
            e.down_pipe_sms = d->pipe_sms;
            if ((r = qml_tensor_moe_decode(&e, d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        }
        pend = false;
        return QML_TENSOR_OK;
    }
    // experts: router, then the whole block on tensor cores into pf_t (added at the next layer's norm)
    qml_tensor_route_t ro{};
    ro.x = fx, ro.x_rs = E, ro.T = T, ro.E = E, ro.router = QML_PTR_CAST(const float *, y.gate_inp.data), ro.n_expert = m.n_expert, ro.top_k = K;
    ro.norm_topk = m.norm_topk, ro.w_scale = m.w_scale, ro.ids = d->pf_ids, ro.weights = d->pf_w, ro.logits = d->pf_lg;
    ro.gating = m.gating, ro.sel_bias = has(y.exp_probs_b) ? QML_PTR_CAST(const float *, y.exp_probs_b.data) : nullptr;
    ro.exp_scale = has(y.down_exps_s) ? QML_PTR_CAST(const float *, y.down_exps_s.data) : nullptr;
    ro.n_expert_groups = m.n_expert_groups, ro.n_group_used = m.n_group_used;
    if (lg_fx)
    {
        if ((r = lg_fixed(d, d->lg_bf[l], d->pf_xb, T, d->pf_lg)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        ro.logits_ready = 1;
    }
    else if (route_gemm)
    {
        for (uint32_t off = 0; off < T; off += k_pf_route_max)
            if ((r = qml_tensor_gemm_run(d->pf_route, fx + QML_CAST(size_t, off) * E, E, y.gate_inp.data, d->pf_lg + QML_CAST(size_t, off) * m.n_expert, m.n_expert,
                                     std::min(k_pf_route_max, T - off), d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        ro.logits_ready = 1;
    }
    if ((r = qml_tensor_route(&ro, d->st)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    qml_tensor_moe_ffn_t f{};
    f.gate_type = y.gate_exps.type, f.up_type = y.up_exps.type, f.down_type = y.down_exps.type;
    f.exp_gscale = gscale_of(y);
    f.gate = y.gate_exps.data, f.up = y.up_exps.data, f.down = y.down_exps.data;
    f.gate_nb1 = y.gate_exps.nb1, f.up_nb1 = y.up_exps.nb1, f.down_nb1 = y.down_exps.nb1;
    f.hidden = E, f.width = y.gate_exps.ne1, f.n_expert = m.n_expert, f.in = fx, f.in_nb2 = QML_CAST(size_t, E) * 4;
    f.ids = d->pf_ids, f.ids_nb1 = QML_CAST(size_t, K) * 4, f.k_used = K, f.n_tokens = T;
    f.wsum = d->pf_w, f.wsum_nb1 = 4, f.wsum_nb2 = QML_CAST(size_t, K) * 4, f.sum = d->pf_t, f.sum_nb1 = QML_CAST(size_t, E) * 4;
    // batch_invariant 0: the block's GEMM results as bf16 (5,872 rows 1.365 -> 1.214 ms per layer; other bits than the
    // device's expert path, so a prompt's bits follow the pass size)
    f.c_type = m.batch_invariant && !d->dec_fixed ? QML_TENSOR_T_F32 : QML_TENSOR_T_BF16;
    // compute capability 9.x, batch_invariant 0, BF16 experts: the device's long-pass flow (bf16 GEMM results, chunks of 128
    // rows; H200 Qwen4's shape, us per layer one-call / device at 4,608 / 7,264 / 8,192 rows: 861 / 858, 1,265 / 993,
    // 1,397 / 1,154; Qwen3-30B-A3B's: 976 / 858, 1,248 / 1,197, 1,352 / 1,331), the one-call
    // block where its workspace does not fit
    // compute capability 10.x: the sm100 kind's long-pass flow for BF16 experts (gate.up with the token rows gathered in it
    // and SwiGLU in its epilogue, tcgen05; B200 Qwen4, 7,276 tokens: gather + gate.up + SwiGLU 454 -> 284 us a layer),
    // which takes hidden sizes of 256 and widths of 128
    const bool bf_exps = y.gate_exps.type == QML_TENSOR_T_BF16 && y.up_exps.type == QML_TENSOR_T_BF16 && y.down_exps.type == QML_TENSOR_T_BF16;
    // (dec_fixed: every pass; a row's sums there do not depend on the rows of its chunk)
    const bool long_dev = (!m.batch_invariant || d->dec_fixed) && bf_exps && d->pf_moe && d->dev && d->dev->moe_ffn &&
                          ((is_cc9() && d->dev->moe_supported &&
                            d->dev->moe_supported(y.gate_exps.type, y.up_exps.type, y.down_exps.type, E, y.gate_exps.ne1, QML_DEVICE_QUANT_BF16)) ||
                           (is_cc10() && E % 256 == 0 && y.gate_exps.ne1 % 128 == 0 && !has(y.gate_exps_b) && !m.moe_act));
    // compute capability 10.x, the one-call block: the same bf16 copy (its gather copies the rows: half the bytes, no conversion)
    const bool xb_block = !long_dev && block_moe && xb_on && is_cc10() && !m.batch_invariant;
    if ((long_dev && xb_on && ex_bf) || xb_block)
        f.in = QML_PTR_CAST(const float *, d->pf_xb), f.in_nb2 = QML_CAST(size_t, E) * 2, f.in_type = QML_TENSOR_T_BF16;   // the bf16 copy above
    r = block_moe && !long_dev ? qml_tensor_moe_ffn(d->pf_bmoe, &f, d->st) : d->dev->moe_ffn(d->pf_moe, &f, QML_DEVICE_QUANT_BF16, d->st);
    f.in = fx, f.in_nb2 = QML_CAST(size_t, E) * 4, f.in_type = QML_TENSOR_T_F32;   // the other paths below read the fp32 rows
    if (r == QML_TENSOR_E_SPACE && long_dev && block_moe)
        r = qml_tensor_moe_ffn(d->pf_bmoe, &f, d->st);
    if (r == QML_TENSOR_E_SPACE && ((block_moe && !block_exps) || (d->dec_fixed && long_dev)))
    {
        // GPU memory short for the block's buffers: the device's expert path (the same bits with batch_invariant 1)
        // in pieces of k_pf_moe_piece rows, as its workspace grows with the rows of a call
        qml_log(QML_LOG_WARN, "dec", "prefill pass of %u rows: the expert block's buffers did not fit in GPU memory, the device's "
                "expert path takes the layer in pieces of %u rows", T, k_pf_moe_piece);
        r = QML_TENSOR_OK;
        if (long_dev && xb_on && ex_bf)                         // (the rows' bf16 copy: fx may not be written)
            f.in = QML_PTR_CAST(const float *, d->pf_xb), f.in_nb2 = QML_CAST(size_t, E) * 2, f.in_type = QML_TENSOR_T_BF16;
        for (uint32_t off = 0; off < T && r == QML_TENSOR_OK; off += k_pf_moe_piece)
        {
            qml_tensor_moe_ffn_t p = f;
            p.n_tokens = std::min(k_pf_moe_piece, T - off);
            p.in = QML_CAST(const float *, QML_CAST(const void *, QML_PTR_CAST(const char *, f.in) + QML_CAST(size_t, off) * f.in_nb2));
            p.ids = QML_CAST(const int32_t *, QML_CAST(const void *, QML_PTR_CAST(const char *, f.ids) + QML_CAST(size_t, off) * f.ids_nb1));
            p.wsum = QML_CAST(const float *, QML_CAST(const void *, QML_PTR_CAST(const char *, f.wsum) + QML_CAST(size_t, off) * f.wsum_nb2));
            p.sum = QML_CAST(float *, QML_CAST(void *, QML_PTR_CAST(char *, f.sum) + QML_CAST(size_t, off) * f.sum_nb1));
            r = d->dev->moe_ffn(d->pf_moe, &p, QML_DEVICE_QUANT_BF16, d->st);
        }
    }
    if (r != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    pend = true;
    return QML_TENSOR_OK;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mix_mhc_route_pass
//the prefill pass's residual: the site before closed, the n-gram embedding, the attention site's selector (qml_runner_mix_ops; pf_layer / pf_record as they were)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_mhc_route_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, T = c.T, n_seqs = c.n_seqs;
    [[maybe_unused]] const int32_t * tok = c.tok;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const std::function<qml_tensor_status_t(uint32_t)> & close_site = c.close_site;
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool x_by_site = c.x_by_site, xb_on = c.xb_on, fx_h = c.fx_h, dmoe = c.dmoe;
    [[maybe_unused]] bool & xb_by_site = *c.xb_by_site;
        if (l > m.layer_first && l != m.n_layer && (r = close_site(l - 1)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        // per-layer embedding of kind QML_TENSOR_PLE_NGRAM: added to every stream before the attention site
        if (has(y.ple_table) &&
            (r = ple_ngram(d, y, d->pf_mb, tok, rseq.data(), n_seqs, nullptr, 0, T, [&](const qml_runner_w_t & w, const float * x, uint32_t K, float * out, uint32_t out_rs) {
                 return pf_mm(d, w, x, K, K, T, out, out_rs);
             })) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        site = mhc_of(d, &y.mhc_attn, d->pf_mb, d->pf_h, T);
        site.h_bf = x_by_site && site.kind == QML_TENSOR_MHC_GATED ? QML_PTR_CAST(void *, d->pf_x) : nullptr;
        // a gated read writes the same mean into h and a: when nothing changes h before the site's mix (no residual
        // pending, no output scale of the layer before, no deepstack rows) a is h itself, no second copy written and read
        // (the same bits; B200 Qwen4 4,096 rows: 8 KB a row less of mhc_up_k's 20 KB); on cc 10 the mix adds the branch
        // output alone and h is not written when the branch reads h_bf (mhc_branch_only)
        if (site.kind == QML_TENSOR_MHC_GATED && (!m.batch_invariant || d->dec_fixed) && !pend && !(l && has(d->layers[l - 1].out_scale)) && !(l && l <= ds_max))
            mhc_branch_only(site, x_by_site && !d->tap_out);        // (the taps read h)
        if ((r = pf_route(d, &site)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mix_plain_route_pass
//the prefill pass's residual: the layer before's per-layer embedding (one stream) (qml_runner_mix_ops; pf_layer / pf_record as they were)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_plain_route_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, T = c.T, n_seqs = c.n_seqs;
    [[maybe_unused]] const int32_t * tok = c.tok;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const std::function<qml_tensor_status_t(uint32_t)> & close_site = c.close_site;
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool x_by_site = c.x_by_site, xb_on = c.xb_on, fx_h = c.fx_h, dmoe = c.dmoe;
    [[maybe_unused]] bool & xb_by_site = *c.xb_by_site;
    if (l && has(d->layers[l - 1].ple_inp_gate) && (r = pf_ple(d, d->layers[l - 1], l - 1, T, pend)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mix_mhc_mix_pass
//the prefill pass's residual: the attention output in, the FFN site's selector (qml_runner_mix_ops; pf_layer / pf_record as they were)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_mhc_mix_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, T = c.T, n_seqs = c.n_seqs;
    [[maybe_unused]] const int32_t * tok = c.tok;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const std::function<qml_tensor_status_t(uint32_t)> & close_site = c.close_site;
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool x_by_site = c.x_by_site, xb_on = c.xb_on, fx_h = c.fx_h, dmoe = c.dmoe;
    [[maybe_unused]] bool & xb_by_site = *c.xb_by_site;
        // the attention output (pf_t) into pf_h and back into the streams, then the FFN site's selector
        const bool madd = site.kind == QML_TENSOR_MHC_GATED;    // as close_site: the mix adds pf_t
        site.add_a = madd ? d->pf_t : nullptr;
        const qml_tensor_mhc_t mix = site;
        site = mhc_of(d, &y.mhc_ffn, d->pf_mb, d->pf_h, T);
        xb_by_site = xb_on && !has(y.ffn_norm) && site.kind == QML_TENSOR_MHC_GATED;
        site.h_bf = xb_by_site ? d->pf_xb : nullptr;
        // a is h itself (as the attention site's) when the FFN reads h and nothing adds to it before close_site's mix: the
        // shared output left to the mix (sh_pend), the experts' sum into pf_t (not the decode expert kernel's pieces, dmoe)
        if (fx_h && !dmoe && (!m.batch_invariant || d->dec_fixed) && site.kind == QML_TENSOR_MHC_GATED)
            mhc_branch_only(site, false);
        // the device kind's mix and read in one pass (pf_route's conditions), else the mix, then the read
        if (madd && !d->m.batch_invariant && d->dev && d->dev->mhc_mix_route && d->dev->mhc_supported && d->dev->mhc_supported(&site))
        {
            if ((r = d->dev->mhc_mix_route(&mix, &site, d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        }
        else if ((!madd && (r = ew_add(d->pf_h, E, d->pf_t, E, T, E, d->st)) != QML_TENSOR_OK) || (r = qml_tensor_mhc_mix(&mix, d->st)) != QML_TENSOR_OK ||
                 (r = pf_route(d, &site)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mix_mhc_final_pass
//the prefill pass's residual: the last layer closed, the final read (qml_runner_mix_ops; pf_layer / pf_record as they were)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_mhc_final_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, T = c.T, n_seqs = c.n_seqs;
    [[maybe_unused]] const int32_t * tok = c.tok;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const std::function<qml_tensor_status_t(uint32_t)> & close_site = c.close_site;
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool x_by_site = c.x_by_site, xb_on = c.xb_on, fx_h = c.fx_h, dmoe = c.dmoe;
    [[maybe_unused]] bool & xb_by_site = *c.xb_by_site;
    // the last layer closed; the mean of the streams is the hidden state
    if ((r = close_site(m.n_layer - 1)) != QML_TENSOR_OK ||
        (r = m.mhc_rank ? mhc_final(d, d->pf_mb, d->pf_h, T, m.mhc_out.norm, m.mhc_out.down, m.mhc_out.up) : qml_tensor_mhc_route(&site, d->st)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : mix_plain_final_pass
//the prefill pass's residual: the last layer's per-layer embedding (one stream) (qml_runner_mix_ops; pf_layer / pf_record as they were)
//  in: c — the pass's state (pass_t); l — layer
// out: kernel status (pf_fail at a failure)
//------------------------------------------------------------
qml_tensor_status_t mix_plain_final_pass(pass_t & c, uint32_t l)
{
    qml_runner * d = c.d;
    [[maybe_unused]] const qml_runner_model_t & m = d->m;
    [[maybe_unused]] const uint32_t E = m.n_embd, T = c.T, n_seqs = c.n_seqs;
    [[maybe_unused]] const int32_t * tok = c.tok;
    [[maybe_unused]] std::vector<qml_tensor_seq_t> & rseq = c.rseq;
    qml_tensor_status_t & r = c.r;
    [[maybe_unused]] const qml_runner_layer_t & y = d->layers[l];
    [[maybe_unused]] qml_tensor_mhc_t & site = *c.site;
    [[maybe_unused]] const std::function<qml_tensor_status_t(uint32_t)> & close_site = c.close_site;
    [[maybe_unused]] bool & pend = *c.pend;
    [[maybe_unused]] const uint32_t ds_max = c.ds_max;
    [[maybe_unused]] const bool x_by_site = c.x_by_site, xb_on = c.xb_on, fx_h = c.fx_h, dmoe = c.dmoe;
    [[maybe_unused]] bool & xb_by_site = *c.xb_by_site;
    if (has(d->layers[m.n_layer - 1].ple_inp_gate) && (r = pf_ple(d, d->layers[m.n_layer - 1], m.n_layer - 1, T, pend)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : pf_record
//every kernel of a prefill pass on d->st: embedding, per layer the norm, Q / K / V, head norms, RoPE and KV writes,
//attention, output projection, residual add with the FFN norm, router, experts; then the final norm of each sequence's
//last row and the logits
//  in: d; T — rows; seqs, n_seqs (attention table); last, n_last — the last rows whose logits are wanted; want_logits — 0: the
//      KV rows only; rows, n_rows — input rows replacing token rows (checked by the caller), or NULL / 0; hidden — 1: every
//      row's final norm into pf_x (qml_runner_prefill_out copies the wanted ones); full — full-attention sequences on the plan
//      without a causal mask (not in seqs)
// out: QML_TENSOR_OK or the first failing kernel's status
//------------------------------------------------------------
qml_tensor_status_t pf_record(qml_runner * d, uint32_t T, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, const uint32_t * last, uint32_t n_last,
                          bool want_logits, const qml_runner_rows_t * rows, uint32_t n_rows, bool hidden, const std::vector<qml_tensor_seq_pos_t> & full,
                          const std::vector<qml_tensor_seq_pos_t> * causal = nullptr)
{
    const qml_runner_model_t & m = d->m;
    const uint32_t E = m.n_embd;
    const int32_t * tok = QML_CAST(const int32_t *, QML_CAST(const void *, d->pf_in)), * rope = tok + T;
    const int32_t * hw = nullptr;                               // image rows' h / w positions (interleaved M-RoPE): the pass table's
    for (uint32_t i = 0; i < n_rows; i++)                       //   third part, every row of the pass
        hw = rows[i].pos_hw ? tok + 4 * T : hw;
    // recurrent and n-gram layers: the sequences with their state rows (the half each slot's state is in, rs_half; written in
    // place), the delta net's chunk kernels with the same rows
    std::vector<qml_tensor_seq_t> rseq(n_seqs);
    std::vector<qml_tensor_seq_pos_t> gseq(seqs, seqs + n_seqs);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        gseq[s].slot += m.rs_half && seqs[s].slot < m.n_slots ? m.rs_half[seqs[s].slot] * m.n_slots : 0u;
        rseq[s] = { seqs[s].tok_offset, seqs[s].n_tokens, gseq[s].slot };
    }
    const uint32_t st_rows = rs_parts(m) * m.n_slots;
    qml_tensor_status_t r;
    if (m.kv_dtype == QML_DTYPE_I8 && (r = pf_kvf_set(d, seqs, n_seqs, full, causal)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    qml_tensor_embed_t em{};
    em.table_type = m.tok_embd.type, em.table = m.tok_embd.data, em.nb1 = m.tok_embd.nb1, em.n_vocab = m.tok_embd.ne1, em.E = E, em.n = T, em.ids = tok;
    em.scale = m.embd_scale > 0.0f ? m.embd_scale : 1.0f, em.out = d->pf_h;
    if ((r = m.layer_first ? hand_copy(d, m.wide_n ? d->pw.s : m.mhc_n ? d->pf_mb.x : d->pf_h, T, d->hc_bf) : qml_tensor_embed_rows(&em, d->st)) != QML_TENSOR_OK)   // --gpus: rows (wide: streams) of the GPU before
        return pf_fail(d, __LINE__, r);
    // given input rows over their token rows (VLA image rows); their deepstack parts (Qwen3-VL) to pf_ds, part k of
    // a block at ds_at[block] + (k - 1) rows E (added after layer k - 1, below)
    std::vector<size_t> ds_at(n_rows, 0);
    uint32_t ds_max = 0;
    for (uint32_t i = 0, at = 0; i < n_rows; i++)
    {
        const uint32_t nd = rows[i].n_deepstack, w = (1 + nd) * E;
        if (cudaMemcpy2DAsync(d->pf_h + QML_CAST(size_t, rows[i].row) * E, QML_CAST(size_t, E) * 4, rows[i].data, QML_CAST(size_t, w) * 4, QML_CAST(size_t, E) * 4, rows[i].n,
                              cudaMemcpyHostToDevice, d->st) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        ds_at[i] = at, ds_max = std::max(ds_max, nd);
        for (uint32_t k = 0; k < nd; k++)
            if (cudaMemcpy2DAsync(d->pf_ds + at + QML_CAST(size_t, k) * rows[i].n * E, QML_CAST(size_t, E) * 4, rows[i].data + QML_CAST(size_t, 1 + k) * E, QML_CAST(size_t, w) * 4,
                                  QML_CAST(size_t, E) * 4, rows[i].n, cudaMemcpyHostToDevice, d->st) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
        at += QML_CAST(uint32_t, QML_CAST(size_t, nd) * rows[i].n * E);
    }
    // per-layer embeddings (Gemma 4 E2B / E4B): the pass's per-layer inputs from the token rows and the scaled embedding rows,
    // after the given rows are in (llama.cpp project_per_layer_inputs of the input rows)
    if (m.n_embd_per_layer && ((r = ple_rows(d, tok, T, d->pf_ple_e)) != QML_TENSOR_OK ||
                               (r = pf_mm(d, m.ple_model_proj, d->pf_h, E, E, T, d->pf_ple, m.n_layer * m.n_embd_per_layer)) != QML_TENSOR_OK ||
                               (r = ple_mix(d, d->pf_ple, d->pf_ple_e, T)) != QML_TENSOR_OK))
        return pf_fail(d, __LINE__, r);
    // long passes (pf_long): which kernels take this pass
    std::vector<qml_tensor_seq_pos_t> short_seqs, short_c, long_seqs, long_c;
    const std::vector<qml_tensor_seq_pos_t> low = idx_low(m, seqs, n_seqs);
    pf_attn_split(d, low.data(), low.size(), rows, n_rows, short_seqs, long_seqs);
    if (causal)
        pf_attn_split(d, causal->data(), causal->size(), rows, n_rows, short_c, long_c);
    const bool sdpa_long = d->pf_sdpa && !long_seqs.empty(), sdpa_long_c = d->pf_sdpa && !long_c.empty();
    const bool block_exps = is_block_exps(d), dmoe = pf_dec_moe(d);
    // router logits as one fp32 GEMM: every pass without batch invariance (pf_long; 435 rows
    // 42.7 -> 15.8 us per layer, H200 Qwen3-30B-A3B; there on TF32: qml_tensor_gemm_plan_by_rows)
    const bool route_gemm = d->pf_route, block_moe = d->pf_bmoe && (T >= k_pf_block_rows || block_exps);
    bool pend = false;                                          // pf_t holds a residual not yet added to pf_h
    // batch_invariant 0: a dense layer's FFN output in pf_t before its post norm (Gemma 3 / 4): the norm, the add and the layer's
    // output scale run with the next layer's attention norm in one launch (qml_tensor_post_add_rmsnorm)
    const qml_runner_layer_t * pf_post = nullptr;
    bool sh_pend = false;                                       // pf_sh (the shared expert's output) likewise: added by the site's mix
    // multi-stream residual (as the decode step's): close_site ends layer k after its FFN — the FFN output (pf_t) into pf_h,
    // the streams mixed, the layer's per-layer embedding from the mean of the streams into every stream
    qml_tensor_mhc_t site{};
    auto close_site = [&](uint32_t k) {
        const qml_runner_layer_t & z = d->layers[k];
        // a gated site's mix adds the FFN output itself (add_a: h + pf_t rounded as the add before it was, one pass over the
        // rows less; H200 Qwen4: 80 us a layer of a 3,632-row pass)
        const bool madd = pend && site.kind == QML_TENSOR_MHC_GATED;
        qml_tensor_status_t q = pend && !madd ? ew_add(d->pf_h, E, d->pf_t, E, T, E, d->st) : QML_TENSOR_OK;
        site.add_a = madd ? d->pf_t : nullptr;
        if (sh_pend)                                            // h + shared output + FFN output, the adds in that order
            site.add_a = d->pf_sh, site.add_b = madd ? d->pf_t : nullptr;
        pend = sh_pend = false;
        if (q == QML_TENSOR_OK)
            q = qml_tensor_mhc_mix(&site, d->st);
        site = mhc_of<decltype(z.mhc_ffn)>(d, nullptr, d->pf_mb, d->pf_h, T);
        if (q == QML_TENSOR_OK && has(z.ple_inp_gate) && (q = qml_tensor_mhc_route(&site, d->st)) == QML_TENSOR_OK &&
            (q = pf_ple(d, z, k, T, pend)) == QML_TENSOR_OK)
            q = qml_tensor_mhc_mix(&site, d->st);
        return q;
    };
    if (m.mhc_n && !m.layer_first && (r = mhc_start(d, d->pf_mb, d->pf_h, T)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    // one layer of the pass (the stack's, or the MTP layer after it: its site before it is not closed again)
    pass_t pc{ d, T, n_seqs, st_rows, seqs, causal, full, rseq, gseq, short_seqs, short_c, long_seqs, long_c, sdpa_long, sdpa_long_c, tok, rope, r, hw };
    pc.pend = &pend, pc.pf_post = &pf_post, pc.ds_max = ds_max, pc.site = &site, pc.close_site = close_site;
    pc.block_exps = block_exps, pc.dmoe = dmoe, pc.route_gemm = route_gemm, pc.block_moe = block_moe;
    auto pf_layer = [&](uint32_t l) -> qml_tensor_status_t
    {
        const qml_runner_layer_t & y = d->layers[l];
        if (y.mix_kind == QML_RUNNER_MIX_WIDE)                      // Mistral 5: the whole block (wide_block_pass)
            return wide_block_pass(pc, l);
        // the attention norm where Q, K and V all run on the bf16 path writes its rows as bf16 into pf_x (the values that path
        // made of the fp32 rows for each of the three: no conversion per matmul); nothing else reads pf_x before the FFN norm
        // (a gated delta net with one decay per head: its four projections, when all four run on the bf16 path)
        const bool x_bf = y.rec ? !m.rec.decay_rank && pf_dense_takes(d, y.ssm_qkv, E, T) && pf_dense_takes(d, y.ssm_z, E, T) &&
                                      pf_dense_takes(d, y.ssm_alpha, E, T) && pf_dense_takes(d, y.ssm_beta, E, T)
                                : !m.mla_lat && pf_dense_takes(d, y.wq, E, T) && (!has(y.wk) || pf_dense_takes(d, y.wk, E, T)) &&
                                      (!has(y.wv) || pf_dense_takes(d, y.wv, E, T));
        // a gated site without the layer's norm: its read writes those bf16 rows itself (h_bf; nothing changes h before the norm:
        // no output scale of the layer before, no deepstack rows)
        const bool x_by_site = m.mhc_n && x_bf && !has(y.attn_norm) && !(l && has(d->layers[l - 1].out_scale)) && !(l && l <= ds_max);
        // the site before closed, the attention site (qml_runner_mix_ops; one stream: the layer before's per-layer embedding)
        pc.x_by_site = x_by_site;
        if ((r = qml_runner_mix_ops(y.mix_kind)->route(nullptr, &pc, l)) != QML_TENSOR_OK)
            return r;
        // the layer before's FFN output (pf_post): its post norm, the add, its output scale and this layer's attention norm
        bool x_done = false;
        if (pf_post)
        {
            const qml_runner_layer_t & py = *pf_post;
            pf_post = nullptr;
            x_done = has(y.attn_norm);
            if ((r = qml_tensor_post_add_rmsnorm(d->pf_t, E, QML_PTR_CAST(const float *, py.ffn_post_norm.data), d->pf_h, E,
                                             has(py.out_scale) ? QML_PTR_CAST(const float *, py.out_scale.data) : nullptr, T, E,
                                             x_done ? QML_PTR_CAST(const float *, y.attn_norm.data) : nullptr, m.eps, x_done ? QML_PTR_CAST(void *, d->pf_x) : nullptr,
                                             E, x_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        }
        else if (l && has(d->layers[l - 1].out_scale) && (r = pf_out_scale(d, d->layers[l - 1], T, pend)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        // deepstack (Qwen3-VL): part l of the image rows to the output of layer l - 1 (llama.cpp qwen3vlmoe, HF)
        for (uint32_t i = 0; l && l <= ds_max && i < n_rows; i++)
            if (rows[i].n_deepstack >= l &&
                (r = ew_add(d->pf_h + QML_CAST(size_t, rows[i].row) * E, E, d->pf_ds + ds_at[i] + QML_CAST(size_t, l - 1) * rows[i].n * E, E, rows[i].n, E, d->st)) !=
                    QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        // the residual of the previous layer's FFN (none before layer 0 or after the decode expert kernel), the attention norm
        // (x_bf above; written by the site's read already: x_by_site)
        // the attention output's post norm with the add and the FFN norm in one launch (batch_invariant 0, Gemma 3 / 4)
        const bool post_ffn_norm = !m.batch_invariant && !m.mhc_n && !y.rec && !m.mla_lat && !m.ergo && !m.mamba_p && has(y.attn_post_norm) && has(y.ffn_norm);
        if (!x_done && !(x_by_site && site.kind == QML_TENSOR_MHC_GATED) &&
            (r = add_norm(d, d->pf_h, pend ? d->pf_t : nullptr, T, y.attn_norm, d->pf_x, x_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        // the layer's input (pf_h now holds it: the layer before's FFN output is added) to the taps (qml_runner_set_taps)
        for (size_t k = 0; d->tap_out && k < d->tap_layers.size(); k++)
            if (d->tap_layers[k] == l &&
                cudaMemcpy2DAsync(d->tap_out + k * E, d->tap_layers.size() * E * 4, d->pf_h, QML_CAST(size_t, E) * 4, QML_CAST(size_t, E) * 4, T,
                                  cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
                return pf_fail(d, __LINE__, QML_TENSOR_E_CUDA);
        // the layer's attention by its kind (qml_runner_attn_ops)
        pc.x_bf = x_bf, pc.post_ffn_norm = post_ffn_norm;
        if ((r = qml_runner_attn_ops(y.attn_kind)->pass(pc, l)) != QML_TENSOR_OK)
            return r;
        // a dense FFN whose gate and up both run on the bf16 path: the norm writes its rows as bf16 into pf_x, as the attention
        // norm above (the values the dense path made of the fp32 rows for each matmul: the same bits, no conversion per matmul;
        // SGLang / vLLM RMSNorm writes the GEMM's bf16 operand the same way)
        const bool ffn_bf = !has(y.gate_exps) && !has(y.ffn_pre_norm_2) && !(m.shared_expert && has(y.sh_up)) && !m.ergo && !m.mamba_p &&
                            pf_dense_takes(d, y.w_gate, E, T) && pf_dense_takes(d, y.w_up, E, T);
        // the normed rows also as bf16, once (pf_xb), when the shared expert's gate and up run on the bf16 path or the experts on
        // the device's long-pass flow (long_dev below, which then reads them: in_type); the router keeps the fp32 rows. The values
        // each of them made of the fp32 rows: the same bits. A gated site without the FFN norm writes them in its read (h_bf)
        const bool sh_bf = m.shared_expert && has(y.sh_up) && pf_dense_takes(d, y.sh_gate, E, T) && pf_dense_takes(d, y.sh_up, E, T);
        // (sm90_moe_ffn reads bf16 rows only from 64 rows an expert on average, with its shape rule: shorter passes were refused)
        const bool ex_bf = (!m.batch_invariant || d->dec_fixed) && ((is_cc9() && QML_CAST(uint64_t, T) * m.top_k >= 64ull * m.n_expert && E % 256 == 0 && y.gate_exps.ne1 % 128 == 0) || is_cc10()) &&
                           has(y.gate_exps) && y.gate_exps.type == QML_TENSOR_T_BF16 && y.up_exps.type == QML_TENSOR_T_BF16 &&
                           y.down_exps.type == QML_TENSOR_T_BF16 && (d->dec_fixed || T > (d->sm_mma ? small_rows_of(m) : k_pf_small_rows));
        const bool xb_on = d->pf_xb && (sh_bf || ex_bf || pf_lg_fixed(d, y, l));
        // the experts' short-pass block below; the FFN's input rows (fx): without the FFN norm (a multi-stream site) h itself when
        // the experts write their sum into pf_t (the short-pass block, or the block after the router at the end: not the decode
        // expert kernel's pieces, dmoe) and nothing else changes h until they have read it (the shared expert's add left to the
        // site's mix as sh_pend below, no steering): no fp32 copy of h into pf_x (H200 Qwen4, 8,162 rows: 32 us a layer)
        const bool short_block = !d->dec_fixed && has(y.gate_exps) && !has(y.ffn_pre_norm_2) && d->small && T <= (d->sm_mma ? small_rows_of(m) : k_pf_small_rows) &&
                                 (m.batch_invariant || !d->sm_mma || block_exps);
        const bool fx_h = m.mhc_n && !has(y.ffn_norm) && !ffn_bf && has(y.gate_exps) && !has(y.ffn_pre_norm_2) && (short_block || !dmoe) && !(l < d->steer_rows.size() && d->steer_rows[l]) &&
                          (!(m.shared_expert && has(y.sh_up)) ||
                           ((!m.batch_invariant || d->dec_fixed) && m.mhc_rank && site.kind == QML_TENSOR_MHC_GATED && !has(y.steer)));
        bool xb_by_site = false;
        // the attention output into the residual, the FFN site (qml_runner_mix_ops)
        pc.xb_on = xb_on, pc.fx_h = fx_h, pc.xb_by_site = &xb_by_site;
        if ((r = qml_runner_mix_ops(y.mix_kind)->mix(nullptr, &pc, l)) != QML_TENSOR_OK)
            return r;
        const float * fx = fx_h ? d->pf_h : d->pf_x;
        if (!fx_h &&
            (r = post_ffn_norm ? qml_tensor_post_add_rmsnorm(d->pf_t, E, QML_PTR_CAST(const float *, y.attn_post_norm.data), d->pf_h, E, nullptr, T, E,
                                                         QML_PTR_CAST(const float *, y.ffn_norm.data), m.eps, d->pf_x, E,
                                                         ffn_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, d->st)
                               : add_norm(d, d->pf_h, m.mhc_n ? nullptr : d->pf_t, T, y.ffn_norm, d->pf_x, ffn_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        if (xb_on && !xb_by_site && (r = qml_tensor_dequant_bf16(QML_TENSOR_T_F32, fx, QML_CAST(size_t, E) * 4, T, E, d->pf_xb, d->st)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        if (y.ffn_kind == QML_RUNNER_FFN_ERGO || y.ffn_kind == QML_RUNNER_FFN_RELU2_MOE)   // Amazon Ergo, Nemotron-H: the layer's end
        {
            pc.pend = &pend, pc.pf_post = &pf_post, pc.ds_max = ds_max, pc.fx = fx, pc.ffn_bf = ffn_bf, pc.ex_bf = ex_bf, pc.xb_on = xb_on, pc.short_block = short_block;
            return qml_runner_ffn_ops(y.ffn_kind)->pass(pc, l);
        }
        if (m.shared_expert && has(y.sh_up))
        {
            // shared expert (model spec exec.shared_expert) from the normed rows, added to h now: every expert path below
            // reads pf_x and adds to h or pf_t
            const uint32_t F = y.sh_gate.ne1;
            const qml_tensor_eltwise_t sew = glu_ew_of(m, T, F, d->pf_u, F, d->pf_g, F);
            // down on the bf16 path: SwiGLU writes its rows as bf16 over the first half of each gate row (as the dense FFN's down_bf)
            const bool sd_bf = m.ffn_act != 2 && F % 4 == 0 && pf_dense_takes(d, y.sh_down, F, T);
            const float * sx = xb_on && sh_bf ? QML_PTR_CAST(const float *, d->pf_xb) : fx;
            const int st_x = xb_on && sh_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32;
            if ((r = pf_mm(d, y.sh_gate, sx, E, E, T, d->pf_g, F, false, st_x)) != QML_TENSOR_OK ||
                (r = pf_mm(d, y.sh_up, sx, E, E, T, d->pf_u, F, pf_i8_takes(d, y.sh_gate, E, T), st_x)) != QML_TENSOR_OK ||
                (r = m.ffn_act == 2 ? qml_tensor_eltwise(&sew, d->st)
                                    : qml_tensor_swiglu_rows(d->pf_g, d->pf_u, T, F, F, nullptr, 0, sd_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, d->st)) != QML_TENSOR_OK ||
                (r = pf_mm(d, y.sh_down, d->pf_g, sd_bf ? 2 * F : F, F, T, d->pf_sh, E, false, sd_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
            for (uint32_t off = 0; m.shared_expert == 2 && off < T; off += k_pf_route_max)   // the gate: one value per row
                if ((r = qml_tensor_gemm_run(d->pf_shg, fx + QML_CAST(size_t, off) * E, E, y.sh_gate_inp.data, d->pf_shs + off, 1,
                                         std::min(k_pf_route_max, T - off), d->st)) != QML_TENSOR_OK)
                    return pf_fail(d, __LINE__, r);
            // without batch invariance a gated site's closing mix adds the shared output (close_site; as the decode step's
            // add_b): one pass over the rows less
            sh_pend = (!m.batch_invariant || d->dec_fixed) && m.mhc_rank && site.kind == QML_TENSOR_MHC_GATED && !has(y.steer) && !has(y.ffn_pre_norm_2);
            if ((m.shared_expert == 2 && (r = sh_scale(d->pf_sh, E, d->pf_shs, T, E, d->st)) != QML_TENSOR_OK) ||
                (!sh_pend && (r = ew_add(d->pf_h, E, d->pf_sh, E, T, E, d->st)) != QML_TENSOR_OK))
                return pf_fail(d, __LINE__, r);
        }
        if ((r = steer_add(d, l, d->pf_h, E, T, nullptr)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        // the layer's FFN by its kind (qml_runner_ffn_ops): the layer's end
        pc.pend = &pend, pc.pf_post = &pf_post, pc.ds_max = ds_max, pc.fx = fx, pc.ffn_bf = ffn_bf, pc.ex_bf = ex_bf, pc.xb_on = xb_on, pc.short_block = short_block;
        return qml_runner_ffn_ops(y.ffn_kind)->pass(pc, l);
    };
    for (uint32_t l = m.layer_first; l < end_of(m); l++)
        if ((r = pf_layer(l)) != QML_TENSOR_OK)
            return r;
    if (end_of(m) < m.n_layer)
    {
        // a GPU before the last: the pending FFN output added (the post norm of the layer before with it), pf_h whole for the next;
        // multi-stream residual: the last layer's site closed, the streams for the next
        if (m.mhc_n)
            return (r = close_site(end_of(m) - 1)) != QML_TENSOR_OK ? pf_fail(d, __LINE__, r) : r;
        if (pf_post)
        {
            const qml_runner_layer_t & py = *pf_post;
            r = qml_tensor_post_add_rmsnorm(d->pf_t, E, QML_PTR_CAST(const float *, py.ffn_post_norm.data), d->pf_h, E,
                                        has(py.out_scale) ? QML_PTR_CAST(const float *, py.out_scale.data) : nullptr, T, E, nullptr, m.eps, nullptr, E,
                                        QML_TENSOR_T_F32, d->st);
        }
        else if (pend)
            r = ew_add(d->pf_h, E, d->pf_t, E, T, E, d->st);
        return r;
    }
    if ((r = qml_runner_mix_ops(d->layers[m.n_layer - 1].mix_kind)->final(nullptr, &pc, m.n_layer - 1)) != QML_TENSOR_OK)   // (qml_runner_mix_ops)
        return r;
    if (has(d->layers[m.n_layer - 1].out_scale) && (r = pf_out_scale(d, d->layers[m.n_layer - 1], T, pend)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    if (hidden)
    {
        // hidden rows wanted (OpenVLA-OFT): the last residual and the final norm of every row into pf_x; the residual is
        // then in pf_h, so the logits below do not add it again
        if ((r = add_norm(d, d->pf_h, pend ? d->pf_t : nullptr, T, m.out_norm, d->pf_x, QML_TENSOR_T_F32)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        pend = false;
    }
    // MTP layer (m.mtp_layers): its KV rows of the pass from the stack's last streams of each row and the row's next token (the
    // pass's own; a sequence's last row takes its own token, the next token is not known yet), the layer run for its KV
    auto mtp_rows = [&]() -> qml_tensor_status_t {
        if (!m.mtp_layers || n_rows || !full.empty() || causal)
            return QML_TENSOR_OK;
        if (d->mtp_pf_cap < T)
        {
            cudaFree(d->mtp_pf);
            d->mtp_pf = nullptr, d->mtp_pf_cap = 0;
            if (cudaMalloc(&d->mtp_pf, QML_CAST(size_t, T) * 4) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
            d->mtp_pf_cap = T;
        }
        for (uint32_t s = 0; s < n_seqs; s++)
        {
            const uint32_t o = seqs[s].tok_offset, n = seqs[s].n_tokens;
            if ((n > 1 && cudaMemcpyAsync(d->mtp_pf + o, tok + o + 1, QML_CAST(size_t, n - 1) * 4, cudaMemcpyDeviceToDevice, d->st) != cudaSuccess) ||
                cudaMemcpyAsync(d->mtp_pf + o + n - 1, tok + o + n - 1, 4, cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
        }
        if (m.wide_n)                                               // Mistral 5
            return wide_mtp_pass(pc, d->mtp_pf);
        // without the multi-stream residual: the pass's normed outputs (pf_h whole: its pending residual added before the logits)
        qml_tensor_status_t q = m.mhc_rank ? mtp_fuse(d, d->pf_mb, d->mtp_pf, d->pf_h, d->pf_x, T) : mtp_fuse_plain(d, d->mtp_pf, d->pf_h, d->pf_x, d->pf_o, T, d->pf_t);
        return q != QML_TENSOR_OK ? q : pf_layer(m.n_layer);
    };
    // an MTP layer without the multi-stream residual reads every row of the stack's output: the pending residual into all of pf_h
    // now (the logits' norm below then adds nothing; the same adds)
    if (pend && m.mtp_layers && !m.mhc_rank && !n_rows && full.empty() && !causal)
    {
        if ((r = ew_add(d->pf_h, E, d->pf_t, E, T, E, d->st)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        pend = false;
    }
    if (!want_logits)
    {
        if ((r = mtp_rows()) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
        return QML_TENSOR_OK;                                       // a pass that only writes KV rows (rebuild, repair)
    }
    // each wanted sequence's last row (last[] holds them): the last experts' residual, the final norm, then the logits
    for (uint32_t s = 0; s < n_last; s++)
        if ((r = add_norm(d, d->pf_h + QML_CAST(size_t, last[s]) * E, pend ? d->pf_t + QML_CAST(size_t, last[s]) * E : nullptr, 1, m.out_norm,
                          d->x + QML_CAST(size_t, s) * E, QML_TENSOR_T_F32)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
    // (the matvec kernels take QML_TENSOR_MV_MAX_S rows a call)
    for (uint32_t off = 0; off < n_last; off += QML_TENSOR_MV_MAX_S)
    {
        const uint32_t n = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, n_last - off);
        const float * x = d->x + QML_CAST(size_t, off) * E;
        float * lg = d->logits + QML_CAST(size_t, off) * m.n_vocab;
        if (quantized(m.output))
        {
            if ((r = quant(d, x, E, n, E, nullptr)) != QML_TENSOR_OK || (r = mvq(d, m.output, x, E, n, lg, m.n_vocab, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
                return pf_fail(d, __LINE__, r);
        }
        else if ((r = mv(d, m.output, x, E, n, lg, m.n_vocab, QML_TENSOR_MV_STORE, nullptr)) != QML_TENSOR_OK)
            return pf_fail(d, __LINE__, r);
    }
    if (m.logit_softcap > 0.0f && (r = qml_tensor_softcap(d->logits, m.n_vocab, n_last, m.n_vocab, m.logit_softcap, d->st)) != QML_TENSOR_OK)
        return pf_fail(d, __LINE__, r);
    if ((r = mtp_rows()) != QML_TENSOR_OK)                          // after the logits: the MTP layer reuses the pass buffers
        return pf_fail(d, __LINE__, r);
    return QML_TENSOR_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_runner_prefill_supported
//  in: d; why, why_len
// out: 1 / 0 (reason in why)
//------------------------------------------------------------
int qml_runner_prefill_supported(const qml_runner_t * d, char * why, size_t why_len)
{
    if (!d)
        return why_set(why, why_len, "no decode path");
    const qml_runner_model_t & m = d->m;
    if (!d->dev || !d->dev->moe_supported || !d->dev->moe_ffn || !d->dev->attn_supported || !d->dev->attn)
        return why_set(why, why_len, "no tensor-core kernel set for this device (device)");
    if (m.rec.Hv && m.rec.S != 128)
        return why_set(why, why_len, "gated delta net heads other than 128 (the chunked kernel)");
    if (m.wide_n)
    {
        // Mistral 5 (wide_block_pass): every block's matmuls on pf_mm (the bf16 conversion), its experts on the decode kernel
        uint32_t bytes = 0, values = 0;
        for (uint32_t l = m.layer_first; l < end_of(m); l++)
        {
            const qml_runner_layer_t & y = d->layers[l];
            for (const qml_runner_w_t * w : { &y.wq, &y.wk, &y.wv, &y.wo, &y.ssm_z, &y.ssm_alpha, &y.ssm_beta, &y.ssm_out, &y.w_up, &y.w_down, &y.sh_up, &y.sh_down,
                                              &y.gate_inp, &y.latent_down, &y.latent_up })
                if (has(*w) && !qml_tensor_dequant_block(w->type, &bytes, &values))
                    return why_set(why, why_len, "Mistral 5 block weight type (bf16 conversion)");
        }
        return 1;
    }
    if (m.mamba_p)
    {
        // Nemotron-H (attn_mamba2_pass, ffn_relu2_pass): the matmuls on pf_mm (the bf16 conversion), the experts on the decode
        // kernel in pieces
        uint32_t bytes = 0, values = 0;
        for (uint32_t l = m.layer_first; l < end_of(m); l++)
        {
            const qml_runner_layer_t & y = d->layers[l];
            for (const qml_runner_w_t * w : { &y.wq, &y.wk, &y.wv, &y.wo, &y.ssm_qkv, &y.ssm_z, &y.ssm_alpha, &y.ssm_out, &y.sh_up, &y.sh_down })
                if (has(*w) && !qml_tensor_dequant_block(w->type, &bytes, &values))
                    return why_set(why, why_len, "Nemotron-H weight type (bf16 conversion)");
        }
        return 1;
    }
    // expert layers (softmax gating on the tensor-core block, the rest on the decode expert kernel in pieces), or dense
    // SwiGLU layers; biases, sinks, sliding windows in the span or the ring (attention on qml_attention_run)
    const bool dense = !m.n_expert, dmoe = pf_dec_moe(d);
    if (dense && m.moe_act)
        return why_set(why, why_len, "dense layers with gpt-oss's activation");
    uint32_t bytes = 0, values = 0;
    for (const qml_runner_layer_t & y : d->layers)
    {
        const uint32_t li = QML_CAST(uint32_t, &y - d->layers.data());
        if (li < m.layer_first || li >= end_of(m))
            continue;                                           // another GPU's layer (qml_serve --gpus): left empty here
        // a dense layer beside expert layers only with latent attention (deepseek2's leading dense layers)
        const bool ldense = !has(y.gate_exps);
        if ((ldense && ((!has(y.w_gate) && !m.ergo) || !has(y.w_up) || !has(y.w_down))) || (!dense && ldense && !m.mla_lat && !m.ergo))
            return why_set(why, why_len, "a layer of another FFN kind (expert and dense mixed)");
        if (y.swa && y.ring_k && !m.ring)
            return why_set(why, why_len, "a sliding-window ring without its size");
        if (y.rec)
        {
            for (const qml_runner_w_t * w : { &y.ssm_qkv, &y.ssm_z, &y.ssm_alpha, &y.ssm_beta, &y.ssm_out, &y.ssm_decay_a, &y.ssm_decay_b, &y.ssm_write })
                if ((w == &y.ssm_qkv || w == &y.ssm_out || has(*w)) && !qml_tensor_dequant_block(w->type, &bytes, &values))   // Raon-1: decay pair, no alpha
                    return why_set(why, why_len, "gated delta net weight type (bf16 conversion)");
        }
        else if (m.mla_lat)
        {
            for (const qml_runner_w_t * w : { &y.wq, &y.wq_a, &y.wq_b, &y.wkv_a, &y.wk_b, &y.wv_b, &y.wo, &y.attn_gate })
                if (has(*w) && !qml_tensor_dequant_block(w->type, &bytes, &values))
                    return why_set(why, why_len, "latent attention weight type (bf16 conversion)");
        }
        else
            for (const qml_runner_w_t * w : { &y.wq, &y.wk, &y.wv, &y.wo })
                if ((w == &y.wq || w == &y.wo || has(*w)) && !qml_tensor_dequant_experts_block(w->type, &bytes, &values))   // V = K; shared KV: Q only
                    return why_set(why, why_len, "attention weight type (bf16 conversion)");
        if (ldense)
        {
            // gate, up and down as weight matmuls (pf_mm: int8 kernel or bf16 path), the activation by qml_tensor_swiglu_rows
            for (const qml_runner_w_t * w : { &y.w_gate, &y.w_up, &y.w_down })
                if ((w != &y.w_gate || !m.ergo) && !qml_tensor_dequant_experts_block(w->type, &bytes, &values))
                    return why_set(why, why_len, "dense FFN weight type (bf16 conversion)");
        }
        else if (!dmoe && !is_block_exps(d) &&
                 !d->dev->moe_supported(y.gate_exps.type, y.up_exps.type, y.down_exps.type, m.n_embd, y.gate_exps.ne1, QML_DEVICE_QUANT_BF16))
            return why_set(why, why_len, "expert weights on tensor cores (type, sizes or device)");
        if (has(y.sh_up))
        {
            for (const qml_runner_w_t * w : { &y.sh_gate, &y.sh_up, &y.sh_down })
                if ((w != &y.sh_gate || !m.ergo) && !qml_tensor_dequant_experts_block(w->type, &bytes, &values))
                    return why_set(why, why_len, "shared expert weight type (bf16 conversion)");
            if (m.shared_expert == 2 && y.sh_gate_inp.type != QML_TENSOR_T_F32)
                return why_set(why, why_len, "shared expert gate type (fp32 GEMM)");
        }
        if (has(y.ple_inp_gate) && (!qml_tensor_dequant_block(y.ple_inp_gate.type, &bytes, &values) || !qml_tensor_dequant_block(y.ple_proj.type, &bytes, &values)))
            return why_set(why, why_len, "per-layer embedding weight type (bf16 conversion)");
        // attention: the device's tensor-core kernel, or qml_attention_run (the decode step's checks passed for the model)
    }
    if (m.n_embd_per_layer && !qml_tensor_dequant_block(m.ple_model_proj.type, &bytes, &values))
        return why_set(why, why_len, "per-layer embedding weight type (bf16 conversion)");
    return 1;
}

//------------------------------------------------------------
//Func : qml_runner_prefill
//  in: d; tokens; seqs, n_seqs; logits (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_runner_prefill(qml_runner_t * d, const int32_t * tokens, const qml_runner_pass_seq_t * seqs, uint32_t n_seqs, float * logits)
{
    return qml_runner_prefill_out(d, tokens, seqs, n_seqs, logits, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

namespace
{
//------------------------------------------------------------
//Type : gen_swap_t — a pass on the generation layers: their table and final norm in place of the language model's for the
//pass's life, put back on every return (nothing else of the runner refers to a layer by its index across passes)
//------------------------------------------------------------
struct gen_swap_t
{
    qml_runner * d;
    bool         on;

    //------------------------------------------------------------
    //Func : gen_swap_t
    //  in: d_ — runner; on_ — swap
    // out: none
    //------------------------------------------------------------
    gen_swap_t(qml_runner * d_, bool on_) : d(d_), on(on_)
    {
        if (on)
            flip();
    }

    //------------------------------------------------------------
    //Func : ~gen_swap_t
    //  in: none
    // out: none
    //------------------------------------------------------------
    ~gen_swap_t()
    {
        if (on)
            flip();
    }

    //------------------------------------------------------------
    //Func : flip
    //  in: none
    // out: none
    //------------------------------------------------------------
    void flip()
    {
        std::swap(d->layers, d->layers_gen);
        d->m.layers = d->layers.data();
        std::swap(d->m.out_norm, d->m.out_norm_gen);
    }
};
} // namespace

namespace
{
//------------------------------------------------------------
//Func : pf_release
//m.expert_lend_pass: the buffers prefill passes grow freed (rows, workspaces, the one-call block, the device block, the dense
//matmul objects); the passes' plans made once stay (pf_long_tried: cuDNN attention, router, hyper-connection objects). The
//next pass grows them again
//  in: d
// out: none
//------------------------------------------------------------
void pf_release(qml_runner * d)
{
    for (void * p : { QML_PTR_CAST(void *, d->pf_h), QML_PTR_CAST(void *, d->pf_x), QML_PTR_CAST(void *, d->pf_c), QML_PTR_CAST(void *, d->pf_o), QML_PTR_CAST(void *, d->pf_t), QML_PTR_CAST(void *, d->pf_w), d->pf_qh,
                      QML_PTR_CAST(void *, d->pf_ids), QML_PTR_CAST(void *, d->pf_lg), QML_PTR_CAST(void *, d->pf_in), QML_PTR_CAST(void *, d->pf_rc), QML_PTR_CAST(void *, d->pf_rqk), QML_PTR_CAST(void *, d->pf_rz),
                      QML_PTR_CAST(void *, d->pf_rab), d->pf_gate, QML_PTR_CAST(void *, d->pf_sh), QML_PTR_CAST(void *, d->pf_shs), QML_PTR_CAST(void *, d->pf_ple), QML_PTR_CAST(void *, d->pf_ple_e),
                      QML_PTR_CAST(void *, d->pf_g4), d->pf_mla_gq, QML_PTR_CAST(void *, d->pf_mla_go), d->pf_xb, QML_PTR_CAST(void *, d->pf_g), QML_PTR_CAST(void *, d->pf_u),
                      d->pf_attn_ws, d->pf_nk_ws, d->pf_dmoe_ws, d->pf_xstage, d->pf_gdn_ws, QML_PTR_CAST(void *, d->pf_ds), QML_PTR_CAST(void *, d->mtp_pf) })
        cudaFree(p);
    cudaFreeHost(d->pf_in_host);
    d->pf_h = d->pf_x = d->pf_c = d->pf_o = d->pf_t = d->pf_w = nullptr, d->pf_qh = nullptr, d->pf_ids = nullptr, d->pf_in = d->pf_in_host = nullptr;
    d->pf_lg = nullptr, d->pf_xb = nullptr, d->pf_gate = nullptr, d->pf_mla_gq = nullptr, d->pf_mla_go = nullptr;
    d->pf_rc = d->pf_rqk = d->pf_rz = d->pf_rab = d->pf_sh = d->pf_shs = d->pf_ple = d->pf_ple_e = d->pf_g4 = nullptr;
    d->pf_g = d->pf_u = nullptr, d->pf_cap = 0;
    d->pf_attn_ws = nullptr, d->pf_attn_ws_bytes = 0, d->pf_nk_ws = nullptr, d->pf_nk_ws_bytes = 0;
    d->pf_dmoe_ws = nullptr, d->pf_dmoe_ws_bytes = 0, d->pf_dmoe_rows = 0, d->pf_gdn_ws = nullptr, d->pf_gdn_ws_bytes = 0;
    d->pf_xstage = nullptr, d->pf_xstage_bytes = 0;
    d->pf_ds = nullptr, d->pf_ds_cap = 0, d->mtp_pf = nullptr, d->mtp_pf_cap = 0;
    cudaFree(d->pf_mb.mem);
    d->pf_mb = qml_runner::mhc_buf_t{};
    qml_tensor_moe_destroy(d->pf_bmoe);
    d->pf_bmoe = nullptr, d->pf_bmoe_cap = 0, d->pf_qmma_same = -1;
    if (d->dev && d->pf_moe)
        d->dev->moe_destroy(d->pf_moe);
    d->pf_moe = nullptr;
    for (qml_tensor_dense_t *& dn : d->pf_dense)
    {
        qml_tensor_dense_destroy(dn);
        dn = nullptr;
    }
}

//------------------------------------------------------------
//Func : pf_ws_grow
//the workspaces of a pass of T rows past its buffers (pf_grow): the tensor-core attention's records and the attention
//partials of its rows' entries, the grouped expert workspace, the delta net's chunk workspace; with upto, the most any pass
//up to T rows takes (qml_runner_create grows them for the longest pass before the expert cache)
//  in: d; T; ap, apc — the pass's attention entries (those of the pass and of its second table); rows, n_rows — its given rows
//      (pf_attn_split); upto
// out: QML_OK, QML_E_NO_MEMORY in the error detail
//------------------------------------------------------------
qml_status_t pf_ws_grow(qml_runner * d, uint32_t T, const std::vector<qml_tensor_seq_pos_t> & ap, const std::vector<qml_tensor_seq_pos_t> & apc,
                          const qml_runner_rows_t * rows, uint32_t n_rows, bool upto)
{
    const qml_runner_model_t & m = d->m;
    // the tensor-core attention's records: only the sequences it takes (pf_record: the long ones go to cuDNN when the plan
    // exists; counted with them, a KV repair of 8,192-row passes at 16K asked 22 GB and failed: H200, Qwen3-32B,
    // TAWT archive 40,641 -> 20,479 rows)
    // (with the causal table, apc: Gemma 4, whose full layers' heads are wider than the sliding-window ones': sized on the
    // first layer of each kind with the table it takes)
    size_t wsb = 0;
    for (int kind = 0; kind < (apc.empty() ? 1 : 2); kind++)
    {
        uint32_t li = 0;
        while (kind && li + 1 < m.n_layer && d->layers[li].swa)
            li++;
        const qml_attention_t at = pf_attn_of(d, d->layers[li], T, d->pf_qh, d->pf_o);
        std::vector<qml_tensor_seq_pos_t> dev_seqs;
        const std::vector<qml_tensor_seq_pos_t> & tab = kind ? apc : ap;
        if (!d->m.mla_lat && !d->pf_sdpa)                       // latent attention: none on the device's kernel
            dev_seqs = tab;
        else if (!d->m.mla_lat)
        {
            std::vector<qml_tensor_seq_pos_t> on_cudnn;
            pf_attn_split(d, tab.data(), tab.size(), rows, n_rows, dev_seqs, on_cudnn);
        }
        for (size_t o = 0; o < dev_seqs.size(); o += k_full_attn_call)
            wsb = std::max(wsb, d->dev->attn_ws_bytes(&at, dev_seqs.data() + o, QML_CAST(uint32_t, std::min<size_t>(k_full_attn_call, dev_seqs.size() - o))));
    }
    if (wsb > d->pf_attn_ws_bytes)
    {
        cudaFree(d->pf_attn_ws);
        d->pf_attn_ws = nullptr, d->pf_attn_ws_bytes = 0;
        const size_t nb = std::max<size_t>(wsb, wsb / 4 * 5);
        if (cudaMalloc(&d->pf_attn_ws, nb) != cudaSuccess)
        {
            cudaGetLastError();
            // off mode: sm90 asks records only where they make the shorter launch and runs without them (a device that needs
            // them refuses the launch)
            if (m.batch_invariant)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "prefill pass: attention workspace %zu bytes", nb);
            d->pf_attn_ws = nullptr;
        }
        else
            d->pf_attn_ws_bytes = nb;
    }
    if ((m.mamba_p || m.wide_n) && T > k_pf_relu2_cached && !d->pf_xstage)
    {
        size_t nb = 0;
        for (const qml_runner_layer_t & y : d->layers)
            if (relu2_on_host(d, y))
                nb = std::max(nb, relu2_stage_down(y) + QML_CAST(size_t, y.down_exps.ne2) * y.down_exps.nb2);
        // optional: without it every piece reads the experts it uses in host memory
        if (nb && cudaMalloc(&d->pf_xstage, nb) == cudaSuccess)
            d->pf_xstage_bytes = nb;
        else if (nb)
        {
            cudaGetLastError();
            d->pf_xstage = nullptr;
        }
    }
    // the decode expert kernel's workspace for pieces of its row limit, or of k_pf_dmoe_rows once a long pass may
    // use the router GEMM; its first 256 bytes zero
    // (the pass's rows up to k_pf_dmoe_rows, in steps of 256: the workspace of 2,048-row calls is about 300 MB for Qwen3.5-35B-A3B,
    // which a GPU nearly full of weights may not have for every pass)
    // (Nemotron-H: calls of k_pf_relu2_rows rows on the expert-major decode kernels, ffn_relu2_pass)
    // (B200: the grouped kernel takes MXFP4 experts only; a model without such layers has no use for the longer calls)
    const bool long_calls = !is_cc10() || std::any_of(d->layers.begin(), d->layers.end(), [&](const qml_runner_layer_t & y) { return has(y.gate_exps) && pf_dmoe_grouped(d, y); });
    const uint32_t dmoe_rows = T <= QML_TENSOR_MV_MAX_S ? QML_TENSOR_MV_MAX_S
                               : m.mamba_p              ? std::min(k_pf_relu2_rows, (T + 255) / 256 * 256)
                               : (d->pf_route || (m.batch_invariant && is_cc8())) && d->dev->i8_group_gemm && long_calls ? std::min(k_pf_dmoe_rows, (T + 255) / 256 * 256) : QML_TENSOR_MV_MAX_S;
    if (m.wide_n)
    {
        // Mistral 5: the latent MoE's grouped int8 matmuls (wide_moe_grouped); without the memory its experts stay on the decode kernels
        qml_tensor_moe_dec_t e{};
        for (uint32_t l = m.layer_first; l < end_of(m); l++)
            if (const qml_runner_layer_t & y = d->layers[l]; has(y.up_exps) && wide_moe_grouped(d, y, d->pf_xstage && relu2_on_host(d, y)))
                e.E = std::max(e.E, y.latent_down.ne1), e.F = std::max(e.F, y.up_exps.ne1), e.n_expert = std::max(e.n_expert, y.gate_inp.ne1);
        e.S = std::min(k_pf_wide_moe_rows, (T + 255) / 256 * 256), e.top_k = m.top_k, e.act = 4, e.i8_group_gemm = d->dev->i8_group_gemm;
        if (e.F && d->pf_dmoe_rows < e.S)
        {
            cudaFree(d->pf_dmoe_ws);
            d->pf_dmoe_ws = nullptr, d->pf_dmoe_ws_bytes = 0, d->pf_dmoe_rows = 0;
            const size_t nb = qml_tensor_moe_decode_ws_bytes(&e);
            if (cudaMalloc(&d->pf_dmoe_ws, nb) == cudaSuccess && cudaMemset(d->pf_dmoe_ws, 0, 256) == cudaSuccess)
                d->pf_dmoe_ws_bytes = nb, d->pf_dmoe_rows = e.S;
            else
            {
                cudaGetLastError();
                cudaFree(d->pf_dmoe_ws);
                d->pf_dmoe_ws = nullptr;
                qml_log(QML_LOG_WARN, "runner", "prefill pass: no device memory for the grouped experts (%zu bytes); they run on the decode kernels", nb);
            }
        }
    }
    else if (d->pf_dmoe_rows < dmoe_rows && pf_dec_moe(d))
    {
        cudaFree(d->pf_dmoe_ws);
        d->pf_dmoe_ws = nullptr, d->pf_dmoe_ws_bytes = 0, d->pf_dmoe_rows = 0;
        qml_tensor_moe_dec_t e{};
        for (const qml_runner_layer_t & y : d->layers)
            e.F = std::max(e.F, has(y.gate_exps) ? y.gate_exps.ne1 : m.mamba_p && has(y.up_exps) ? y.up_exps.ne1 : 0u);
        e.S = dmoe_rows, e.n_expert = m.n_expert, e.top_k = m.top_k, e.E = m.n_embd;
        if (m.mamba_p)
            e.act = 4, e.em_min_s = k_pf_em_min_s;
        size_t nb = qml_tensor_moe_decode_ws_bytes(&e);
        e.S = QML_TENSOR_MV_MAX_S;                                      // (a short call's workspace has parts a long one's leaves out)
        nb = std::max(nb, qml_tensor_moe_decode_ws_bytes(&e));
        if (cudaMalloc(&d->pf_dmoe_ws, nb) != cudaSuccess || cudaMemset(d->pf_dmoe_ws, 0, nb) != cudaSuccess)
        {
            cudaGetLastError();                                // this request fails; the next one does not inherit the error
            cudaFree(d->pf_dmoe_ws);
            d->pf_dmoe_ws = nullptr;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "prefill pass: expert workspace %zu bytes", nb);
        }
        d->pf_dmoe_ws_bytes = nb, d->pf_dmoe_rows = dmoe_rows;
    }
    if (m.wide_n && !d->pf_gdn_ws)
        for (uint32_t l = m.layer_first; l < end_of(m) && !d->pf_gdn_ws; l++)
            if (d->layers[l].attn_kind == QML_RUNNER_ATTN_GDP)
            {
                const size_t nb = qml_tensor_gdn_ws_bytes(d->layers[l].ssm_a.ne0, k_pf_gdp_chunks);
                if (cudaMalloc(&d->pf_gdn_ws, nb) == cudaSuccess)
                    d->pf_gdn_ws_bytes = nb;
                else
                {
                    cudaGetLastError();
                    d->pf_gdn_ws = nullptr;
                    qml_log(QML_LOG_WARN, "runner", "prefill pass: no device memory for the delta rule's chunks (%zu bytes); it runs step by step", nb);
                    break;
                }
            }
    // the delta net's chunk workspace once
    if (m.rec.Hv && !d->pf_gdn_ws)
    {
        const size_t nb = qml_tensor_gdn_ws_bytes(m.rec.Hv, k_pf_gdn_chunks);
        if (cudaMalloc(&d->pf_gdn_ws, nb) != cudaSuccess)
        {
            cudaGetLastError();                                // this request fails; the next one does not inherit the error
            d->pf_gdn_ws = nullptr;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "prefill pass: delta net workspace %zu bytes", nb);
        }
        d->pf_gdn_ws_bytes = nb;
    }
    // qml_attention_run's partials: the largest of the layers' calls. Optional: without them the kernel walks the splits in
    // its blocks (the same bits); long passes, which would need gigabytes, run that way
    const size_t k_nk_ws_max = QML_CAST(size_t, 512) << 20;
    size_t nkb = 0;
    for (const qml_runner_layer_t & y : d->layers)
        if (pf_nk_attn(d, y))
        {
            qml_attention_t an = pf_nk_attn_of(d, y, T, d->pf_qh, d->pf_o);
            if (y.wk_b.data)
                an.HQ /= std::max(mla_groups_of(d->m), 1u);       // latent attention runs a head group per call (pf_mla)
            nkb = std::max(nkb, qml_attention_ws_bytes(&an, ap.data(), QML_CAST(uint32_t, ap.size())));
            if (!apc.empty())
                nkb = std::max(nkb, qml_attention_ws_bytes(&an, apc.data(), QML_CAST(uint32_t, apc.size())));
        }
    if (upto && nkb > k_nk_ws_max)
        nkb = k_nk_ws_max;                                     // shorter passes may take up to the largest
    if (nkb > d->pf_nk_ws_bytes && nkb <= k_nk_ws_max)
    {
        cudaFree(d->pf_nk_ws);
        d->pf_nk_ws = nullptr, d->pf_nk_ws_bytes = 0;
        const size_t nb = std::max<size_t>(nkb, nkb / 4 * 5);
        // after the buffers a pass cannot run without, and only while k_pf_free_min stays free for those its first matmuls make
        // (converted weights, GEMM workspaces): taken first, it left them no memory and every later pass failed (RTX 4090, Qwen4
        // UD-IQ4_XS all on the GPU, --mtp-tokens 1)
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < nb + k_pf_free_min || cudaMalloc(&d->pf_nk_ws, nb) != cudaSuccess)
        {
            // optional (above): the pass runs without them, and the failed call's error is cleared so that it does not reach
            // the next CUDA call (it failed the next request's state reset: every request of the session after one shortage,
            // Jetson AGX Orin 32 GB at 16,600 tokens)
            cudaGetLastError();
            d->pf_nk_ws = nullptr;
            qml_log(QML_LOG_WARN, "runner", "prefill pass: no device memory for the attention partials (%zu bytes); the pass runs without them", nb);
        }
        else
            d->pf_nk_ws_bytes = nb;
    }
    return QML_OK;
}

}   // namespace

//------------------------------------------------------------
//Func : qml_runner_prefill_out
//  in: d; tokens; seqs, n_seqs; logits (out); rows, n_rows; hid, n_hid; temperature, top_k, top_p, min_p, seed; tokens_out (in, out)
// out: status
//------------------------------------------------------------
qml_status_t qml_runner_prefill_out(qml_runner_t * d, const int32_t * tokens, const qml_runner_pass_seq_t * seqs, uint32_t n_seqs, float * logits,
                                 const qml_runner_rows_t * rows, uint32_t n_rows, const qml_runner_hidden_t * hid, uint32_t n_hid,
                                 const float * temperature, const int32_t * top_k, const float * top_p, const float * min_p, const uint64_t * seed,
                                 int32_t * tokens_out)
{
    // (the pass's attention takes QML_ATTENTION_SEQS_MAX sequences a launch: the caller sends more as consecutive passes)
    if (!d || !tokens || !seqs || !n_seqs || n_seqs > std::min<uint32_t>(d->max_seqs, QML_ATTENTION_SEQS_MAX) || (n_rows && !rows) || (n_hid && !hid))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass of %u sequences (1 .. %u)", n_seqs,
                             d ? std::min<uint32_t>(d->max_seqs, QML_ATTENTION_SEQS_MAX) : 0);
    // a pass on slots the step queued ahead does not use follows it on the stream and leaves it valid
    for (uint32_t i = 0; i < n_seqs && d->ahead; i++)
        for (const qml_runner_seq_t & a : d->ahead_seqs)
            if (a.slot == seqs[i].slot)
            {
                drop_ahead(d);
                break;
            }
    // a prompt over several passes: only its last one wants logits, each other one starts where the one before it ended
    d->xf_split = false;
    for (uint32_t s = 0; s < n_seqs && d->xf_stage; s++)
        if (seqs[s].slot < d->xf_next.size())
        {
            uint32_t & next = d->xf_next[seqs[s].slot];
            const bool more = !seqs[s].want_logits;
            d->xf_split = d->xf_split || more || (next && next == seqs[s].pos0);
            next = more ? seqs[s].pos0 + seqs[s].n_tokens : 0;
        }
    // m.expert_lend_pass: the pass buffers grow in the cache's lendable part (taken back at the next decode step). A Nemotron-H pass
    // of k_pf_relu2_cached rows runs through the cache and leaves it whole: its buffers fit the memory kept free (else below)
    const auto borrow = [&] {
        if (!d->xc_pass_bytes || (d->xc_lend.users & 2u))
            return false;
        drop_ahead(d);
        if (xlend_set(d, 2, true) == QML_OK)
            return true;
        qml_log(QML_LOG_WARN, "runner", "--expert-host lend: a prefill pass could not borrow the cache's slots: %s", qml_last_error_detail());
        return false;
    };
    uint32_t n_rows_in = 0;
    for (uint32_t i = 0; i < n_seqs; i++)
        n_rows_in += seqs[i].n_tokens;
    if (!d->m.mamba_p || n_rows_in > k_pf_relu2_cached)
        borrow();
    // a denoise pass of image generation: every sequence on the generation layers, none drawn
    uint32_t n_gen = 0;
    for (uint32_t s = 0; s < n_seqs; s++)
        n_gen += seqs[s].gen ? 1u : 0u;
    if (n_gen && (n_gen != n_seqs || d->layers_gen.empty() || tokens_out))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: generation layers for %u of %u sequences (all or none, "
                             "a model with them, no token drawn)", n_gen, n_seqs);
    const gen_swap_t gen_swap(d, n_gen != 0);
    const qml_runner_model_t & m = d->m;
    std::vector<qml_tensor_seq_pos_t> sp(n_seqs);
    std::vector<uint32_t> last, slots(n_seqs), every;           // every: rows whose logits go out when a sequence wants all of them
    std::vector<uint32_t> last_seq;                             // the sequence of each row of last
    std::vector<uint8_t> on(n_seqs, 0);                         // sequences whose token is chosen on the GPU
    for (uint32_t s = 0; s < n_seqs && tokens_out; s++)
        on[s] = tokens_out[s] != -2, tokens_out[s] = -2;
    uint32_t T = 0;
    bool all_rows = false;
    for (uint32_t s = 0; s < n_seqs; s++)
        all_rows = all_rows || (logits && seqs[s].want_logits == 2);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const qml_runner_pass_seq_t & q = seqs[s];
        if (!q.n_tokens || q.slot >= m.n_slots || QML_CAST(uint64_t, q.pos0) + q.n_tokens > m.max_rows)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: sequence %u slot %u rows %u + %u", s, q.slot, q.pos0,
                                 q.n_tokens);
        sp[s] = { T, q.n_tokens, q.slot, q.pos0 };
        d->pf_own.resize(m.n_slots);
        d->pf_own[q.slot] = q.own_rows ? q.own_rows : q.n_tokens;
        T += q.n_tokens;
        if (logits && q.want_logits == 2)
            for (uint32_t i = T - q.n_tokens; i < T; i++)
                every.push_back(i);
        else if (logits && q.want_logits)
        {
            (all_rows ? every : last).push_back(T - 1);
            last_seq.push_back(s);
        }
        slots[s] = q.slot;
    }
    std::sort(slots.begin(), slots.end());
    if (std::adjacent_find(slots.begin(), slots.end()) != slots.end())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: a slot twice");
    for (uint32_t i = 0; i < T; i++)
        if (tokens[i] < 0 || QML_CAST(uint32_t, tokens[i]) >= m.n_vocab)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: token %d at %u", tokens[i], i);
    // tokens of last rows chosen on the GPU (qml_tensor_sample, a table as qml_runner_step_tokens' of its own)
    bool draw = false;
    for (size_t j = 0; !all_rows && j < last.size(); j++)
        draw = draw || on[last_seq[j]];
    if (draw && (!temperature || !top_k || !top_p || !min_p || !seed))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass with sampling: arguments");
    bool any_hw = false;
    for (uint32_t i = 0; i < n_rows; i++)
    {
        if (!rows[i].data || !rows[i].n || QML_CAST(uint64_t, rows[i].row) + rows[i].n > T)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: input rows %u + %u of %u", rows[i].row, rows[i].n, T);
        if (rows[i].n_deepstack > m.n_layer)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: %u deepstack parts for %u layers", rows[i].n_deepstack,
                                 m.n_layer);
        bool in_one = false;                                    // both-way rows: inside one sequence, after the previous ones
        for (uint32_t s = 0; s < n_seqs && rows[i].bidir; s++)
            in_one = in_one || (rows[i].row >= sp[s].tok_offset && rows[i].row + rows[i].n <= sp[s].tok_offset + sp[s].n_tokens);
        for (uint32_t j = 0; j < i && rows[i].bidir; j++)
            in_one = in_one && (!rows[j].bidir || rows[j].row + rows[j].n <= rows[i].row);
        if (rows[i].bidir && (!in_one || m.rec.Hv))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: both-way rows %u + %u (one sequence, no recurrent layers)",
                                 rows[i].row, rows[i].n);
        if (!rows[i].pos_hw)
            continue;
        // h / w positions: an interleaved M-RoPE model, the rows inside one sequence and after the previous such rows
        bool inside = false;
        for (uint32_t s = 0; s < n_seqs; s++)
            inside = inside || (rows[i].row >= sp[s].tok_offset && rows[i].row + rows[i].n <= sp[s].tok_offset + sp[s].n_tokens);
        for (uint32_t j = 0; j < i; j++)
            inside = inside && (!rows[j].pos_hw || rows[j].row + rows[j].n <= rows[i].row);
        if ((!(m.sections[0] | m.sections[1] | m.sections[2]) && !(m.theta_scale_hw > 0.0f)) || !inside)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: h / w positions of rows %u + %u (M-RoPE sections %d %d %d)",
                                 rows[i].row, rows[i].n, m.sections[0], m.sections[1], m.sections[2]);
        any_hw = true;
    }
    for (uint32_t i = 0; i < n_hid; i++)
        if (!hid[i].out || !hid[i].n || QML_CAST(uint64_t, hid[i].row) + hid[i].n > T)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass: hidden rows %u + %u of %u", hid[i].row, hid[i].n, T);
    if (d->tap_out && T > d->tap_rows)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "prefill pass of %u rows: the layer taps hold %u", T, d->tap_rows);
    bool full = false;
    for (uint32_t s = 0; s < n_seqs; s++)
        full = full || seqs[s].full_attn;
    for (const qml_runner_layer_t & y : d->layers)
        if (full && pf_nk_attn(d, y))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "prefill pass: full attention needs the device's attention kernel on every layer");
    // the attention table: a full-attention sequence (OpenVLA-OFT) on the cuDNN plan without a causal mask, else as one-token
    // entries at its last KV row, so each of its tokens sees all of its rows (the KV writes keep the real positions: the pass
    // table below)
    std::vector<qml_tensor_seq_pos_t> ap, fp, apc;
    qml_attention_sdpa_t * fplan = full ? pf_full_plan(d) : nullptr;
    bool swa_only = false;                                      // rows both ways on the sliding-window layers only (Gemma 4)
    for (uint32_t i = 0; i < n_rows; i++)
        swa_only = swa_only || rows[i].bidir == 2;
    for (int pass = 0; pass < (swa_only ? 2 : 1); pass++)       // pass 1: the full layers' table (those rows causal)
    {
    std::vector<qml_tensor_seq_pos_t> & tab = pass ? apc : ap;
    for (uint32_t s = 0; s < n_seqs; s++)
        if (!seqs[s].full_attn)
        {
            // rows that attend each other both ways (Gemma 3 image rows): one-token entries at the block's last KV row; the rest
            // of the sequence causal around them
            uint32_t at = sp[s].tok_offset, end = sp[s].tok_offset + sp[s].n_tokens;
            for (uint32_t i = 0; i < n_rows; i++)
            {
                if (!rows[i].bidir || (pass && rows[i].bidir == 2) || rows[i].row < at || rows[i].row >= end)
                    continue;
                if (rows[i].row > at)
                    tab.push_back({ at, rows[i].row - at, sp[s].slot, sp[s].pos0 + (at - sp[s].tok_offset) });
                const uint32_t last_pos = sp[s].pos0 + (rows[i].row + rows[i].n - 1 - sp[s].tok_offset);
                for (uint32_t k = 0; k < rows[i].n; k++)
                    tab.push_back({ rows[i].row + k, 1, sp[s].slot, last_pos });
                at = rows[i].row + rows[i].n;
            }
            if (at < end)
                tab.push_back({ at, end - at, sp[s].slot, sp[s].pos0 + (at - sp[s].tok_offset) });
        }
        else if (pass)
            continue;
        else if (fplan)
            fp.push_back(sp[s]);                                 // on the plan without a causal mask
        else
            for (uint32_t i = 0; i < sp[s].n_tokens; i++)
                ap.push_back({ sp[s].tok_offset + i, 1, sp[s].slot, sp[s].pos0 + sp[s].n_tokens - 1 });
    }
    size_t ds_n = 0;                                            // deepstack parts of the input rows (pf_record)
    for (uint32_t i = 0; i < n_rows; i++)
        ds_n += QML_CAST(size_t, rows[i].n_deepstack) * rows[i].n * m.n_embd;
    if (ds_n > d->pf_ds_cap)
    {
        cudaFree(d->pf_ds);
        d->pf_ds = nullptr, d->pf_ds_cap = 0;
        if (cudaMalloc(&d->pf_ds, ds_n * 4) != cudaSuccess)
        {
            cudaGetLastError();
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "prefill pass: deepstack rows of %zu values", ds_n);
        }
        d->pf_ds_cap = ds_n;
    }
    bool deep = T >= k_pf_sdpa_seq || !m.batch_invariant;       // rows the long passes' kernels take
    for (uint32_t s = 0; s < n_seqs; s++)
        deep = deep || d->pf_own[seqs[s].slot] >= k_pf_sdpa_seq;
    const uint32_t T_buf = T + (fp.empty() ? 0 : k_pf_full_q);
    if ((!pf_grow(d, T_buf) && (!borrow() || !pf_grow(d, T_buf))) || (!d->pf_moe && d->dev->moe_create(&d->pf_moe) != QML_TENSOR_OK) || ((deep || d->dec_fixed || (T >= pf_dmoe_min(d) && pf_dec_moe(d)) || (T > (d->sm_mma ? small_rows_of(d->m) : k_pf_small_rows) && is_block_exps(d))) && !pf_long(d, T)))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "prefill pass: buffers for %u rows", T);
    const auto apw = m.idx_topk ? idx_low(m, ap.data(), QML_CAST(uint32_t, ap.size())) : ap;
    if (qml_status_t ws = pf_ws_grow(d, T, apw, apc, rows, n_rows, false); ws != QML_OK && (!borrow() || (ws = pf_ws_grow(d, T, apw, apc, rows, n_rows, false)) != QML_OK))
        return ws;
    // the pass table: tokens, then per row slot, KV row, RoPE position; with image rows' h / w positions also h and w per row
    // (text rows at their RoPE position): image rows turn at t = the RoPE position of their first row, the sequence's later
    // rows continue at one past the largest position of the image (Qwen3-VL / Qwen3.5 as llama.cpp's mtmd and HF). RoPE THW
    // (SenseNova U1, its get_thw_indexes): text rows at h = w = 0, the later rows at one past the image's t
    if (d->pf_in_ev && cudaEventSynchronize(d->pf_in_ev) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: input buffer");
    int32_t * tok = QML_CAST(int32_t *, QML_CAST(void *, d->pf_in_host)), * rope = tok + T, * hwt = tok + 4 * T;
    const bool thw = m.theta_scale_hw > 0.0f;
    std::memcpy(tok, tokens, QML_CAST(size_t, T) * 4);
    for (uint32_t i = 0; i < n_rows && m.n_embd_per_layer; i++)  // per-layer embeddings: given rows take token 0's (llama.cpp
        std::fill(tok + rows[i].row, tok + rows[i].row + rows[i].n, 0);   //   TAG_GEMMA4_IMG_PADDING; their embedding rows replaced)
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        int32_t shift = 0;                                      // added to the later rows' RoPE positions by the images before them
        for (uint32_t i = 0; i < seqs[s].n_tokens; i++)
        {
            const uint32_t row = sp[s].tok_offset + i;
            const int32_t p = seqs[s].rope_pos0 + QML_CAST(int32_t, i) + shift;
            rope[3 * row] = QML_CAST(int32_t, seqs[s].slot), rope[3 * row + 1] = QML_CAST(int32_t, seqs[s].pos0 + i), rope[3 * row + 2] = p;
            hwt[2 * row] = hwt[2 * row + 1] = thw ? 0 : p;
            const qml_runner_rows_t * im = nullptr;
            for (uint32_t j = 0; j < n_rows && any_hw; j++)
                im = rows[j].pos_hw && rows[j].row == row ? &rows[j] : im;
            if (!im)
                continue;
            int32_t top = p;
            for (uint32_t k = 0; k < im->n; k++)
            {
                rope[3 * (row + k)] = QML_CAST(int32_t, seqs[s].slot), rope[3 * (row + k) + 1] = QML_CAST(int32_t, seqs[s].pos0 + i + k), rope[3 * (row + k) + 2] = p;
                hwt[2 * (row + k)] = im->pos_hw[2 * k], hwt[2 * (row + k) + 1] = im->pos_hw[2 * k + 1];
                top = std::max(top, std::max(im->pos_hw[2 * k], im->pos_hw[2 * k + 1]));
            }
            shift += thw ? 1 - QML_CAST(int32_t, im->n) : top + 1 - (p + QML_CAST(int32_t, im->n));
            i += im->n - 1;
        }
    }
    d->pf_think_off.clear();                                    // the think_off sequences' rows (steer_add), in row order
    for (uint32_t s = 0; s < n_seqs; s++)
        if (seqs[s].think_off && seqs[s].n_tokens)
            d->pf_think_off.push_back({ sp[s].tok_offset, seqs[s].n_tokens });
    std::sort(d->pf_think_off.begin(), d->pf_think_off.end());
    if (cudaMemcpyAsync(d->pf_in, d->pf_in_host, QML_CAST(size_t, T) * (any_hw ? 24 : 16), cudaMemcpyHostToDevice, d->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: input copy");
    if (end_of(m) < m.n_layer && ((!d->pf_in_ev && cudaEventCreateWithFlags(&d->pf_in_ev, cudaEventDisableTiming) != cudaSuccess) ||
                                  cudaEventRecord(d->pf_in_ev, d->st) != cudaSuccess))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: input event");
    if (m.shared_expert == 2 && !d->pf_shg && qml_tensor_gemm_plan_create_f32(1, m.n_embd, k_pf_route_max, 0, &d->pf_shg) != QML_TENSOR_OK)
    {
        d->pf_shg = nullptr;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "prefill pass: shared expert gate plan");
    }
    if (m.rec.Hv)
    {
        // recurrent layers (their chunk workspace: pf_ws_grow): a sequence from position 0 starts from zero states (one
        // that continues finds them where its last pass or step left them: the caller checks the position)
        std::vector<uint32_t> fresh;
        for (uint32_t s = 0; s < n_seqs; s++)
            if (seqs[s].pos0 == 0)
                fresh.push_back(seqs[s].slot);
        if (!rec_reset(d, fresh))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: state reset");
    }
    // every row's logits (perplexity): the final norm of every row as for hidden rows, then the output projection over groups
    // of at most max_seqs rows (the step buffers' rows)
    qml_tensor_status_t r = pf_record(d, T, ap.data(), QML_CAST(uint32_t, ap.size()), last.data(), QML_CAST(uint32_t, last.size()), !last.empty(), rows, n_rows,
                                  n_hid > 0 || all_rows, fp, apc.empty() ? nullptr : &apc);
    if (r == QML_TENSOR_OK && end_of(m) < m.n_layer)
    {
        // a GPU before the last (qml_serve --gpus): its layers' rows in pf_h, the event the next GPU waits for; no results here
        cudaEvent_t & ev = d->pf_out_ev[d->pf_out_at ^= 1u];
        if ((!ev && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) || cudaEventRecord(ev, d->st) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: hand-over event");
        if (d->pf_s2)
            std::swap(d->pw.s, d->pf_s2);                       // the rows handed out: pf_s2 until the pass after the next
        return QML_OK;
    }
    const uint32_t every_rows = std::min<uint32_t>(d->max_seqs, QML_TENSOR_MV_MAX_S);   // rows of a matvec call
    for (size_t g = 0; r == QML_TENSOR_OK && g < every.size(); g += every_rows)
    {
        const uint32_t n = QML_CAST(uint32_t, std::min<size_t>(every_rows, every.size() - g)), E = m.n_embd;
        for (uint32_t i = 0; i < n; i++)
            if (cudaMemcpyAsync(d->x + QML_CAST(size_t, i) * E, d->pf_x + QML_CAST(size_t, every[g + i]) * E, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToDevice, d->st) != cudaSuccess)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: row copy for the logits");
        if (quantized(m.output) && (r = quant(d, d->x, E, n, E, nullptr)) == QML_TENSOR_OK)
            r = mvq(d, m.output, d->x, E, n, d->logits, m.n_vocab, QML_TENSOR_MV_STORE, nullptr);
        else if (!quantized(m.output))
            r = mv(d, m.output, d->x, E, n, d->logits, m.n_vocab, QML_TENSOR_MV_STORE, nullptr);
        if (r == QML_TENSOR_OK && (cudaMemcpyAsync(logits + g * m.n_vocab, d->logits, QML_CAST(size_t, n) * m.n_vocab * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess ||
                               cudaStreamSynchronize(d->st) != cudaSuccess))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: logits copy");
    }
    if (r != QML_TENSOR_OK)
    {
        cudaStreamSynchronize(d->st);
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass of %u rows: kernel status %d%s (runner/qml_runner.cpp line %d)", T,
                             QML_CAST(int, r), r == QML_TENSOR_E_SPACE ? ", a buffer did not fit in GPU memory" : "", d->pf_fail_line);
    }
    for (uint32_t i = 0; i < n_hid; i++)
        if (cudaMemcpyAsync(hid[i].out, d->pf_x + QML_CAST(size_t, hid[i].row) * m.n_embd, QML_CAST(size_t, hid[i].n) * m.n_embd * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: hidden rows copy");
    const auto busy = [&] {
        if (d->while_busy)
            d->while_busy(d->while_busy_arg);
    };
    if (draw)
    {
        // the last rows' sampling table, their ids to the host; the logits only of the rows the caller draws itself (in order)
        size_t to[8];
        tk_offsets(d->max_seqs, to);
        for (size_t j = 0; j < last.size(); j++)
        {
            const uint32_t s = last_seq[j];
            (QML_CAST(float *, QML_CAST(void *, d->pf_tk_host + to[0])))[j] = on[s] ? temperature[s] : 0.0f, (QML_CAST(int32_t *, QML_CAST(void *, d->pf_tk_host + to[1])))[j] = on[s] ? top_k[s] : 0;
            (QML_CAST(float *, QML_CAST(void *, d->pf_tk_host + to[2])))[j] = on[s] ? top_p[s] : 1.0f, (QML_CAST(float *, QML_CAST(void *, d->pf_tk_host + to[3])))[j] = on[s] ? min_p[s] : 0.0f;
            (QML_CAST(int32_t *, QML_CAST(void *, d->pf_tk_host + to[4])))[j] = QML_CAST(int32_t, seqs[s].pos0 + seqs[s].n_tokens - 1);
            (QML_CAST(uint64_t *, QML_CAST(void *, d->pf_tk_host + to[5])))[j] = on[s] ? seed[s] : 0;
            (QML_CAST(int32_t *, QML_CAST(void *, d->pf_tk_host + to[6])))[j] = on[s] ? (seqs[s].ignore_eog ? 1 : 0) | ban_bits(seqs[s].ban) : 0;
        }
        qml_tensor_sample_t ts{};
        ts.logits = d->logits, ts.logits_rs = m.n_vocab, ts.S = QML_CAST(uint32_t, last.size()), ts.n_vocab = m.n_vocab;
        ts.temperature = QML_CAST(const float *, QML_CAST(const void *, d->pf_tk_dev + to[0])), ts.top_k = QML_CAST(const int32_t *, QML_CAST(const void *, d->pf_tk_dev + to[1]));
        ts.top_p = QML_CAST(const float *, QML_CAST(const void *, d->pf_tk_dev + to[2])), ts.min_p = QML_CAST(const float *, QML_CAST(const void *, d->pf_tk_dev + to[3]));
        ts.pos = QML_CAST(const int32_t *, QML_CAST(const void *, d->pf_tk_dev + to[4])), ts.seed = QML_CAST(const uint64_t *, QML_CAST(const void *, d->pf_tk_dev + to[5])), ts.out = QML_CAST(int32_t *, QML_CAST(void *, d->pf_tk_dev + to[7]));
        ts.eog_ids = d->eog_dev, ts.n_eog = d->eog_dev ? m.n_eog : 0, ts.ignore_eog = QML_CAST(const int32_t *, QML_CAST(const void *, d->pf_tk_dev + to[6]));
        ts.ban_ids = d->ban_dev, ts.n_ban = d->ban_dev ? m.n_ban : 0, ts.n_ban_first = d->ban_dev ? m.n_ban_first : 0;
        ts.n_ban_simplified = d->ban_dev ? m.n_ban_simplified : 0, ts.n_ban_other = d->ban_dev ? m.n_ban_other : 0;
        bool ok = cudaMemcpyAsync(d->pf_tk_dev, d->pf_tk_host, to[7], cudaMemcpyHostToDevice, d->st) == cudaSuccess &&
                  qml_tensor_sample(&ts, d->st) == QML_TENSOR_OK &&
                  cudaMemcpyAsync(d->pf_tk_host + to[7], d->pf_tk_dev + to[7], last.size() * 4, cudaMemcpyDeviceToHost, d->st) == cudaSuccess;
        size_t o = 0;
        for (size_t j = 0; ok && j < last.size(); j++)
            if (!on[last_seq[j]])
                ok = cudaMemcpyAsync(logits + o++ * m.n_vocab, d->logits + j * m.n_vocab, QML_CAST(size_t, m.n_vocab) * 4, cudaMemcpyDeviceToHost, d->st) ==
                     cudaSuccess;
        if (ok)
            busy();
        if (!ok || cudaStreamSynchronize(d->st) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass with sampling: %s", cudaGetErrorString(cudaGetLastError()));
        for (size_t j = 0; j < last.size(); j++)
            if (on[last_seq[j]])
                tokens_out[last_seq[j]] = (QML_CAST(const int32_t *, QML_CAST(const void *, d->pf_tk_host + to[7])))[j];
        return QML_OK;
    }
    const bool copied = last.empty() || cudaMemcpyAsync(logits, d->logits, last.size() * m.n_vocab * 4, cudaMemcpyDeviceToHost, d->st) == cudaSuccess;
    if (copied)
        busy();
    if (!copied || cudaStreamSynchronize(d->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "prefill pass: %s", cudaGetErrorString(cudaGetLastError()));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_runner_set_while_busy
//  in: d; fn; arg
// out: none
//------------------------------------------------------------
void qml_runner_set_while_busy(qml_runner_t * d, void (* fn)(void *), void * arg)
{
    if (d)
        d->while_busy = fn, d->while_busy_arg = arg;
}

//------------------------------------------------------------
//Func : qml_runner_set_split_wide
//  in: d; on
// out: none
//------------------------------------------------------------
void qml_runner_set_split_wide(qml_runner_t * d, int on)
{
    drop_ahead(d);
    if (!d)
        return;
    // only when the prefill path's attention is the split-wide kernel: layers whose prefill runs on qml_attention_run (a
    // head layout or shape the tensor-core kernel does not take) keep qml_attention_run's chunk definition in decode too
    // (sinks, window and ring layers keep it in record already)
    bool wide = on != 0;
    for (const qml_runner_layer_t & y : d->layers)
        wide = wide && (!d->dev || !pf_nk_attn(d, y) || y.ring_k || y.swa || has(y.sinks));
    d->m.attn_split_wide = wide ? 1u : 0u;
}

//------------------------------------------------------------
//Func : qml_runner_expert_lend
//  in: d; lend
// out: status
//------------------------------------------------------------
qml_status_t qml_runner_expert_lend(qml_runner_t * d, int lend)
{
    return xlend_set(d, 1, lend != 0);
}

qml_status_t qml_runner_expert_put(qml_runner_t * d, uint32_t layer, uint32_t expert, const void * gate, const void * up, const void * down)
{
    if (!d || !d->xc_spare || layer >= d->xc.size() || !d->xc[layer].slot || expert >= d->m.n_expert || !up || !down ||
        (d->m.moe_act != 4 && !gate))
        return QML_ERR_INVALID_ARG;
    const qml_runner_model_t & m = d->m;
    const qml_runner_layer_t & y = d->layers[layer];
    const qml_runner::xcache_t & c = d->xc[layer];
    const size_t key = QML_CAST(size_t, c.key0) + expert;
    if (d->xc_where[key] != -1)
        return QML_ERR_INVALID_ARG;
    const uint64_t gb = m.moe_act == 4 ? 0 : QML_CAST(uint64_t, y.gate_exps.ne1) * y.gate_exps.nb1, ub = QML_CAST(uint64_t, y.up_exps.ne1) * y.up_exps.nb1;
    const uint64_t db = QML_CAST(uint64_t, y.down_exps.ne1) * y.down_exps.nb1;
    int32_t at = 0;
    if (d->xc_put_gpu < d->xc_slots - d->xc_nspare)
    {
        const uint32_t v = d->xc_put_gpu;
        const int32_t k = QML_CAST(int32_t, key);
        if ((gb && cudaMemcpy(QML_PTR_CAST(uint8_t *, c.gate) + v * d->xc_nb2[0], gate, gb, cudaMemcpyHostToDevice) != cudaSuccess) ||
            cudaMemcpy(QML_PTR_CAST(uint8_t *, c.up) + v * d->xc_nb2[1], up, ub, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(QML_PTR_CAST(uint8_t *, c.down) + v * d->xc_nb2[2], down, db, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(c.expert + v, &k, 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "expert tiers: device copy");
        at = QML_CAST(int32_t, v);
        d->xc_put_gpu++;
    }
    else if (d->xc_put_ram < m.expert_ram_slots - d->xc_nspare)
    {
        // a RAM slot: written where the host maps it (the pools are in the host arena; data are its device addresses)
        const uint32_t r = d->xc_put_ram;
        const auto host = [&](const qml_runner_w_t & w) { return QML_CONST_CAST(uint8_t *, m.host_arena) + (QML_PTR_CAST(const uint8_t *, w.data) - m.host_arena_dev); };
        if (gb)
            memcpy(host(y.gate_exps) + QML_CAST(uint64_t, r) * y.gate_exps.nb2, gate, gb);
        memcpy(host(y.up_exps) + QML_CAST(uint64_t, r) * y.up_exps.nb2, up, ub);
        memcpy(host(y.down_exps) + QML_CAST(uint64_t, r) * y.down_exps.nb2, down, db);
        at = -QML_CAST(int32_t, r) - 2;
        d->xc_put_ram++;
    }
    else
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "expert tiers: the experts do not fit %u device slots and %u RAM slots",
                             d->xc_slots - d->xc_nspare, m.expert_ram_slots - d->xc_nspare);
    if (cudaMemcpy(c.slot + expert, &at, 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "expert tiers: table");
    d->xc_where[key] = at;
    return QML_OK;
}

//------------------------------------------------------------
//Func : xlend_set
//the expert cache's last slots lent while any user wants them (1 qml_runner_expert_lend, 2 the prefill passes), taken back
//when none does (a failed taking back leaves them lent: the next call tries again)
//  in: d; user — its bit; lend
// out: status
//------------------------------------------------------------
namespace
{
qml_status_t xlend_set(qml_runner * d, uint32_t user, bool lend)
{
    if (!d || !d->xc_lend.on || d->xc.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "no lendable expert cache slots");
    qml_runner::xlend_t & x = d->xc_lend;
    x.users = lend ? (x.users | user) : (x.users & ~user);
    lend = x.users != 0;
    if (lend == x.lent)
        return QML_OK;
    if (cudaDeviceSynchronize() != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "expert cache lend: device");
    if (d->peer_st)
    {
        // --expert-peer: the other GPU's copies into these pools (peer_k on its stream) done before their memory goes or comes
        // back (without this a long prefill pass unmapped slots that copy still wrote: 2 x B200 Amazon Ergo, 3,180 tokens)
        int dev = 0;
        cudaGetDevice(&dev);
        const bool ok = cudaSetDevice(d->peer_dev) == cudaSuccess && cudaStreamSynchronize(d->peer_st) == cudaSuccess;
        cudaSetDevice(dev);
        if (!ok)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "expert cache lend: the other GPU's copies");
    }
    const uint32_t S = d->xc_slots, K = x.keep;
    const qml_runner::xcache_t * c0 = nullptr;
    for (const qml_runner::xcache_t & c : d->xc)
        c0 = c.slot ? &c : c0;
    if (!c0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_UNSUPPORTED), "expert cache lend: no layer has slots");
    int32_t * table = c0->slot - c0->key0, * keys = c0->expert;
    uint32_t * stamp = c0->stamp;
    const size_t n_tab = d->xc.size() * QML_CAST(size_t, d->m.n_expert);
    uint32_t clock = 0;
    if (lend)
    {
        // the last slots' experts out of the table, the call count to the new end, the slots' memory freed
        std::vector<int32_t> tab(n_tab), key(S);
        if (cudaMemcpy(tab.data(), table, n_tab * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(key.data(), keys, S * 4, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemcpy(&clock, stamp + S, 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "expert cache lend: tables");
        for (uint32_t v = K; v < S; v++)
            if (key[v] >= 0 && QML_CAST(size_t, key[v]) < n_tab)
                tab[key[v]] = -1, key[v] = -1;
        if (cudaMemcpy(table, tab.data(), n_tab * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(keys, key.data(), S * 4, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(stamp + K, &clock, 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "expert cache lend: tables");
        for (size_t v = K; v < d->xf_held.pool.size(); v++)              // (their experts are read again from the stage or the file)
            if (d->xf_held.pool[v] >= 0)
                d->xf_held.on_gpu[QML_CAST(size_t, d->xf_held.pool[v])] = 0, d->xf_held.pool[v] = -1;
        graphs_drop(d);
        d->xc_active = K;
        for (int p = 0; p < 3; p++)
            if (x.ht[p])
            {
                cuMemUnmap(x.va[p] + x.head[p], x.tail[p]);
                cuMemRelease(x.ht[p]);
                x.ht[p] = 0;
            }
        x.lent = true;
        return QML_OK;
    }
    // taken back: the memory mapped again, its slots empty and least recent, the call count back at the end
    for (int p = 0; p < 3; p++)
        if (x.tail[p] && !x.ht[p] && !xlend_map(x, p, x.head[p], x.tail[p], x.ht[p]))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_NO_MEMORY), "expert cache: taking back %.2f GiB", QML_CAST(double, x.tail[p]) / 1073741824.0);
    if (cudaMemcpy(&clock, stamp + K, 4, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemset(keys + K, 0xff, QML_CAST(size_t, S - K) * 4) != cudaSuccess ||
        cudaMemset(stamp + K, 0, QML_CAST(size_t, S - K) * 4) != cudaSuccess || cudaMemcpy(stamp + S, &clock, 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_IO), "expert cache: taking back");
    graphs_drop(d);
    d->xc_active = S;
    x.lent = false;
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_runner_destroy
//  in: d
// out: none
//------------------------------------------------------------
void qml_runner_destroy(qml_runner_t * d)
{
    if (!d)
        return;
    for (auto & g : d->graphs)
        cudaGraphExecDestroy(g.second.exec);
    if (d->st)
        cudaStreamSynchronize(d->st);
    if (d->st2)
        cudaStreamSynchronize(d->st2), cudaStreamDestroy(d->st2);
    wide_free(d->wd), wide_free(d->pw);
    cudaFree(d->idx_scores), cudaFree(d->idx_sel), cudaFree(d->idx_dsel), cudaFree(d->idx_dev), cudaFree(d->idx_ws);
    qml_tensor_ple_host_stop(&d->ple_hd);
    cudaFreeHost(d->ple_hd.ids), cudaFreeHost(d->ple_hd.rows), cudaFreeHost(d->ple_hp.ids), cudaFreeHost(d->ple_hp.rows);
    cudaFree(d->steer_tab);
    if (d->ev_fork)
        cudaEventDestroy(d->ev_fork);
    if (d->ev_join)
        cudaEventDestroy(d->ev_join);
    if (d->ev_ab)
        cudaEventDestroy(d->ev_ab);
    cpu_close(d);
    if (d->peer_st)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaSetDevice(d->peer_dev);
        cudaStreamSynchronize(d->peer_st), cudaStreamDestroy(d->peer_st);
        if (d->peer_join)
            cudaEventDestroy(d->peer_join);
        cudaSetDevice(dev);
    }
    if (d->peer_fork)
        cudaEventDestroy(d->peer_fork);
    if (d->cp_st)
        cudaStreamSynchronize(d->cp_st), cudaStreamDestroy(d->cp_st);
    if (d->cp_fork)
        cudaEventDestroy(d->cp_fork);
    if (d->cp_join)
        cudaEventDestroy(d->cp_join);
    cudaFree(d->peer_board);
    cudaFree(d->buf);
    xlend_close(d);
    cudaFree(d->xc_mem);
    cudaFree(d->xc_spare);
    if (d->xf_held.n_ask)
        qml_log(QML_LOG_INFO, "runner", "--expert-host: %llu experts copied to the device cache, %llu of them read from the model file",
                QML_CAST(unsigned long long, d->xf_held.n_ask), QML_CAST(unsigned long long, d->xf_held.n_read));
    xpool_close(d->xf_pool);
    cudaFreeHost(d->xf_list);
    cudaFreeHost(d->xf_stage);
    cudaFree(d->mtp_logits);
    cudaFree(d->mtp_ids);
    cudaFreeHost(d->mtp_host);
    cudaFreeHost(d->mtp_host2);
    cudaFree(d->nx_dev);
    cudaFreeHost(d->nx_host[0]);
    cudaFreeHost(d->nx_host[1]);
    cudaFree(d->mtp_zero);
    cudaFree(d->eog_dev);
    cudaFree(d->ban_dev);
    cudaFree(d->mtp_pf);
    cudaFree(d->pf_mb.mem);
    cudaFreeHost(d->in_host);
    qml_runner_step_wait(d);
    stages_free(d);
    cudaFree(d->tk_dev), cudaFree(d->pf_tk_dev), cudaFreeHost(d->pf_tk_host);
    cudaFreeHost(d->tk_host);
    cudaFreeHost(d->tk_host2);
    cudaFreeHost(d->in_host2);
    for (cudaEvent_t ev : d->tk_ev)
        if (ev)
            cudaEventDestroy(ev);
    for (void * p : { QML_PTR_CAST(void *, d->pf_h), QML_PTR_CAST(void *, d->pf_x), QML_PTR_CAST(void *, d->pf_c), QML_PTR_CAST(void *, d->pf_o), QML_PTR_CAST(void *, d->pf_t), QML_PTR_CAST(void *, d->pf_w), d->pf_qh,
                      QML_PTR_CAST(void *, d->pf_ids), QML_PTR_CAST(void *, d->pf_lg), QML_PTR_CAST(void *, d->pf_in), d->pf_attn_ws, QML_PTR_CAST(void *, d->pf_g), QML_PTR_CAST(void *, d->pf_u), QML_PTR_CAST(void *, d->pf_i8q),
                      QML_PTR_CAST(void *, d->pf_i8d), QML_PTR_CAST(void *, d->pf_i8s), d->pf_nk_ws, d->pf_dmoe_ws, d->pf_xstage, QML_PTR_CAST(void *, d->pf_rc), QML_PTR_CAST(void *, d->pf_rqk),
                      QML_PTR_CAST(void *, d->pf_rz), QML_PTR_CAST(void *, d->pf_rab), d->pf_gate, d->pf_gdn_ws, QML_PTR_CAST(void *, d->pf_sh), QML_PTR_CAST(void *, d->pf_shs), QML_PTR_CAST(void *, d->pf_ds),
                      QML_PTR_CAST(void *, d->pf_ple), QML_PTR_CAST(void *, d->pf_ple_e), QML_PTR_CAST(void *, d->pf_g4), d->pf_mla_gq, QML_PTR_CAST(void *, d->pf_mla_go), d->pf_xb })
        cudaFree(p);
    for (float * p : d->ergo_w)
        cudaFree(p);
    if (d->out_ev)
        cudaEventDestroy(d->out_ev);
    for (cudaEvent_t ev : { d->pf_out_ev[0], d->pf_out_ev[1], d->pf_in_ev })
        if (ev)
            cudaEventDestroy(ev);
    cudaFree(d->pf_s2);
    for (float * p : d->g4_rs)
        cudaFree(p);
    for (void * p : d->lg_bf)
        cudaFree(p);
    for (void * p : d->hc_di)
        cudaFree(p);
    cudaFree(d->mb_x2);
    cudaFreeHost(d->pf_in_host);
    qml_attention_sdpa_destroy(d->pf_sdpa_full);
    for (qml_tensor_dense_t * dn : d->pf_dense)
        qml_tensor_dense_destroy(dn);
    for (auto & w : d->pf_wcache)
        cudaFree(w.second);
    if (d->dev && d->pf_moe)
        d->dev->moe_destroy(d->pf_moe);
    qml_attention_sdpa_destroy(d->pf_sdpa);
    qml_attention_sdpa_destroy(d->pf_sdpa_sink);
    for (int i = 0; i < 2; i++)
        qml_attention_sdpa_destroy(d->pf_sdpa_few[i]), qml_attention_sdpa_destroy(d->pf_sdpa_sink_few[i]);
    for (void * p : { d->mla_lb, d->mla_kx, d->mla_vx, d->mla_qx, QML_PTR_CAST(void *, d->mla_kn), QML_PTR_CAST(void *, d->mla_vn), QML_PTR_CAST(void *, d->mla_o) })
        cudaFree(p);
    for (void * p : { d->kvf, QML_PTR_CAST(void *, d->kvf_blk), QML_PTR_CAST(void *, d->kvf_tab) })
        cudaFree(p);
    qml_tensor_moe_small_destroy(d->small);
    qml_tensor_moe_mma_destroy(d->sm_mma);
    qml_tensor_moe_mma_destroy(d->pf_qmma);
    qml_tensor_dense_destroy(d->dec_dense);
    qml_tensor_dense_destroy(d->dec_dense2);
    for (void * p : d->dec_ab)
        cudaFree(p);
    for (void * p : d->dec_sh)
        cudaFree(p);
    cudaFree(d->sh_gu);
    for (void * p : d->dec_qkv)
        cudaFree(p);
    for (void * p : { QML_PTR_CAST(void *, d->sm_ids), QML_PTR_CAST(void *, d->sm_w), QML_PTR_CAST(void *, d->sm_lg), QML_PTR_CAST(void *, d->sm_act), QML_PTR_CAST(void *, d->sm_sum) })
        cudaFree(p);
    qml_tensor_moe_destroy(d->pf_bmoe);
    qml_tensor_gemm_plan_destroy(d->pf_route);
    qml_tensor_dense_destroy(d->pf_hc);
    cudaFree(d->hc_wbf);
    qml_tensor_gemm_plan_destroy(d->pf_shg);
    if (d->st)
        cudaStreamDestroy(d->st);
    delete d;
}

//------------------------------------------------------------
//Func : qml_runner_hand_in
//qml_serve --gpus: the next call's hidden rows come from the GPU before (a runner whose layer_first is not 0): rows of E fp32
//values on device, ready at the event; the call copies them over NVLink on its stream after waiting for it
//  in: d; h — the rows (the other runner's qml_runner_hand_out); device — their GPU; ready — their event (or NULL)
// out: none
//------------------------------------------------------------
void qml_runner_hand_in(qml_runner_t * d, const float * h, int32_t device, void * ready)
{
    if (d)
        d->in_h = h, d->in_h_dev = device, d->in_ev = QML_PTR_CAST(cudaEvent_t, ready);
}

//------------------------------------------------------------
//Func : qml_runner_set_taps
//------------------------------------------------------------
qml_status_t qml_runner_set_taps(qml_runner_t * d, const uint32_t * layers, uint32_t n, float * out, uint32_t max_rows)
{
    if (!d)
        return QML_ERR_INVALID_ARG;
    for (uint32_t k = 0; k < n; k++)
        if (layers[k] >= d->m.n_layer || d->m.wide_n || (d->m.mhc_n && !d->m.mhc_rank))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXEC, QML_E_INVALID_ARG), "layer taps: layer %u of %u (not with this residual)", layers[k], d->m.n_layer);
    d->tap_layers.assign(layers, layers + n);
    d->tap_out = n ? out : nullptr, d->tap_rows = n ? max_rows : 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_runner_hand_out
//qml_serve --gpus: a runner before the last GPU's hidden rows after its last call (the decode step's h or the prefill pass's
//pf_h, rows in the call's order) and the event they are ready at; Mistral 5's prefill rows stay until the pass after the next
//  in: d; prefill — 1: of a prefill pass; ready (out) — the event
// out: the rows (device memory of the runner's GPU), or NULL
//------------------------------------------------------------
const float * qml_runner_hand_out(const qml_runner_t * d, int prefill, void ** ready)
{
    if (!d)
        return nullptr;
    if (ready)
        *ready = QML_PTR_CAST(void *, prefill ? d->pf_out_ev[d->pf_out_at] : d->out_ev);
    if (d->m.mhc_n)                                              // multi-stream residual: the streams [rows][mhc_n][E] (a pass's: bf16 with hc_bf)
        return prefill ? d->pf_mb.x : d->mb.x;
    return d->m.wide_n ? (prefill ? (d->pf_s2 ? d->pf_s2 : d->pw.s) : d->wd.s) : prefill ? d->pf_h : d->h;   // Mistral 5: the streams [rows][wide_n][E]
}
