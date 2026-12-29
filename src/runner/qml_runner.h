// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// runner/qml_runner.h — runner library (libqml_runner): a decode step (every sequence one
// token) run on the kernel libraries (qml_tensor, qml_attention, qml_device) as one CUDA graph per number of sequences that the
// executor captures and keeps. The step's tokens, slots and positions go to the device before each launch, so the same
// graph serves every context length.
//
// Stage 1: standard layers (llama, qwen2, qwen3, qwen3moe): RMS norms, Q / K / V (optional biases), head norms, RoPE
// (NEOX or pairs, frequency factors), causal attention over the KV pool, output projection, dense SwiGLU FFN or softmax /
// sigmoid-gated experts, final norm, logits.

#pragma once

#include "qml/qml_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------
//Type : qml_runner_w_t — one weight as loaded on the device (GGUF blocks or fp32), data NULL when the model has none
//------------------------------------------------------------
typedef struct
{
    int          type;                 // QML_TENSOR_T_* (= the GGUF type number)
    const void * data;
    uint64_t     nb1, nb2;             // row stride, matrix stride (experts) in bytes
    uint32_t     ne0, ne1, ne2;        // values per row, rows, matrices
} qml_runner_w_t;

//------------------------------------------------------------
//Type : qml_runner_layer_t — the weights and KV place of one layer
//------------------------------------------------------------
typedef struct
{
    qml_runner_w_t   attn_norm, wq, wk, wv, wo;
    qml_runner_w_t   q_norm, k_norm;                  // head RMS norm weights (qwen3), or none
    qml_runner_w_t   q_norm_hw, k_norm_hw;            // RoPE THW (SenseNova U1): the second half of each head normed apart with these
                                                   //   [D / 2] weights, q_norm / k_norm the first half ([D / 2]); none: one norm
    qml_runner_w_t   bq, bk, bv;                      // projection biases (qwen2), or none
    qml_runner_w_t   ffn_norm;
    qml_runner_w_t   attn_post_norm, ffn_post_norm;   // RMS norms of the attention and FFN outputs before the residual add (Gemma 3),
                                                   //   or none
    qml_runner_w_t   w_gate, w_up, w_down;            // dense FFN (none on expert layers)
    qml_runner_w_t   gate_inp, gate_inp_b, exp_probs_b;   // router, its bias, the selection bias
    qml_runner_w_t   gate_exps, up_exps, down_exps;   // experts [n_expert][F][E], down [n_expert][E][F]
    const float * rope_freqs;                      // [n_rot / 2] frequency factors on the device, or NULL
    uint64_t      k_off, v_off;                    // the layer's K / V bytes within a KV row; a layer without wk writes no KV and
                                                   //   reads the K / V there (and its ring_k / ring_v), written by an earlier
                                                   //   layer (Gemma 4 shared KV)
    qml_runner_w_t   bo;                              // output projection bias (gpt-oss), or none
    qml_runner_w_t   sinks;                           // [HQ] sink logits (gpt-oss), or none
    qml_runner_w_t   gate_exps_b, up_exps_b, down_exps_b;   // expert biases [n_expert][F] / [n_expert][E] (gpt-oss), or none
    uint32_t      swa;                             // 1: sliding-window layer (qml_runner_model_t.window)
    void *        ring_k, * ring_v;                // a sliding-window layer's ring (K rows, V rows: slot s row r at + (s R + r) ring_rb,
    uint64_t      ring_rb;                         //   ring_rb the bytes between two entries, at least a row), NULL: its KV is in the pool
    // recurrent layer (gated delta net, Qwen3.5): no attention weights or KV; qml_runner_model_t.rec gives the shapes
    uint32_t      rec;                             // 1: this layer is a gated delta net
    qml_runner_w_t   ssm_qkv, ssm_z;                  // input projections [ch][E] (Q | K | V before the conv), [d_inner][E] (output gate)
    qml_runner_w_t   ssm_alpha, ssm_beta;             // [Hv][E] each
    qml_runner_w_t   ssm_conv1d;                      // f32 [ch][K]
    qml_runner_w_t   ssm_dt_b, ssm_a;                 // f32 [Hv] each (a = -exp(A_log) as stored)
    qml_runner_w_t   ssm_norm;                        // f32 [Sv] gated RMS norm weight
    qml_runner_w_t   ssm_out;                         // [E][d_inner]
    float *       conv_state;                      // device [n_slots][ch][K - 1]
    float *       ssm_state;                       // device [n_slots][Hv][Sv][Sv] of bf16 values (qml_tensor_gdn_t.state_type)
    // shared expert beside the experts (qml_runner_model_t.shared_expert): the FFN norm's rows through gate / up [Fs][E],
    // SwiGLU, down [E][Fs]; with sigmoid_gate times sigmoid(x . sh_gate_inp) ([1][E]); added with the experts' sum
    qml_runner_w_t   sh_gate_inp, sh_gate, sh_up, sh_down;
    // Gemma 4: each layer kind's own attention shape and RoPE, the layer's output scale
    uint32_t      D, HKV, n_rot;                   // head width, KV heads, rotated dims of this layer (0: qml_runner_model_t's)
    float         theta_scale;                     // its RoPE freq_base ^ (-2 / n_rot) (0: the model's, by swa)
    qml_runner_w_t   out_scale;                       // f32 [1]: the layer's output (h after the FFN) times this, or none
    // deepseek2 latent attention (qml_runner_model_t.mla_lat): Q from wq, or from wq_a, its RMS norm q_a_norm and wq_b; the latent |
    // rope part from wkv_a, the latent RMS-normed by kv_a_norm; each head's nope part of Q into the latent through wk_b
    // [HQ][lat][nope], each head's attention output (latent) to its V through wv_b [HQ][dv][lat]; wkv_b: attn_kv_b as loaded
    // when k_b / v_b were split from it ([HQ][nope + dv][lat]: each head's K rows from the latent, long prefill sequences)
    qml_runner_w_t   wq_a, q_a_norm, wq_b;
    qml_runner_w_t   wkv_a, kv_a_norm;
    qml_runner_w_t   wk_b, wv_b, wkv_b;
    // per-layer embedding (Gemma 4 E2B / E4B, qml_runner_model_t.n_embd_per_layer): after the FFN's residual add,
    // h += norm(ple_proj (gelu(ple_inp_gate h) * the layer's per-layer input)) with the RMS norm weight ple_post_norm, before
    // the output scale
    qml_runner_w_t   ple_inp_gate;                    // [P][E]
    qml_runner_w_t   ple_proj;                        // [E][P]
    qml_runner_w_t   ple_post_norm;                   // f32 [E]
    // Gemma 4 dense FFN and experts in one layer (26B-A4B; qml_runner_model_t.moe_act 2): from h after attention, the dense FFN
    // of the ffn_norm rows normed by ffn_post_norm_1; the experts of the ffn_pre_norm_2 rows, chosen by the router of the RMS-normed
    // rows times gate_inp_s / sqrt(E), each selected expert's weight times its down_exps_s, normed by ffn_post_norm_2; their sum
    // normed by ffn_post_norm, h += it
    qml_runner_w_t   ffn_pre_norm_2, ffn_post_norm_1, ffn_post_norm_2;   // f32 [E] each
    qml_runner_w_t   gate_inp_s;                      // f32 [E]
    qml_runner_w_t   down_exps_s;                     // f32 [n_expert], or none
    // gated delta net with a decay per key channel (Raon-1 RDA, qml_runner_model_t.rec.decay_rank): the decay's input through
    // ssm_decay_a [rank][E] and ssm_decay_b [Hk S][rank] (no ssm_alpha), the write gate's ssm_write [Hv][E]; ssm_qkv holds the Q,
    // K, V projections stacked, ssm_conv1d their convs, ssm_dt_b [Hk S], ssm_z the sigmoid output gate
    qml_runner_w_t   ssm_decay_a, ssm_decay_b, ssm_write;
    // a latent attention layer's output gate (Raon-1): each head's V output times sigmoid(attn_gate x), [HQ dv][E], or none
    qml_runner_w_t   attn_gate;
    // multi-stream residual (qml_runner_model_t.mhc_n): the selector of the site before attention and of the site before the
    // FFN: weights [n][n E], [n][n E], [(n - 1)^2][n E], f32 biases [n], [n], [(n - 1)^2], f32 [1] scales and mix value
    struct
    {
        qml_runner_w_t w_pre, w_post, w_res, b_pre, b_post, b_res, s_pre, s_post, s_res, mix;
        // gated kind (qml_runner_model_t.mhc_rank; Qwen4): the norm per stream f32 [n E], down BF16 [rank][n E], up BF16 [n E][rank],
        // inject BF16 [n][n E] (qml_tensor_mhc_t kind QML_TENSOR_MHC_GATED); the selector fields above are none
        qml_runner_w_t norm, down, up, inj;
    }             mhc_attn, mhc_ffn;
    // per-layer embedding of kind QML_TENSOR_PLE_NGRAM (qml_runner_model_t.ple_kind; Qwen4, the layers of ple_layer_mask, before the attention
    // site): hashed tables [rows][dim], key [n E][ple_dim], value [E][ple_dim], f32 norms per stream [n E], f32 depthwise conv
    // [n E][K]; device: the slots' conv history [n_slots][n E][(K - 1) ple_ngram] and id history [n_slots][ple_ngram - 1], the
    // multipliers [ple_ngram] and the tables' sizes and first rows [(ple_ngram - 1) ple_heads] (int64); none on other layers
    qml_runner_w_t   ple_table, ple_key, ple_value, ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv;
    float *          ple_conv_state;
    int32_t *        ple_hist;
    const int64_t *  ple_mult;
    const int64_t *  ple_sizes;
    const int64_t *  ple_offs;
    // attention indexer (Qwen4 QSA): Q | K BF16 [(heads + 1) dim][E], f32 norms [dim]
    qml_runner_w_t   idx_qk, idx_q_norm, idx_k_norm;
    // attention indexer (Mistral 5, with idx_k_norm; qml_runner_model_t.idx_topk): Q [heads 128][E] of the layer-normed input
    // (idx_in_norm, its bias; f32 [E]), K [128][E] and the heads' weights [heads][E] of the input itself, the key norm's bias f32
    // [128]; where the key is in the token row (after the V row)
    qml_runner_w_t   idx_q_b, idx_k, idx_weights, idx_k_norm_b, idx_in_norm, idx_in_norm_b;
    uint64_t         idx_off;
    // reasoning-effort steering (Raon-1 mini): f32 [E] as loaded; the FFN output gets it times steer_alpha, or times
    // steer_alpha_off for a sequence with think_off (used when qml_runner_model_t.steer_alpha is set), or none
    qml_runner_w_t   steer;
    // 1: ple_table.data is host memory the GPU does not read (the model file's mapping, qml_serve
    // --ple-host file): the rows' table rows are gathered by the host (qml_tensor_ple_host_t); 2 (qml_serve
    // --expert-host hybrid): the same with a row cache, the mapping's pages let go after each gathering
    // (qml_tensor_ple_host_t.fd)
    uint8_t          ple_table_host;
    // Amazon Ergo: the residual blend's weights f32 [E] as loaded (attention, FFN): h = sigmoid(w) branch
    // + sqrt(1 - sigmoid(w)^2) h after the branch's post norm. qml_runner_open folds sigmoid(w) into the runner's copy of
    // attn_post_norm / ffn_post_norm and keeps sqrt(1 - sigmoid(w)^2) here, so h = h * res + the post-normed branch per
    // channel; each routed expert's output RMS norm weight [n_expert][E]
    qml_runner_w_t   res_attn, res_ffn;
    qml_runner_w_t   exp_out_norm;
    // the layer's kinds (qml_runner_attn_kind_t, qml_runner_ffn_kind_t, qml_runner_mix_kind_t): the
    // runner's ops tables by kind. 0 (STD / DENSE / PLAIN) is filled by qml_runner_create from the layer's weights and the
    // model's fields (rec, mla_lat, gate_exps, ffn_pre_norm_2, ergo, mhc_n); another value is kept as the caller set it
    uint8_t          attn_kind, ffn_kind, mix_kind;
    // NVFP4 experts: f32 [3][n_expert] global scales of gate, up and down (the model's ffn_gscale_exps;
    // the gate and up sums times them in the expert kernels, qml_tensor_moe_dec_t.exp_gscale), or none. Its down row is also
    // down_exps_s (each selected expert's weight times it)
    qml_runner_w_t   gscale_exps;
    // Mistral 5 (mix kind wide): the residual's factors f32 [3][n] (reads: mixer, FFN, MoE shortcut), [2][n] (writes and
    // retains: mixer, FFN); the latent MoE's projections [latent][E] (down) and [E][latent] (up), the experts' sum norm f32 [latent],
    // the shortcut read's norm f32 [E]. A gated delta product block (attn kind gdp) reads wq / wk / wv, ssm_conv1d (q | k | v),
    // ssm_alpha (decay), ssm_beta ([Hv][steps]), ssm_a, ssm_dt_b, ssm_norm f32 [Hv Sv], ssm_z, ssm_out, conv_state and ssm_state
    // (fp32 [Hv][Sv][Sk])
    qml_runner_w_t   wide_read, wide_write, wide_retain;
    qml_runner_w_t   latent_down, latent_up, latent_norm, shortcut_norm;
    // Nemotron-H Mamba2 (attn kind mamba2): ssm_z, ssm_qkv and ssm_alpha are the z, x B C and dt rows of the input projection; the
    // conv's bias f32 [ch], the skip factor f32 [Hv]; ssm_norm f32 [Hv P] (per group of channels); ssm_state fp32 [Hv][P][S]
    qml_runner_w_t   ssm_conv1d_b, ssm_d;
} qml_runner_layer_t;

//------------------------------------------------------------
//Type : qml_runner_attn_kind_t, qml_runner_ffn_kind_t, qml_runner_mix_kind_t — the parts of a layer: each kind is one
//ops table of the runner (qml_runner_attn_ops and the others in qml_runner.cpp)
//------------------------------------------------------------
typedef enum
{
    QML_RUNNER_ATTN_STD = 0, // attention over the KV pool (Q / K / V projections, RoPE, the attention kernel, output projection)
    QML_RUNNER_ATTN_MLA = 1, // latent attention (deepseek2)
    QML_RUNNER_ATTN_GDN = 2, // gated delta net (recurrent: Qwen3.5 / Qwen3-Next / Qwen4 / Raon-1)
    QML_RUNNER_ATTN_GDP = 3, // gated delta product (Mistral 5: keys and values in steps, a block of mix kind wide)
    QML_RUNNER_ATTN_MAMBA2 = 4, // Mamba2 selective state space (Nemotron-H)
} qml_runner_attn_kind_t;
typedef enum
{
    QML_RUNNER_FFN_DENSE = 0, // dense FFN
    QML_RUNNER_FFN_MOE   = 1, // routed experts (and a shared expert)
    QML_RUNNER_FFN_G4    = 2, // Gemma 4: MLP + experts
    QML_RUNNER_FFN_ERGO  = 3, // Amazon Ergo
    QML_RUNNER_FFN_LATENT_MOE = 4, // Mistral 5: routed experts in a latent width with a shared expert (mix kind wide)
    QML_RUNNER_FFN_RELU2_MOE = 5, // Nemotron-H: ReLU^2 experts without a gate and a gate-less shared expert, or no FFN (the layer's end)
} qml_runner_ffn_kind_t;
typedef enum
{
    QML_RUNNER_MIX_PLAIN = 0, // one residual stream
    QML_RUNNER_MIX_MHC   = 1, // multi-stream residual (hyper-connections)
    QML_RUNNER_MIX_WIDE  = 2, // Mistral 5's wide residual: a block's reads and writes of the streams (the whole block in one function)
} qml_runner_mix_kind_t;

//------------------------------------------------------------
//Type : qml_runner_model_t — what the decode path needs of a loaded model and its KV pool
//------------------------------------------------------------
typedef struct
{
    uint32_t                n_layer, n_embd, n_vocab;
    uint32_t                HQ, HKV, D, n_rot;     // query heads, KV heads, head width (128 or 256), rotated dims
    float                   eps;                   // RMS norm epsilon
    int                     neox;                  // RoPE pairs (k, k + n_rot / 2); 0: (2 k, 2 k + 1)
    float                   theta_scale, freq_scale;   // freq_base ^ (-2 / n_rot), RoPE frequency scale
    float                   theta_scale_swa, freq_scale_swa;   // the same for the sliding-window layers (Gemma 3: base 10,000
                                                   //   unscaled), 0: as the others
    float                   kq_scale;              // attention score scale
    uint32_t                n_expert, top_k;       // expert layers: experts, selected per token (0: dense model)
    uint32_t                gating, norm_topk;     // qml_tensor_moe_gating_t; 1: selected weights normalized
    float                   w_scale;               // expert weights scale (0 or 1: none)
    qml_runner_w_t             tok_embd, out_norm, output;
    const qml_runner_layer_t * layers;                // [n_layer + mtp_layers]
    void *                  pool;                  // KV pool base (f16 rows): slot s row p of layer l at pool + s span + p bpt + k_off
    uint64_t                pool_bytes, span, bpt;
    uint32_t                n_slots, max_rows;     // slots, KV rows a slot holds
    uint32_t                moe_em_min_s;          // MoE expert-major from this many sequences in a step (tensor
                                                   // moe_em_min_s), 0 = never
    uint32_t                window;                // sliding window of the swa layers (keys p - window < k <= p)
    uint32_t                ring;                  // rows of a sliding-window ring per slot (row = position mod ring), 0 = none
    float                   mscale;                // RoPE magnitude (YaRN with the range as computed), 0 or 1 = none
    uint32_t                moe_act;               // 0 SwiGLU, 1 gpt-oss SwiGLU (act_alpha, act_limit), 2 GELU (tanh form) gate (Gemma 4),
                                                   //   3 SiTU-GLU (Raon-1 mini: act_beta, act_value_beta), 4 ReLU^2 of up, no gate (Amazon Ergo)
    float                   act_alpha, act_limit;
    uint32_t                mv_mma_min_s;          // int8 matmuls on tensor cores from this many sequences (tensor
                                                   // mv_mma_min_s), 0 = never
    uint32_t                mv_mma_order;          // 0: the dp4a order (the same bits); 1: the tensor-core path's own order
    const uint32_t *        blk;                   // identity blocks: device [n_slots][blk_per_slot]
    uint32_t                blk_per_slot;          //   pool row of the first of each 256 positions of a slot, or NULL: slot spans
    uint32_t                attn_split_wide;       // decode attention in the split-wide definition (sm100_attn's bits; set with
                                                   //   qml_runner_prefill: attention agrees between the two paths, the matmuls not
                                                   //   yet: bf16 tensor cores in prefill, int8 dp4a in decode)
    uint32_t                q_gate;                // 1: Q projections are [HQ][2][D] (query, output gate: o times sigmoid(gate))
    struct
    {
        uint32_t            K, Hk, Hv, S;          // conv width, key heads, value heads, head dim (Sk = Sv)
        uint32_t            head_map;              // qml_tensor_gdn_t.head_map
        uint32_t            decay_rank;            // > 0: a decay per key channel through ssm_decay_a / ssm_decay_b (Raon-1 RDA),
                                                   //   separate write gate, sigmoid output gate
        float               floor;                 // its log decay's lower bound (negative)
        uint32_t            gate_sigmoid;          // 1: the gated norm's output gate is sigmoid(z), not silu(z) (Qwen4; Raon-1 RDA
                                                   //   has it through decay_rank)
    }                       rec;                   // recurrent layers' shapes (layers with rec = 1), zero without
    uint32_t                shared_expert;         // model spec exec.shared_expert: 0 none, 1 plain, 2 sigmoid_gate
    uint32_t                ffn_act;               // dense FFN and shared expert: 0 SwiGLU, 1 GELU (tanh form) gate (Gemma 3), 2 SiTU-GLU
                                                   //   (Raon-1 mini, act_beta / act_value_beta), 3 ReLU^2 of up, no gate (Amazon Ergo)
    float                   embd_scale;            // token embedding rows times this (Gemma 3: sqrt(n_embd)), 0: 1
    int32_t                 sections[4];           // interleaved M-RoPE sections (Qwen3.5), all 0 without: rows with h / w
                                                   //   positions (qml_runner_rows_t.pos_hw) need them
    uint32_t                v_norm;                // 1: V head rows RMS-normed without a weight (Gemma 4); a layer without a V
                                                   //   projection takes V from its K projection (before the K norm and RoPE)
    float                   logit_softcap;         // logits = cap tanh(logits / cap) (Gemma 4: 30), 0: none
    uint32_t                mla_lat, mla_nope, mla_dv;   // latent attention (deepseek2 MLA): latent width (the K row is latent | n_rot
                                                   //   rope part, D = mla_lat + n_rot, one KV head, V = the latent), each head's Q nope
                                                   //   width, V width per head; 0: none
    // per-layer embeddings (Gemma 4 E2B / E4B): each token's per-layer inputs [n_layer][P] = (ple_tok_embd row times sqrt(P) +
    // RMS norm (ple_proj_norm) of each P part of ple_model_proj (embedding row) / sqrt(n_embd)) / sqrt(2)
    uint32_t                n_embd_per_layer;      // P, 0: none
    qml_runner_w_t          ple_tok_embd;          // [n_vocab][n_layer P]
    qml_runner_w_t          ple_model_proj;        // [n_layer P][n_embd]
    qml_runner_w_t          ple_proj_norm;         // f32 [P]
    uint32_t                mrope;                 // with sections: 0 interleaved M-RoPE, 1 M-RoPE in sections (Qwen2-VL)
    uint32_t                n_expert_groups;       // expert groups (DeepSeek-V3 group-limited routing), 0 / 1: none
    uint32_t                n_group_used;          //   groups kept per token
    uint32_t                dec_bf16_mma;          // 1: BF16 weights of decode steps on bf16 tensor cores (tensor
                                                   // dec_bf16_mma, QML_DEC_BF16_MMA)
    uint32_t                dec_overlap;           // 1: qml_runner_step_tokens queues the next step ahead (tensor dec_overlap,
                                                   // QML_DEC_OVERLAP); the caller backs one KV row past each sequence's
                                                   // row of the step, three for an MTP check (the next check's rows: two on
                                                   // where the draft holds, its draft one more). Not with a sliding-window
                                                   // ring; with MTP layers only MTP checks; a model with recurrent or n-gram
                                                   // states only with rs_half (three parts with MTP layers)
    uint32_t                batch_invariant;       // 1: every sum in one fixed order; 0: passes and decode steps take faster kernels whose
                                                   // sums run in any order (qml_engine_params_t.batch_invariant)
    const qml_runner_layer_t * layers_gen;         // [n_layer] generation layers (MoT generation weights, SenseNova U1) with their final
    qml_runner_w_t          out_norm_gen;          //   norm: a prefill pass of sequences with qml_runner_pass_seq_t.gen 1 runs on them; NULL: none
    float                   theta_scale_hw;        // RoPE THW: rows with h / w positions (qml_runner_rows_t.pos_hw) turn the head dims past
                                                   //   n_rot as two quarters (h, then w; NEOX pairs in each) by freq_base_hw ^ (-2 k /
                                                   //   quarter); text rows of such a model have h = w = 0. 0: none
    const int32_t *         eog_ids;               // [n_eog] end-of-generation ids a sequence with qml_runner_seq_t.ignore_eog draws
    uint32_t                n_eog;                 //   without (copied at create); NULL / 0: such a sequence is refused
    uint32_t                max_graphs;            // decode step graphs kept, the least recently used dropped past it (0 -> 64;
                                                   // qml_engine_params_t.graph_cache)
    uint32_t                weight_cache_mb;       // GPU memory (MiB) for the BF16 form of quantized weights of the prefill weight
                                                   // matmuls, kept after the first conversion (0: converted at every call;
                                                   // qml_engine_params_t.weight_cache_mb)
    uint32_t                kv_dtype;              // qml_dtype_t of the pool's K and V rows (qml_engine_params_t.kv_dtype_k / kv_dtype_v).
                                                   // QML_DTYPE_I8: codes and scales (qml_tensor_rope_kv_t.kv_dtype); decode attention on the
                                                   // device kind's attn_dev, prefill attention on f16 rows made of the pass's sequences
                                                   // per layer (qml_tensor_kv_f16); qml_runner_supported names the models taken. Any
                                                   // other value: f16 rows
    uint32_t                mhc_n;                 // multi-stream residual (Raon-mHC): streams, 0 = one hidden state. The streams
                                                   //   hold the residual; h is each site's branch input and what the branch adds
    float                   mhc_post_factor, mhc_eps;   // the write-back gate's factor, the selector's RMS epsilon
    float                   steer_alpha;           // the default reasoning effort's factor of the layers' steer vectors; 0 = none (steer
                                                   //   not added)
    float                   steer_alpha_off;       // the factor for a sequence with think_off (0: steer_alpha)
    float                   act_beta, act_value_beta;   // SiTU-GLU limits (moe_act 3, ffn_act 2; Raon-1 mini): act_beta tanh(g / act_beta)
                                                   //   sigmoid(g) times act_value_beta tanh(u / act_value_beta)
    // gated multi-stream residual (Qwen4): the rank (0 = Raon-mHC when mhc_n is set) and the final read of the streams into the hidden
    // state (norm f32 [n E], down, up; the model has no final norm)
    uint32_t                mhc_rank;
    struct
    {
        qml_runner_w_t norm, down, up;
    }                       mhc_out;
    // per-layer embedding: 0 (the token kind: n_embd_per_layer) or QML_TENSOR_PLE_NGRAM (the model's QML_PLE_NGRAM) with the n-gram size and
    // tables per order
    uint32_t                ple_kind, ple_ngram, ple_heads;
    int32_t                 ple_eos;               // QML_TENSOR_PLE_NGRAM: the id that ends an n-gram's history (a reset slot's history)
    // MTP (multi-token prediction): mtp_layers layers after the stack (layers[n_layer .. n_layer + mtp_layers - 1], attention with
    // KV of their own). A decode step with sampling then also proposes each row's next token: streams_i = fc_hidden(norm_hidden(the
    // stack's last streams))_i + fc_embd(norm_embd(embedding of the token just chosen)), the MTP layer at the row's position, its
    // final read (out), the output layer, the largest logit
    uint32_t                mtp_layers;
    struct
    {
        qml_runner_w_t fc_embd, fc_hidden;          // [E][E] each
        qml_runner_w_t norm_embd, norm_hidden;      // f32 [E], [n E] (one RMS over all streams)
        struct
        {
            qml_runner_w_t norm, down, up;
        }              out;                         // as mhc_out
    }                       mtp;
    // recurrent and n-gram states in two parts (needed by MTP and by dec_overlap on such a model): the state pools (conv_state,
    // ssm_state, ple_hist, ple_conv_state) hold 2 n_slots rows, a slot's state at row slot + n_slots rs_half[slot]. A decode
    // step reads that part and writes the other one; the runner sets rs_half[slot] to it when the step's row is kept (a dropped
    // step queued ahead or a dropped MTP draft leaves the state where it was, no copy). MTP layers with dec_overlap (and no
    // n-gram states): three parts (3 n_slots rows, rs_half 0 .. 2); an MTP check writes the state after its token row and after
    // its draft row to the two parts its slot does not read, so a check queued ahead and dropped leaves the state where it was.
    // Host [n_slots] (the exec's), or NULL: one row a slot, written in place
    uint8_t *               rs_half;
    // with rs_half: the rows of one sequence a decode step may hold (a drafter's check: its token and
    // proposals at consecutive rows, qml_runner_step_tokens). The pools then hold rs_rows + 1 parts, the state after each row
    // in the parts after the one read, and rs_half goes to the one after the last row kept. 0: one row a sequence
    uint32_t                rs_rows;
    const int32_t *         ban_ids;               // [n_ban] ids a sequence with qml_runner_seq_t.ban draws without (the tokens of a
    uint32_t                n_ban;                 //   script kept out of the answer, qml_sampling_params_t.block_char_china; copied at create);
                                                   //   NULL / 0: such a sequence draws from every id
    // --expert-host: the experts' tensors are in host memory the GPU reads; the runner keeps a device
    // cache of them (one set of slots for every MoE layer, LRU on the device: qml_tensor_moe_dec_t.cache_slot) in the device
    // memory free at the end of qml_runner_create less this many bytes (its later prefill buffers). 0: none
    uint64_t                expert_keep_bytes;
    // with expert_keep_bytes: rows of the longest prefill pass; the pass buffers are allocated for them
    // before the cache, and the cache leaves expert_keep_bytes free past them (what later passes take beyond those buffers:
    // workspaces, plans). 0: the buffers grow pass by pass, the cache leaves expert_keep_bytes for all of it
    uint32_t                expert_keep_rows;
    // MTP layers of a model without the gated multi-stream residual (Qwen3.5 MoE GGUF with its
    // next-token prediction layer): the input is fc_hidden(norm_hidden(the stack's output after out_norm)) + fc_embd(norm_embd(
    // embedding)) and the final read this RMS norm before the output layer (mtp.out unused); data NULL with mhc_rank
    qml_runner_w_t          mtp_norm_out;
    // with expert_keep_bytes: at least this many bytes of the expert cache's last slots can be lent
    // (qml_runner_expert_lend: their device memory freed for another user, the vision encoder, and taken back); 0: none
    uint64_t                expert_lend_bytes;
    // ban_ids[0 .. n_ban_first - 1]: the ids a sequence with qml_runner_seq_t.ban 2 draws without (the
    // kana of block_char_china 2)
    uint32_t                n_ban_first;
    // with expert_keep_rows: 1 — the prefill buffers are measured at create and freed; their bytes join the
    // lendable part of the expert cache, which a prefill pass borrows (its buffers grow in it) and the next decode step takes
    // back (the buffers freed again); 0: the buffers stay allocated beside the cache; 2 (qml_serve
    // --expert-host hybrid): as 1 only when the device memory left past the buffers would hold fewer cache slots than one decode
    // step's experts (max_seqs top_k: a small GPU, RTX 4070 Laptop 8 GB: 0 slots, every expert read over PCIe), else as 0
    uint8_t                 expert_lend_pass;
    // ban_ids[n_ban_first .. n_ban_first + n_ban_simplified - 1]: the simplified-only Han ideographs
    // (qml_runner_seq_t.ban 3: with the kana before them, 4: alone)
    uint32_t                n_ban_simplified;
    // ban_ids[n_ban - n_ban_other .. n_ban - 1]: the tokens of the other letter scripts, which a sequence
    // with flag 8 of qml_runner_seq_t.ban draws without (qml_sampling_params_t.block_char_other); the ranges of ban 1 - 4 are
    // in the first n_ban - n_ban_other
    uint32_t                n_ban_other;
    // --expert-host-cpu: with expert_keep_bytes, CPU threads that compute the experts the device cache lacks
    // (qml_runner_cpu.h; 0: none), and the host arena the experts' tensors are in (host address and size: the tensors' data
    // are its device addresses, mapped)
    uint32_t                expert_cpu;
    const uint8_t *         host_arena, * host_arena_dev;
    uint64_t                host_arena_bytes;
    // 1: Amazon Ergo layers (model spec exec.layer ergo): the residual blend (qml_runner_layer_t res_attn /
    // res_ffn), the FFN of ergo_ffn (ReLU^2 dense first layer, ReLU^2 shared expert normed by ffn_post_norm_1, the experts'
    // outputs normed by exp_out_norm, moe_act 4), no fused plan paths
    uint32_t                ergo;
    // qml_serve --gpus: this runner's layers [layer_first, layer_end) (layer_end 0 = n_layer; the others
    // left out). Past the first GPU the hidden rows come in from the GPU before (qml_runner_hand_in) instead of the embedding;
    // before the last a call ends after its layers (no final norm, logits or sampling; qml_runner_hand_out)
    uint32_t                layer_first, layer_end;
    // qml_serve --expert-peer: 1 + the GPU that copies half of this runner's expert cache copies over its
    // own PCIe (qml_tensor_moe_peer_copy; it writes them here over NVLink); 0 = this GPU copies them all
    uint32_t                expert_peer;
    // --expert-host exclusive tiers (the experts do not fit in host memory): 0 = as before (the host arena
    // holds every expert, the device cache copies of some). Else the host arena holds this many RAM slots instead: the MoE layers'
    // gate_exps / up_exps / down_exps data are the RAM slots' pools (one for each kind, slot r at r times the tensor's nb2; every
    // cached layer's experts the same size), and every expert is either in a device cache slot or in a RAM slot, swapped on use
    // (qml_tensor_moe_dec_t.cache_ram). The experts go in by qml_runner_expert_put after qml_runner_create. One GPU, not with
    // expert_cpu, expert_peer or lendable slots
    uint32_t                expert_ram_slots;
    // --expert-host hybrid, experts larger than the host budget and the GPU together: above 0 = the MoE layers' gate_exps / up_exps /
    // down_exps data are host addresses in the model file's mapping (pageable; the device never reads them). The device cache
    // (more slots than n_expert) gets every expert a call uses: after the cache step the host reads the listed experts from
    // the file into a pinned stage and the copy takes them from there (qml_tensor_moe_dec_t.cache_fetch); the
    // stage keeps this many experts (a layer's at least), the ones used last. Prefill passes run
    // their experts on the decode kernel's pieces. One GPU, not with expert_cpu, expert_peer or the GPU / RAM tiers
    uint32_t                expert_file;
    // Mistral 5 (layers of mix kind wide): the residual's streams (0: none), the final read's factors f32 [wide_n], the gated
    // delta product's steps a token, the clamped ReLU^2's limit (relu(c tanh(x / c))^2), the log decay's lower bound
    uint32_t                wide_n;
    qml_runner_w_t          wide_out;
    uint32_t                gdp_steps;
    float                   act_clamp;
    float                   gdp_floor;
    uint32_t                bias_score;     // latent MoE: the routing bias added to sigmoid(logit) (Nano; 0: to the logit)
    // Mistral 5's sparse attention: KV rows a query attends to (qml_tensor_idx_topk), the ones its layer's indexer scores highest
    // once it has more (0: every row); every attention layer then stores its key with each token
    uint32_t                idx_topk;
    // Nemotron-H (layers of attn kind mamba2): each Mamba2 head's channels (rec.Hv heads, rec.Hk groups of rec.S state channels;
    // the x part of the conv is rec.Hv * mamba_p channels), 0: none
    uint32_t                mamba_p;
} qml_runner_model_t;

//------------------------------------------------------------
//Type : qml_runner_seq_t — one sequence of a decode step
//------------------------------------------------------------
typedef struct
{
    int32_t  token;                    // input token
    uint32_t slot;                     // KV slot
    uint32_t pos;                      // KV row the token's K / V go to; it attends rows 0 .. pos
    int32_t  rope_pos;                 // RoPE position (pos plus the sequence's position delta)
    uint32_t think_off;                // 1: a request with thinking off (steering factor steer_alpha_off)
    // MTP (qml_runner_model_t.mtp_layers, qml_runner_step_tokens only): has_draft 1 = the step checks draft as the token after
    // token at row pos + 1 (every sequence of the call has one or none has)
    uint32_t has_draft;
    int32_t  draft;
    uint32_t ignore_eog;               // qml_runner_step_tokens: 1 = drawn without the model's eog_ids (ignore_eos)
    uint32_t ban;                      // qml_runner_step_tokens: 1 = drawn without the model's ban_ids (block_char_china), 2 = without
                                       //   its first n_ban_first only, 3 = without its first n_ban_first + n_ban_simplified, 4 =
                                       //   without the n_ban_simplified after the first n_ban_first; and flag 8: without
                                       //   the last n_ban_other (block_char_other)
} qml_runner_seq_t;

typedef struct qml_runner qml_runner_t;

//------------------------------------------------------------
//Func : qml_runner_supported
//  in: m — model description; why, why_len — where the reason goes when it is not (may be NULL)
// out: 1 when the decode path runs the model, 0 otherwise
//------------------------------------------------------------
QML_API int qml_runner_supported(const qml_runner_model_t * m, char * why, size_t why_len);

//------------------------------------------------------------
//Func : qml_runner_create
//buffers for steps of up to max_seqs sequences (allocated once); graphs are captured on first use of each step size. One
//step (one graph) takes QML_ATTENTION_SEQS_MAX sequences where every kernel of the model's step takes that many rows, else
//QML_TENSOR_MV_MAX_S (Qwen4 on compute capability 10.x without batch invariance: 128); a call with more runs as consecutive steps
//  in: m — model description (copied, the layer table too); max_seqs (1 .. m->n_slots); out (out)
// out: QML_OK, QML_ERR_INVALID_ARG (not supported: qml_runner_supported), QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_runner_create(const qml_runner_model_t * m, uint32_t max_seqs, qml_runner_t ** out);

//------------------------------------------------------------
//Func : qml_runner_step
//one decode step: the tokens' K / V written to their slots' rows, logits of every sequence
//  in: d; seqs, n_seqs — the step (1 .. max_seqs, slots distinct, rows already backed by the KV pool); logits (out) — host
//      [n_seqs][n_vocab]
// out: QML_OK, QML_ERR_INVALID_ARG (refused before anything ran: nothing written), QML_ERR_IO (a CUDA call failed)
//------------------------------------------------------------
QML_API qml_status_t qml_runner_step(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n_seqs, float * logits);

//------------------------------------------------------------
//Func : qml_runner_step_tokens
//qml_runner_step with the next token of every sequence chosen on the GPU (qml_tensor_sample, in the step's graph): only the
//token ids come to the host
//  in: d; seqs, n_seqs — as qml_runner_step; temperature, top_k, top_p, min_p, seed — host [n_seqs] (qml_tensor_sample_t);
//      tokens (out) — host [n_seqs]: the ids, -1 where the logits held a NaN or +inf, -3 for a sequence deferred to the
//      next step (dec_overlap: the step queued ahead had no row for it; nothing of it ran, the caller sends it again). A
//      call of more sequences than one step takes queues no step ahead. With MTP layers (m.mtp_layers) tokens is [3 n_seqs]:
//      the ids drawn at row pos; each sequence's proposal for the next call (the MTP layer's largest logit after the last
//      token it keeps); with has_draft, the id drawn at row pos + 1 when the drawn id equals the draft (the draft's row is
//      kept: two tokens), else -1 (the draft's row is dropped: its recurrent states are put back as after row pos)
// out: as qml_runner_step
//------------------------------------------------------------
QML_API qml_status_t qml_runner_step_tokens(qml_runner_t * d, const qml_runner_seq_t * seqs, uint32_t n_seqs, const float * temperature, const int32_t * top_k,
                                    const float * top_p, const float * min_p, const uint64_t * seed, int32_t * tokens);

//------------------------------------------------------------
//Func : qml_runner_step_stages
//qml_serve --gpus with the step overlap: qml_runner_step_tokens over the GPUs' runners in layer order, the sequences in one part
//a GPU, so that the GPUs compute different parts at the same time. The next step of every sequence is queued before this
//call's ids are read: its hidden rows go from GPU to GPU and its tokens from the last GPU to the first on the devices, and a
//call that brings those tokens at the next rows takes its ids. The runners are made with dec_overlap 0 and, with recurrent
//states, rs_half (one array for all of them); no sliding-window ring, n-gram states or expert cache. The caller backs one KV
//row past each sequence's row; qml_runner_step_hold on GPU 0's runner as with qml_runner_step_tokens. With MTP layers each
//sequence brings a draft (an MTP check), the runners are made with dec_overlap 1 (three state parts a slot), a part's next check
//is queued once this one's ids are on the host, and the caller backs three KV rows past each sequence's row
//  in: d — [n_gpus] the runners (GPU g's runner on device g); seqs, n_seqs; temperature, top_k, top_p, min_p, seed;
//      tokens (out) — host [n_seqs], none deferred; with MTP layers [3 n_seqs] (qml_runner_step_tokens) and a draft for each
// out: as qml_runner_step (device 0 current)
//------------------------------------------------------------
QML_API qml_status_t qml_runner_step_stages(qml_runner_t * const * d, uint32_t n_gpus, const qml_runner_seq_t * seqs, uint32_t n_seqs,
                                    const float * temperature, const int32_t * top_k, const float * top_p, const float * min_p,
                                    const uint64_t * seed, int32_t * tokens);

//------------------------------------------------------------
//Func : qml_runner_step_wait
//step overlap (qml_runner_model_t.dec_overlap): qml_runner_step_tokens queues the next step of the same sequences (one row on,
//the tokens this step chose) before it returns, and a call that matches it takes its ids; every other call of the runner
//waits for it first. A caller that frees or moves KV rows or slot memory outside the runner calls this first
//  in: d
// out: none (the runner's stream idle; the step queued ahead still serves a call that matches it: one that comes after its
//      rows were freed or moved does not)
//------------------------------------------------------------
QML_API void qml_runner_step_wait(qml_runner_t * d);

//------------------------------------------------------------
//Func : qml_runner_step_hold
//step overlap beside a prefill pass that takes the decode rows as its own (batch_invariant 0): that pass would drop the step
//queued ahead (qml_runner_prefill_out), a whole decode step computed for nothing. The caller asks here first: with a step
//queued ahead it sends only the decode rows (qml_runner_step_tokens takes their ids and queues no step after it) and sends
//the prefill sequences again with the next call, which is then one pass with nothing queued
//  in: d
// out: 1 — a step is queued ahead; the next qml_runner_step_tokens call queues no step ahead. 0 — none queued, or the step
//      queued ahead is an MTP check (the decode rows beside a prefill pass come without drafts: it serves none of them)
//------------------------------------------------------------
QML_API int qml_runner_step_hold(qml_runner_t * d);

//------------------------------------------------------------
//Type : qml_runner_pass_seq_t — one sequence of a prefill pass (its tokens follow the previous sequence's in the token list)
//------------------------------------------------------------
typedef struct
{
    uint32_t slot;                     // KV slot (one sequence per slot in a pass)
    uint32_t pos0;                     // KV row of its first token; its tokens attend rows 0 .. their own
    uint32_t n_tokens;
    int32_t  rope_pos0;                // RoPE position of its first token (pos0 plus the sequence's position delta)
    uint32_t want_logits;              // 1: the logits of its last token; 2: of every token (in the order of the sequences that
                                       //    want them, n_vocab floats per token)
    uint32_t full_attn;                // 1: each of its tokens attends all of its rows, later ones too (bidirectional:
                                       //    OpenVLA-OFT); its KV rows are written as usual
    uint32_t gen;                      // 1: on the generation layers (qml_runner_model_t.layers_gen; every sequence of the pass alike):
                                       //    a denoise pass of image generation; its KV rows are written as usual
    uint32_t think_off;                // 1: a request with thinking off (steering factor steer_alpha_off)
    uint32_t own_rows;                 // rows its request computes in all its passes together (0: this pass's n_tokens): with batch
                                       //    invariance they choose the attention kernel, not the rows a pass has room for
    uint32_t ignore_eog;               // a sequence drawn on the GPU (qml_runner_prefill_out's tokens_out): 1 = without the
                                       //    end-of-generation ids (qml_runner_model_t.eog_ids), as qml_runner_seq_t.ignore_eog
    uint32_t ban;                      // and without the ids qml_runner_seq_t.ban names
} qml_runner_pass_seq_t;

//------------------------------------------------------------
//Func : qml_runner_prefill_supported
//whether qml_runner_prefill runs the model: expert layers with softmax gating and SwiGLU, no
//biases, sinks or sliding window, attention weights the bf16 conversion takes, experts and attention on the device's
//tensor cores (device)
//  in: d; why, why_len — where the reason goes when it is not (may be NULL)
// out: 1 / 0
//------------------------------------------------------------
QML_API int qml_runner_prefill_supported(const qml_runner_t * d, char * why, size_t why_len);

//------------------------------------------------------------
//Func : qml_runner_prefill
//a prefill pass on the qml kernels, no ggml: per layer the norm, Q / K / V (qml_tensor_dense), head norms, RoPE and
//KV writes, attention in the split-wide definition (sm100_attn), output projection, router (qml_tensor_route), experts on
//tensor cores (sm100_moe_ffn); the logits of each sequence's last token. A row's bits depend only on its own tokens and
//KV rows.
//  in: d; tokens — the pass's tokens, sequence after sequence; seqs, n_seqs (<= the path's sequences, rows backed by the KV
//      pool); logits (out) — host [sequences with want_logits][n_vocab], or NULL: the pass only writes the KV rows (rebuild,
//      repair)
// out: QML_OK, QML_ERR_INVALID_ARG (refused before anything ran), QML_ERR_NO_MEMORY, QML_ERR_IO (a kernel or CUDA call
//      failed: KV rows of the pass may be written)
//------------------------------------------------------------
qml_status_t qml_runner_prefill(qml_runner_t * d, const int32_t * tokens, const qml_runner_pass_seq_t * seqs, uint32_t n_seqs, float * logits);

//------------------------------------------------------------
//Type : qml_runner_rows_t — input rows that take the place of token rows in a prefill pass (image rows of a VLA prompt)
//------------------------------------------------------------
typedef struct
{
    uint32_t      row;                 // first row of the pass it replaces
    uint32_t      n;                   // rows
    const float * data;                // host [n][n_embd] fp32
    const int32_t * pos_hw;            // host [n][2]: h and w positions of interleaved M-RoPE (image rows; NULL: none). The rows
                                       //   turn at t = the RoPE position of their first row; the sequence's later tokens of the
                                       //   pass continue at one past the largest of those positions
    uint32_t      n_deepstack;         // deepstack parts: a row of data is (1 + n_deepstack) n_embd values, part 1 + k added to the
                                       //   output of layer k (Qwen3-VL); 0 = none
    uint32_t      bidir;               // 1: the rows attend each other both ways (Gemma 3 image rows), 2: both ways on the
                                       //   sliding-window layers only, causal on the others (Gemma 4), 0: causal
} qml_runner_rows_t;

//------------------------------------------------------------
//Type : qml_runner_hidden_t — rows of a pass whose last hidden state (after the final norm) is given back
//------------------------------------------------------------
typedef struct
{
    uint32_t row;                      // first row of the pass
    uint32_t n;                        // rows
    float *  out;                      // host [n][n_embd] fp32 (out)
} qml_runner_hidden_t;

//------------------------------------------------------------
//Func : qml_runner_prefill_out
//qml_runner_prefill with replacement rows that also gives back the final-norm hidden rows of the pass where hid says (OpenVLA-OFT's action
//head reads them)
//With tokens_out the next token of chosen sequences is drawn on the GPU as qml_runner_step_tokens draws it (same kernel, same
//table: the row's position is the sequence's last row of the pass), so that their logits stay on the device (a pass of 32
//decode rows beside a prompt: 20 MB of logits and the host draws took about 3 ms with the GPU idle)
//  in: d; tokens; seqs, n_seqs; logits (out) — with tokens_out only the rows of the sequences not drawn, in sequence order
//  in: rows, n_rows; hid, n_hid — hidden rows wanted, or NULL / 0
//  in: temperature, top_k, top_p, min_p, seed — [n_seqs], read for the drawn sequences; NULL without tokens_out
//  in: tokens_out (in, out) [n_seqs], or NULL (no sequence drawn) — in: -2 the sequence's logits are wanted, any other
//      value: draw (want_logits 1 only); out: the id (-1: NaN / +inf logits), -2 for a sequence not drawn
// out: as qml_runner_prefill
//------------------------------------------------------------
QML_API qml_status_t qml_runner_prefill_out(qml_runner_t * d, const int32_t * tokens, const qml_runner_pass_seq_t * seqs, uint32_t n_seqs, float * logits,
                                 const qml_runner_rows_t * rows, uint32_t n_rows, const qml_runner_hidden_t * hid, uint32_t n_hid,
                                 const float * temperature, const int32_t * top_k, const float * top_p, const float * min_p, const uint64_t * seed,
                                 int32_t * tokens_out);

//------------------------------------------------------------
//Func : qml_runner_set_while_busy
//host work for the prefill passes from now on: called once a pass, after its kernels are on the stream and before the wait
//for its results (the GPU has nearly the whole pass left). It must not call the runner
//  in: d (NULL: nothing); fn (NULL: none); arg — its argument
// out: none
//------------------------------------------------------------
QML_API void qml_runner_set_while_busy(qml_runner_t * d, void (* fn)(void *), void * arg);

//------------------------------------------------------------
//Func : qml_runner_set_taps
//from now on every prefill pass and decode step copies the inputs of these layers (the residual rows entering each, after
//the layer before added its output) to out: row t of the pass (sequence t of the step) at out + t * n * n_embd, part k the
//input of layers[k] (a DFlash drafter's context rows). n = 0: none
//  in: d; layers [n] (< n_layer); n; out — device [max_rows][n][n_embd] fp32; max_rows — rows a pass may have
// out: QML_OK, QML_ERR_INVALID_ARG (a layer out of range, a model with several residual streams)
//------------------------------------------------------------
QML_API qml_status_t qml_runner_set_taps(qml_runner_t * d, const uint32_t * layers, uint32_t n, float * out, uint32_t max_rows);

//------------------------------------------------------------
//Func : qml_runner_set_split_wide
//decode attention in the split-wide definition from now on (before the first step: graphs keep their kernels)
//  in: d; on
// out: none
//------------------------------------------------------------
QML_API void qml_runner_set_split_wide(qml_runner_t * d, int on);

//------------------------------------------------------------
//Func : qml_runner_expert_lend
//the expert cache's last slots (qml_runner_model_t.expert_lend_bytes) lent or taken back: lend 1 drops the experts they hold
//and frees their device memory (the cache goes on with the other slots), lend 0 maps it again with the slots empty. Between
//steps and passes only (it waits for the device; the step graphs are made again). With expert_lend_pass the prefill passes
//borrow the same slots: they stay lent while either wants them
//  in: d; lend — 1 lend, 0 take back
// out: QML_OK (also when already so), QML_ERR_UNSUPPORTED (no such slots), QML_ERR_NO_MEMORY (taking back failed)
//------------------------------------------------------------
QML_API qml_status_t qml_runner_expert_lend(qml_runner_t * d, int lend);

//------------------------------------------------------------
//Func : qml_runner_expert_put
//exclusive tiers (qml_runner_model_t.expert_ram_slots): one expert placed at load, into the next free device cache slot while
//there is one, then into the next free RAM slot (a few of each kind are kept spare for the swaps). Every expert of the cached
//MoE layers once, before the first step
//  in: d; layer; expert; gate, up, down — its matrices in host memory (gate NULL with no gate rows), the layer's sizes
// out: QML_OK, QML_ERR_INVALID_ARG (no exclusive tiers, not a cached layer, placed already), QML_ERR_NO_MEMORY (the slots are
//      full: the experts do not fit the device cache and the RAM slots), QML_ERR_IO (a copy)
//------------------------------------------------------------
QML_API qml_status_t qml_runner_expert_put(qml_runner_t * d, uint32_t layer, uint32_t expert, const void * gate, const void * up, const void * down);

//------------------------------------------------------------
//Func : qml_runner_destroy
//  in: d — or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_runner_destroy(qml_runner_t * d);

#ifdef __cplusplus
}
//------------------------------------------------------------
//Func : qml_runner_hand_in
//qml_serve --gpus: the next call's hidden rows come from the GPU before (qml_runner_model_t.layer_first not 0): rows of E fp32
//values (Mistral 5, multi-stream residual: every stream of a row; a pass's streams bf16 where the runner holds them so) on device, ready at the event; the call copies them over NVLink after waiting for it
//  in: d; h — the rows (qml_runner_hand_out of the runner before); device — their GPU; ready — their cudaEvent_t (or NULL)
// out: none
//------------------------------------------------------------
QML_API void qml_runner_hand_in(qml_runner_t * d, const float * h, int32_t device, void * ready);

//------------------------------------------------------------
//Func : qml_runner_hand_out
//qml_serve --gpus: a runner before the last GPU's hidden rows after its last call and the event they are ready at
//  in: d; prefill — 1: of a prefill pass (else of a decode step); ready (out) — the cudaEvent_t
// out: the rows (device memory of the runner's GPU), or NULL
//------------------------------------------------------------
QML_API const float * qml_runner_hand_out(const qml_runner_t * d, int prefill, void ** ready);

#endif
