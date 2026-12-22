// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_model.h
//
// Base model structure shared by both file formats.
//
//                     qml_model_base_t   (this header, open to every module)
//                      |              |
//   qml_gguf_model_t (base -> ggml)    qml_st_model_t (base -> safetensors)
//   model/gguf/                 model/hf/
//
// Single inheritance is done the qml-router way (include/qml_format.h):
// the derived struct embeds qml_model_base_t as its FIRST member, so a
// derived pointer is usable as a qml_model_base_t pointer. Modules outside
// model/ include only this header and never a derived one; all
// format-specific behaviour is reached through base->ops.
//
// What the base carries is exactly what the rest of the engine needs:
// hyper-parameters (-> KV geometry, scheduler sizing), vocabulary ids
// (-> turn boundaries for TAWT), the canonical tensor table (-> runtime),
// and the fingerprint (-> configuration check before any restore).

#ifndef QML_MODEL_H
#define QML_MODEL_H

#include "qml_types.h"

QML_EXTERN_C_BEGIN

#define QML_MODEL_MAGIC      0x4C444D51u // "QMDL"
#define QML_MODEL_NAME_MAX   128
#define QML_PATH_MAX         512
#define QML_FINGERPRINT_SIZE 32          // SHA-256
#define QML_MAX_EOG_IDS      8

//------------------------------------------------------------
//Type : qml_arch_t
//model architecture family. selects the compute graph in engine/runtime.
//GGUF reads it from general.architecture, safetensors from
//config.json "architectures"[0].
//------------------------------------------------------------
typedef enum
{
    QML_ARCH_UNKNOWN = 0,
    QML_ARCH_LLAMA   = 1, // LlamaForCausalLM, also Mistral dense
    QML_ARCH_QWEN2   = 2,
    QML_ARCH_QWEN3   = 3,
    QML_ARCH_GEMMA3  = 4,
    QML_ARCH_PHI3    = 5,
    QML_ARCH_EXAONE  = 6,
    QML_ARCH_QWEN3MOE = 7,
    QML_ARCH_GPT_OSS = 8,
    QML_ARCH_QWEN35  = 9, // hybrid: gated delta net (recurrent) layers, every n-th layer gated attention
    QML_ARCH_QWEN35MOE = 10, // the same with MoE FFN + a sigmoid-gated shared expert
    QML_ARCH_QWEN3NEXT = 11, // Qwen3-Next: as qwen35moe, beta / alpha in one tensor, V heads grouped, plain RoPE
    QML_ARCH_DEEPSEEK2 = 12, // DeepSeek-V2 / V3, GLM-4.7-Flash: latent attention (MLA), MoE with shared experts
    QML_ARCH_GEMMA4 = 13, // Gemma 4: per-type head width, KV shared by the later layers, per-layer embeddings
    QML_ARCH_NEO = 15, // SenseNova U1 (HF NEOChatModel): Qwen3 layers, each head's halves normed apart, RoPE THW
    QML_ARCH_RAON1 = 16, // Raon-1 nano: multi-stream residual, gated delta net layers with a decay per key channel, latent
                         // attention without position rotation on the layers of attn_layer_mask, per-layer embeddings
    QML_ARCH_RAON1MOE = 17, // Raon-1 mini: the same with MoE FFN (sigmoid router, one shared expert) after a dense first layer
    QML_ARCH_QWEN4MOE = 18, // Qwen4 MoE: as qwen35moe with a gated multi-stream residual (hyper-connections), hashed n-gram
                            // per-layer embeddings and a QSA indexer on the attention layers
    QML_ARCH_DEEPSEEK41 = 19, // DeepSeek-V4.1: one 512-wide KV head, grouped low-rank output, compressed KV with an indexer on
                              // most layers, a 4-stream residual mixed by Sinkhorn, MXFP4 routed experts (weights only so far:
                              // its spec has no exec part)
    QML_ARCH_ERGO = 20, // Amazon Ergo: MXFP4 experts of ReLU^2 without a gate, each expert's output RMS-normed, a shared
                        // expert, the residual blended with the branch per channel, every 4th layer global without RoPE
    QML_ARCH_MISTRAL5 = 21, // Mistral 5 (Mistral format: params.json, tekken.json): a 3-stream wide residual, gated delta product
                            // and sparse MQA mixers, latent MoE with MXFP4 experts, clamped ReLU^2 (docs/MODEL-MISTRAL5.md)
    QML_ARCH_NEMOTRON_H = 22, // NVIDIA Nemotron-H MoE (Nemotron 3 Nano, Cascade-3): Mamba2 / attention without RoPE / MoE blocks
                              // of their own, ReLU^2 experts without a gate and a shared expert; a mixer and the MoE block after it
                              // are one engine layer (the GGUF hook nemotron_h)
} qml_arch_t;

//------------------------------------------------------------
//Type : qml_ple_kind_t — per-layer embedding (hparams.ple_kind)
//------------------------------------------------------------
typedef enum
{
    QML_PLE_TOKEN = 0,   // a token table split into per-layer parts, gated by the layer's hidden state (Gemma 4 E2B / E4B, Raon-1 nano;
                         // n_embd_per_layer)
    QML_PLE_NGRAM = 1,   // hashed n-gram tables on the layers of ple_layer_mask, a key / value gate per residual stream and a
                         // dilated depthwise conv (Qwen4 MoE)
} qml_ple_kind_t;

//------------------------------------------------------------
//Type : qml_attn_kind_t
//how query heads share KV heads. decides KV size per token.
//------------------------------------------------------------
typedef enum
{
    QML_ATTN_MHA = 0, // n_head_kv == n_head
    QML_ATTN_GQA = 1, // 1 < n_head_kv < n_head
    QML_ATTN_MQA = 2, // n_head_kv == 1
    QML_ATTN_MLA = 3, // latent KV (compressed), head_dim_k != head_dim_v
} qml_attn_kind_t;

//------------------------------------------------------------
//Type : qml_qkv_layout_t
//how Q, K, V projection weights are stored in the checkpoint.
//  SEPARATE : attn_q / attn_k / attn_v          (llama, qwen, gemma)
//  FUSED    : one attn_qkv, rows = [Q | K | V]  (phi3 qkv_proj, gpt2 c_attn)
//  FUSED_KV : attn_q + attn_kv                  (some MLA variants)
//row counts: Q = n_head * head_dim_k, K = n_head_kv * head_dim_k,
//            V = n_head_kv * head_dim_v.
//------------------------------------------------------------
typedef enum
{
    QML_QKV_SEPARATE = 0,
    QML_QKV_FUSED    = 1,
    QML_QKV_FUSED_KV = 2,
} qml_qkv_layout_t;

//------------------------------------------------------------
//Type : qml_rope_kind_t
//------------------------------------------------------------
typedef enum
{
    QML_ROPE_NONE = 0,
    QML_ROPE_NORM = 1, // interleaved pairs (GGUF llama after Q/K permutation)
    QML_ROPE_NEOX = 2, // half-split pairs (HF original order)
    QML_ROPE_MROPE = 3, // M-RoPE in sections (t, h, w pairs in blocks; half-split pairs; Qwen2-VL / Qwen2.5-VL)
    QML_ROPE_THW = 4, // SenseNova U1: the first half of a head half-split pairs at the position t (rope_freq_base), the second
                      // half's quarters at h and w (rope_freq_base_hw); text rows have h = w = 0 (n_rot = head_dim_k / 2)
} qml_rope_kind_t;

//------------------------------------------------------------
//Type : qml_vocab_kind_t
//------------------------------------------------------------
typedef enum
{
    QML_VOCAB_NONE = 0,
    QML_VOCAB_SPM  = 1, // sentencepiece
    QML_VOCAB_BPE  = 2, // byte-level BPE (tokenizer.json / tokenizer.ggml.merges)
    QML_VOCAB_WPM  = 3,
} qml_vocab_kind_t;

//------------------------------------------------------------
//Type : qml_expert_gating_t
//how router logits become expert weights (llama.cpp llama_expert_gating_func_type)
//------------------------------------------------------------
typedef enum
{
    QML_GATING_SOFTMAX        = 0, // softmax over all experts, then top-k (Qwen3 MoE)
    QML_GATING_SOFTMAX_WEIGHT = 1, // top-k on logits, softmax over the selected (gpt-oss)
    QML_GATING_SIGMOID        = 2, // sigmoid per expert, then top-k (DeepSeek-V3, GLM-4.7-Flash)
} qml_expert_gating_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_hparams_t
//architecture hyper-parameters, filled by either loader.
//GGUF keys: <arch>.embedding_length, <arch>.block_count, ...
//HF keys  : hidden_size, num_hidden_layers, num_attention_heads,
//           num_key_value_heads, head_dim, intermediate_size, ...
//------------------------------------------------------------
typedef struct
{
    float    rope_freq_base;    // rope_theta
    float    rope_freq_scale;   // 1 / linear scaling factor
    float    norm_eps;          // rms_norm_eps / layer_norm_eps
    float    attn_logit_softcap;// 0 = none
    float    rope_freq_base_swa;// sliding-window layers (Gemma 3: 10000), 0 = rope_freq_base
    float    attn_scale;        // query scale before attention, 0 = 1 / sqrt(head_dim)
    float    final_logit_softcap; // 0 = none
    float    rope_freq_scale_swa;// sliding-window layers (Gemma 3: 1, gpt-oss: rope_freq_scale), 0 = rope_freq_scale
    float    yarn_ext_factor;   // YaRN extrapolation mix (1 with rope.scaling.type yarn), 0 = none
    float    yarn_attn_factor;  // YaRN magnitude factor (llama.cpp cparams.yarn_attn_factor)
    uint32_t n_ctx_orig_yarn;   // YaRN original context (rope.scaling.original_context_length)
    uint32_t n_ff_exp;          // per-expert intermediate size (MoE)
    uint32_t n_vocab;
    uint32_t n_ctx_train;       // max_position_embeddings
    uint32_t n_embd;            // hidden_size
    uint32_t n_layer;
    uint32_t n_head;            // query heads
    uint32_t n_head_kv;         // KV heads (GQA)
    uint32_t head_dim_k;        // per-head K (and Q) width
    uint32_t head_dim_v;        // per-head V width
    uint32_t n_ff;              // intermediate_size
    uint32_t n_expert;          // 0 = dense
    uint32_t n_expert_used;
    uint32_t n_swa;             // sliding window tokens, 0 = none
    uint32_t swa_pattern;       // every n-th layer is full attention (layer % n == n - 1), 0 = all full
    uint8_t  attn_kind;         // qml_attn_kind_t
    uint8_t  qkv_layout;        // qml_qkv_layout_t
    uint8_t  rope_kind;         // qml_rope_kind_t
    uint8_t  tied_embeddings;   // 1 = OUTPUT shares TOKEN_EMBD
    uint8_t  expert_gating;     // qml_expert_gating_t
    uint8_t  expert_weights_norm; // 1 = selected expert weights renormalized to sum 1
    uint8_t  reserved[2];
    // recurrent layers (gated delta net, Qwen3.5): layer l has attention iff (l + 1) % full_attn_interval == 0
    uint32_t full_attn_interval;// 0 = no recurrent layers
    uint32_t ssm_d_conv;        // conv kernel width
    uint32_t ssm_d_inner;       // value width (heads x head size)
    uint32_t ssm_d_state;       // key / value head size
    uint32_t ssm_dt_rank;       // value heads
    uint32_t ssm_n_group;       // key heads
    uint32_t n_rot;             // rotated dims per head, 0 = head_dim_k
    int32_t  rope_sections[4];  // M-RoPE sections, all 0 = plain RoPE
    // deepseek2 (llama.cpp llama_model_deepseek2): latent attention and its MoE
    uint32_t n_lora_q;          // Q low-rank width, 0 = one plain Q projection
    uint32_t n_lora_kv;         // latent KV width (kv_lora_rank)
    uint32_t head_dim_k_mla;    // per-head Q / K width of the model (nope + rope); KV rows: head_dim_k (latent + rope)
    uint32_t head_dim_v_mla;    // per-head V width of the model; 0 = not MLA (K / V stored per head)
    uint32_t n_layer_dense_lead;// leading layers with a dense FFN
    uint32_t n_expert_groups;   // expert groups (DeepSeek-V3 group-limited routing), 0 / 1 = none
    uint32_t n_group_used;      // groups kept per token
    float    expert_weights_scale; // routed expert weights x this, 0 = 1
    float    rope_yarn_log_mul; // YaRN mscale_all_dim (GGUF value / 0.1)
    float    kq_scale;          // attention scale given to flash attention, 0 = 1 / sqrt(head_dim_k)
    // Gemma 4 (llama.cpp gemma4): sliding-window layers have their own head width and rotation, the
    // layers from n_layer_kv_from_start on keep no KV and read that of the last earlier layer of their
    // kind, and every layer adds a per-layer embedding
    uint32_t head_dim_k_swa;    // sliding-window layers, 0 = head_dim_k
    uint32_t head_dim_v_swa;    // 0 = head_dim_v
    uint32_t n_rot_swa;         // 0 = n_rot
    uint32_t n_layer_kv_from_start; // 0 = every layer has its KV
    uint32_t n_embd_per_layer;  // 0 = no per-layer embeddings
    uint32_t n_head_kv_swa;     // sliding-window layers' KV heads, 0 = n_head_kv
    uint32_t swa_ring;          // sliding-window layers keep their KV in a ring of this many rows per slot, not in the
                                // span (qml_model_open; QML_SWA_RING=0 turns it off), 0 = in the span
    uint8_t  yarn_exact;        // 1 = the YaRN correction range as computed, not rounded out to whole dims (HF rope_scaling
                                // "truncate": false, gpt-oss); 0 = rounded (HF default, ggml always)
    float    rope_freq_base_hw; // RoPE THW: the h and w quarters' base (SenseNova rope_theta_hw), 0 = none
    // Raon-1: multi-stream residual, the gated delta net's decay per key channel, the FFN activation's limits
    uint32_t mhc_n_stream;      // residual streams, 0 = one hidden state
    float    mhc_post_factor;   // write-back gate = this x sigmoid
    float    mhc_eps;           // epsilon of the selector's RMS scale
    uint32_t ssm_decay_rank;    // width between ssm_decay_a and ssm_decay_b, 0 = one decay per value head (ssm_alpha)
    float    ssm_gate_floor;    // log decay = this x sigmoid(...) (negative), 0 = softplus form
    float    act_beta;          // SiTU-GLU gate limit: beta tanh(g / beta) sigmoid(g), 0 = the spec's plain activation
    float    act_value_beta;    // SiTU-GLU value limit: beta tanh(v / beta)
    uint64_t attn_layer_mask;   // bit l set = layer l has attention (the others are recurrent), 0 = by full_attn_interval
    float    steer_alpha;       // reasoning-effort steering (Raon-1 mini): factor of the layers' steer vectors, the default
                                // effort's (config reasoning_effort_steering.alpha[default]), 0 = none
    float    steer_alpha_off;   // the factor for a request with thinking off (alpha["none"] when above 0, else 0.1 as the
                                // original code and vLLM), 0 = none
    // Qwen4 MoE: the gated multi-stream residual's width, the per-layer embedding's kind and its hashed n-gram tables, the
    // attention layers' indexer
    uint32_t mhc_rank;          // the gated residual's low-rank width (hc_lowrank), 0 = the Raon-mHC selector
    uint32_t ple_kind;          // qml_ple_kind_t of the per-layer embedding
    uint32_t ple_ngram;         // QML_PLE_NGRAM: the token and the ple_ngram - 1 before it
    uint32_t ple_heads;         // QML_PLE_NGRAM: hashed tables per n-gram order
    uint32_t ple_vocab_base;    // QML_PLE_NGRAM: each table's size is a prime above this
    uint64_t ple_layer_mask;    // QML_PLE_NGRAM: bit l set = layer l adds the embedding before its attention site; 0 = the layers
                                // that have its tables (QML_ROLE_PLE_TABLE)
    uint32_t ple_dim;           // QML_PLE_NGRAM: the embedding's width (all tables)
    uint32_t ple_conv;          // QML_PLE_NGRAM: its depthwise conv's kernel (dilation ple_ngram)
    uint32_t ple_eos;           // QML_PLE_NGRAM: the id that ends an n-gram's history (config eos_token_id)
    uint32_t ple_seed;          // QML_PLE_NGRAM: the multipliers' seed
    uint32_t ssm_gate_sigmoid;  // 1: the gated delta net's output gate is sigmoid(z) (Qwen4 output_gate_type), 0: silu(z)
    uint32_t idx_n_head;        // attention indexer query heads (one key head), 0 = full attention
    uint32_t idx_head_dim;
    uint32_t idx_budget;        // tokens each query attends to (whole groups), plus the unfinished group
    uint32_t idx_group;         // tokens per compressed key group
    uint32_t mtp_layers;        // MTP layers after the n_layer layers (config mtp_num_hidden_layers), weights at layer n_layer + i
} qml_hparams_t;

//------------------------------------------------------------
//Type : qml_vocab_info_t
//vocabulary facts the session layer needs. eog_ids are the end-of-turn /
//end-of-generation ids: TAWT cuts on them and the token log marks them
//(qml-router QML_TRIM_EOT).
//------------------------------------------------------------
typedef struct
{
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  pad_id;
    int32_t  eog_ids[QML_MAX_EOG_IDS]; // -1 = unused entry
    uint32_t n_vocab;
    uint8_t  kind;                     // qml_vocab_kind_t
    uint8_t  add_bos;
    uint8_t  n_eog;
    uint8_t  reserved;
} qml_vocab_info_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_hparams_layer_recurrent
//  in: h — hyper-parameters; l — layer
// out: 1 when layer l is a recurrent (gated delta net) layer without KV
//------------------------------------------------------------
static inline int qml_hparams_layer_recurrent(const qml_hparams_t * h, uint32_t l)
{
    if (l >= h->n_layer)
        return 0;                       // layers after the stack (MTP, generation layers) have attention
    if (h->attn_layer_mask)
        return l < 64 && !((h->attn_layer_mask >> l) & 1);
    return h->full_attn_interval && (l + 1) % h->full_attn_interval != 0;
}

//------------------------------------------------------------
//Func : qml_hparams_n_layer_kv
//  in: h — hyper-parameters
// out: layers with a KV cache (every layer unless the model has recurrent layers, and the MTP layers)
//------------------------------------------------------------
static inline uint32_t qml_hparams_n_layer_kv(const qml_hparams_t * h)
{
    uint32_t n = 0;
    const uint32_t end = h->n_layer_kv_from_start ? h->n_layer_kv_from_start : h->n_layer;
    for (uint32_t l = 0; l < end && l < h->n_layer; l++)
        n += !qml_hparams_layer_recurrent(h, l);
    return n + (h->n_layer_kv_from_start ? 0 : h->mtp_layers);   // MTP layers (after the stack) keep their own KV
}

//------------------------------------------------------------
//Func : qml_hparams_layer_swa
//  in: h — hyper-parameters; l — layer
// out: 1 when layer l attends a sliding window (every swa_pattern-th layer is full attention)
//------------------------------------------------------------
static inline int qml_hparams_layer_swa(const qml_hparams_t * h, uint32_t l)
{
    return h->n_swa && h->swa_pattern && l % h->swa_pattern != h->swa_pattern - 1;
}

//------------------------------------------------------------
//Func : qml_hparams_layer_kv_src
//  in: h — hyper-parameters; l — layer
// out: the layer whose KV layer l attends: itself, or for a layer past n_layer_kv_from_start the last
//      earlier layer of the same kind (llama.cpp gemma3n / gemma4 reuse: n_layer_kv_from_start - 2 for a
//      sliding-window layer, - 1 for a full one)
//------------------------------------------------------------
static inline uint32_t qml_hparams_layer_kv_src(const qml_hparams_t * h, uint32_t l)
{
    if (!h->n_layer_kv_from_start || l < h->n_layer_kv_from_start)
        return l;
    return h->n_layer_kv_from_start - (qml_hparams_layer_swa(h, l) ? 2 : 1);
}

struct qml_model_base;
struct qml_model_spec;

//------------------------------------------------------------
//Type : qml_load_io_t
//how weight bytes reach memory (model/qml_model_load.h)
//------------------------------------------------------------
typedef enum
{
    QML_LOAD_IO_PREAD  = 0, // parallel pread into pinned staging (default for GPU)
    QML_LOAD_IO_DIRECT = 1, // O_DIRECT pread, bypasses page cache (cold start, large models)
    QML_LOAD_IO_MMAP   = 2, // mmap; CPU backend uses weights in place
    QML_LOAD_IO_GDS    = 3, // NVMe -> GPU DMA (cuFile), when the file system supports it
} qml_load_io_t;

//------------------------------------------------------------
//Type : qml_fp_mode_t
//how qml_model_base_t.fingerprint is computed. a full SHA-256 over tens of
//GB costs tens of seconds, so it is never on the startup path by default.
//------------------------------------------------------------
typedef enum
{
    QML_FP_HEADER  = 0, // header + tensor table + file size, plus sampled chunks (default)
    QML_FP_CACHED  = 1, // full hash read from a sidecar cache keyed by (dev, inode, size, mtime)
    QML_FP_FULL    = 2, // full hash at open (offline tools only)
} qml_fp_mode_t;

//------------------------------------------------------------
//Type : qml_model_params_t
//open-time options common to both formats
//------------------------------------------------------------
QML_PACK_BEGIN
typedef struct
{
    uint64_t staging_bytes;  // pinned staging per I/O thread (default 64 MiB)
    uint32_t io_threads;     // parallel readers, 0 = auto (by device queue depth)
    uint32_t read_block;     // bytes per read request (default 16 MiB)
    uint8_t  io_mode;        // qml_load_io_t
    uint8_t  fp_mode;        // qml_fp_mode_t
    uint8_t  vocab_only;     // read metadata + vocabulary, skip tensor table
    uint8_t  use_image;      // prefer a prepared weight image if valid (qml_model_load.h)
    uint8_t  verify_rows;    // validate tensor values while loading (slow)
    uint8_t  mtp;            // Mistral 5: the MTP layer's weights too (a weight image and KV rows of their own;
                             // qml_engine_create sets it from mtp_tokens), 0 = without them, as other loaders' models have their own
    uint8_t  reserved[10];   // size multiple of 8 (nested in qml_engine_params_t)
} qml_model_params_t;
QML_PACK_END

//------------------------------------------------------------
//Type : qml_model_ops_t
//per-format operations. each loader provides one static instance.
//------------------------------------------------------------
typedef struct
{
    //Func : close — release file mappings and the derived struct
    void         (*close)(struct qml_model_base * m);

    //Func : map_tensor — zero-copy pointer into the mapped file
    //  in: idx — index into base->tensors
    // out: pointer to the stored bytes (n_bytes in *out_bytes), NULL if not mapped
    const void * (*map_tensor)(struct qml_model_base * m, uint32_t idx, uint64_t * out_bytes);

    //Func : read_tensor — copy a tensor into dst, applying desc->xform
    // out: QML_OK, QML_ERR_INVALID_ARG if dst_bytes is too small, QML_ERR_IO
    qml_status_t (*read_tensor)(struct qml_model_base * m, uint32_t idx,
                                void * dst, uint64_t dst_bytes);

    //Func : get_meta_str — raw metadata lookup by native key
    //  (GGUF kv key, or config.json / safetensors __metadata__ key)
    // out: QML_OK, QML_ERR_NOT_FOUND
    qml_status_t (*get_meta_str)(struct qml_model_base * m, const char * key,
                                 char * buf, size_t buf_size);

    //Func : chat_template — template text (GGUF tokenizer.chat_template,
    //  or tokenizer_config.json "chat_template")
    // out: NUL-terminated string owned by the model, NULL if none
    const char * (*chat_template)(struct qml_model_base * m);

    //Func : shard_path — file holding the tensors of a shard (desc->shard), NULL = base->path
    //  (multi-file GGUF splits); the op itself may be NULL
    const char * (*shard_path)(struct qml_model_base * m, uint32_t shard);
} qml_model_ops_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_model_base_t
//common head of every loaded model. derived structs embed this FIRST.
//------------------------------------------------------------
typedef struct qml_model_base
{
    const qml_model_ops_t * ops;         // format operations
    qml_tensor_desc_t *     tensors;     // n_tensors entries, owned by the model
    uint64_t                n_params;
    uint64_t                n_bytes;     // sum of tensors[].n_bytes
    uint32_t                magic;       // QML_MODEL_MAGIC
    uint32_t                n_tensors;
    uint16_t                abi_version; // QML_ABI_VERSION
    uint16_t                format;      // qml_format_t
    uint16_t                arch;        // qml_arch_t
    uint16_t                ftype;       // dominant weight qml_dtype_t
    qml_hparams_t           hparams;
    qml_vocab_info_t        vocab;
    uint8_t                 fingerprint[QML_FINGERPRINT_SIZE]; // model identity for restore checks
    char                    name[QML_MODEL_NAME_MAX];
    char                    path[QML_PATH_MAX];               // file or directory opened
    const struct qml_model_spec * spec;                       // the model spec the loader used (model/qml_model_spec.h,
                                                              // src/model/spec), NULL = none (the executor refuses)
} qml_model_base_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_model_detect_format
//reads the first bytes: "GGUF" magic, or u64 header length followed by
//'{' (safetensors), or a directory holding *.safetensors + config.json
//  in: path — file or directory
// out: qml_format_t value (QML_FORMAT_UNKNOWN if neither)
//------------------------------------------------------------
QML_API qml_format_t qml_model_detect_format(const char * path);

//------------------------------------------------------------
//Func : qml_model_open
//detects the format and dispatches to the matching loader
//  in: path — GGUF file, safetensors file, or HF model directory
//  in: params — open options (NULL = defaults)
//  in: out (out) — receives the model as its base pointer
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_model_open(const char * path, const qml_model_params_t * params,
                                    qml_model_base_t ** out);

//------------------------------------------------------------
//Func : qml_model_close
//closes a model through its ops
//  in: m — model from qml_model_open (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_model_close(qml_model_base_t * m);

//------------------------------------------------------------
//Func : qml_model_find
//looks up a tensor by role and layer
//  in: m — model
//  in: role — qml_tensor_role_t
//  in: layer — layer index, -1 for model-level tensors
// out: index into m->tensors, or QML_ERR_NOT_FOUND
//------------------------------------------------------------
QML_API int32_t qml_model_find(const qml_model_base_t * m, qml_tensor_role_t role, int32_t layer);

QML_EXTERN_C_END

#endif // QML_MODEL_H
