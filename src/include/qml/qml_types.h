// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_types.h
//
// Base scalar types shared by every module: status codes, data types,
// model file formats, engine ids, canonical tensor roles and the tensor
// descriptor. Format loaders (GGUF, safetensors) translate their native
// names and dtypes into these values; no other module sees a native name.

#ifndef QML_TYPES_H
#define QML_TYPES_H

#include "qml_platform.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_status_t
//return code of every fallible QML function.
//
//   == 0 : QML_OK
//   >  0 : success with information (QML_PENDING, QML_TIMEOUT, QML_EMPTY)
//   <  0 : error = -(module << 16 | code)
//
//code (low 16 bits):   1..255  generic category (QML_E_*), same meaning
//                               in every module
//                      256..   module-specific detail (defined in the
//                               module's own header)
//module (bits 16..30):  QML_MOD_*; 0 = not tagged
//so QML_ERR_IO (-4) and QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO) are both
//"I/O error"; QML_STATUS_CODE() returns 4 for both.
//------------------------------------------------------------
typedef int32_t qml_status_t;

#define QML_OK       0
#define QML_PENDING  1   // accepted, completes asynchronously
#define QML_TIMEOUT  2   // wait ended without the event
#define QML_EMPTY    3   // nothing to do / nothing available (not an error)

//------------------------------------------------------------
//generic error categories (QML_E_*: positive code numbers)
//------------------------------------------------------------
#define QML_E_GENERIC       1
#define QML_E_INVALID_ARG   2
#define QML_E_NO_MEMORY     3
#define QML_E_IO            4
#define QML_E_FORMAT        5   // malformed GGUF / safetensors / QTF / QKVF / QSF
#define QML_E_UNSUPPORTED   6   // arch, dtype, layout or backend not handled
#define QML_E_NOT_FOUND     7
#define QML_E_MISMATCH      8   // configuration check failed (engine/materializer)
#define QML_E_BUSY          9   // lock held / slot busy
#define QML_E_DENIED       10   // principal not authorized (tenant/)
#define QML_E_QUOTA        11   // tenant quota exceeded
#define QML_E_INTEGRITY    12   // AEAD tag / checksum / hash chain failure
#define QML_E_SHORT_BUFFER 13   // caller buffer too small
#define QML_E_ABI          14   // ABI version or struct size mismatch
#define QML_E_STATE        15   // call not valid in the object's current state
#define QML_E_CANCELLED    16   // stopped by shutdown or request cancel
#define QML_E_TOO_LARGE    17   // input over a size limit (a turn that does not fit the context window)

//------------------------------------------------------------
//module ids
//------------------------------------------------------------
#define QML_MOD_NONE          0
#define QML_MOD_MODEL         1  // model (gguf, safetensors, loader)
#define QML_MOD_TOKENIZER     2
#define QML_MOD_EXEC          3
#define QML_MOD_KVSCHED       4
#define QML_MOD_MATERIALIZER  5
#define QML_MOD_BACKEND       6
#define QML_MOD_SCHED         7
#define QML_MOD_SESSION       8
#define QML_MOD_STATE         9  // token log, QTF, QSF
#define QML_MOD_ISKV         10
#define QML_MOD_STORE        11
#define QML_MOD_PERSIST      12
#define QML_MOD_WINDOW       13
#define QML_MOD_RETRIEVAL    14
#define QML_MOD_TENANT       15
#define QML_MOD_CONTROL      16
#define QML_MOD_INTEROP      17
#define QML_MOD_SERVER       18
#define QML_MOD_BUS          19
#define QML_MOD_EXT          20
#define QML_MOD_GRAPH        21
#define QML_MOD_TOOLS        22 // engine/tools (tool gateway)
#define QML_MOD_SHARED        23 // shared sessions
#define QML_MOD_TRAIN_EXPERT  24 // work records for training data

#define QML_ERR_MAKE(mod, code)  (-QML_CAST(int32_t, ((QML_CAST(uint32_t, mod)) << 16) | QML_CAST(uint32_t, code)))
#define QML_STATUS_CODE(st)      ((st) < 0 ? QML_CAST(int32_t, QML_CAST(uint32_t, -(st)) & 0xFFFFu) : 0)
#define QML_STATUS_MODULE(st)    ((st) < 0 ? QML_CAST(int32_t, QML_CAST(uint32_t, -(st)) >> 16) : 0)
#define QML_FAILED(st)           ((st) < 0)
#define QML_SUCCEEDED(st)        ((st) >= 0)
#define QML_IS(st, e)            (QML_STATUS_CODE(st) == (e))

//------------------------------------------------------------
//untagged generic errors (module 0); values unchanged from v1
//------------------------------------------------------------
#define QML_ERR_GENERIC       QML_ERR_MAKE(QML_MOD_NONE, QML_E_GENERIC)       // -1
#define QML_ERR_INVALID_ARG   QML_ERR_MAKE(QML_MOD_NONE, QML_E_INVALID_ARG)   // -2
#define QML_ERR_NO_MEMORY     QML_ERR_MAKE(QML_MOD_NONE, QML_E_NO_MEMORY)     // -3
#define QML_ERR_IO            QML_ERR_MAKE(QML_MOD_NONE, QML_E_IO)            // -4
#define QML_ERR_FORMAT        QML_ERR_MAKE(QML_MOD_NONE, QML_E_FORMAT)        // -5
#define QML_ERR_UNSUPPORTED   QML_ERR_MAKE(QML_MOD_NONE, QML_E_UNSUPPORTED)   // -6
#define QML_ERR_NOT_FOUND     QML_ERR_MAKE(QML_MOD_NONE, QML_E_NOT_FOUND)     // -7
#define QML_ERR_MISMATCH      QML_ERR_MAKE(QML_MOD_NONE, QML_E_MISMATCH)      // -8
#define QML_ERR_BUSY          QML_ERR_MAKE(QML_MOD_NONE, QML_E_BUSY)          // -9
#define QML_ERR_DENIED        QML_ERR_MAKE(QML_MOD_NONE, QML_E_DENIED)        // -10
#define QML_ERR_QUOTA         QML_ERR_MAKE(QML_MOD_NONE, QML_E_QUOTA)         // -11
#define QML_ERR_INTEGRITY     QML_ERR_MAKE(QML_MOD_NONE, QML_E_INTEGRITY)     // -12
#define QML_ERR_SHORT_BUFFER  QML_ERR_MAKE(QML_MOD_NONE, QML_E_SHORT_BUFFER)  // -13
#define QML_ERR_ABI           QML_ERR_MAKE(QML_MOD_NONE, QML_E_ABI)           // -14
#define QML_ERR_STATE         QML_ERR_MAKE(QML_MOD_NONE, QML_E_STATE)         // -15
#define QML_ERR_CANCELLED     QML_ERR_MAKE(QML_MOD_NONE, QML_E_CANCELLED)     // -16
#define QML_ERR_TOO_LARGE     QML_ERR_MAKE(QML_MOD_NONE, QML_E_TOO_LARGE)     // -17

//------------------------------------------------------------
//Func : qml_status_str
// out: static English text for a status ("QML_ERR_IO in store"), never NULL
//------------------------------------------------------------
QML_API const char * qml_status_str(qml_status_t st);

//------------------------------------------------------------
//Func : qml_last_error_detail
//per-thread detail text of the last error set by a QML function on this
//thread (file path, SQL error, CUDA error string). valid until the next
//QML call on the same thread.
// out: NUL-terminated text, "" if none
//------------------------------------------------------------
QML_API const char * qml_last_error_detail(void);

//------------------------------------------------------------
//Type : qml_dtype_t
//element type of a tensor. one value space for both formats:
//GGUF maps from ggml_type, safetensors maps from its dtype string
//("F32", "F16", "BF16", "I8", "F8_E4M3", ...). block-quantized types
//exist only in GGUF.
//------------------------------------------------------------
typedef enum
{
    QML_DTYPE_UNKNOWN = 0,
    QML_DTYPE_F32     = 1,
    QML_DTYPE_F16     = 2,
    QML_DTYPE_BF16    = 3,
    QML_DTYPE_F8_E4M3 = 4,
    QML_DTYPE_F8_E5M2 = 5,
    QML_DTYPE_I8      = 6,
    QML_DTYPE_I16     = 7,
    QML_DTYPE_I32     = 8,
    QML_DTYPE_I64     = 9,
    QML_DTYPE_U8      = 10,
    QML_DTYPE_BOOL    = 11,

    // ggml block-quantized types (GGUF only)
    QML_DTYPE_Q4_0    = 32,
    QML_DTYPE_Q4_1    = 33,
    QML_DTYPE_Q5_0    = 34,
    QML_DTYPE_Q5_1    = 35,
    QML_DTYPE_Q8_0    = 36,
    QML_DTYPE_Q2_K    = 40,
    QML_DTYPE_Q3_K    = 41,
    QML_DTYPE_Q4_K    = 42,
    QML_DTYPE_Q5_K    = 43,
    QML_DTYPE_Q6_K    = 44,
    QML_DTYPE_IQ4_NL  = 50,
    QML_DTYPE_MXFP4   = 51,
    QML_DTYPE_IQ2_XXS = 52,   // the rest of ggml's quant family (llama.cpp loads them all)
    QML_DTYPE_IQ2_XS  = 53,
    QML_DTYPE_IQ3_XXS = 54,
    QML_DTYPE_IQ1_S   = 55,
    QML_DTYPE_IQ3_S   = 56,
    QML_DTYPE_IQ2_S   = 57,
    QML_DTYPE_IQ4_XS  = 58,
    QML_DTYPE_IQ1_M   = 59,
    QML_DTYPE_TQ1_0   = 60,
    QML_DTYPE_TQ2_0   = 61,
    QML_DTYPE_MXFP8   = 62,   // OCP microscaling FP8, one E8M0 scale per 32 E4M3 values; a row: its scales (zero bytes up to a
                              // multiple of 16), then its values; no GGUF type
    QML_DTYPE_NVFP4   = 63,   // NVIDIA NVFP4 (ModelOpt): E2M1 values, one E4M3 scale per 16 values, a float global scale per matrix
                              // (the model's ffn_gscale_exps); kept as QML_TENSOR_T_NVFP4 blocks (32 values in 18 bytes); the GGUF
                              // NVFP4 blocks (64 values in 36 bytes) are another order of the same bytes and not read yet
    QML_DTYPE_NVFP4_LR = 65,   // NVFP4 values, an fp32 scale per row, plus a rank-64 bf16 product (SubFP4 checkpoints' output matrix);
                              // one block layout per matrix (QML_TENSOR_T_NVFP4_LR); no GGUF type
    QML_DTYPE_E8FP4   = 64    // SubFP4: 16-bit E8 lattice codes of 8 values, 2-bit scales per 16, an fp32 scale per row; one block layout
                              // per matrix (QML_TENSOR_T_E8FP4); no GGUF type
} qml_dtype_t;

//------------------------------------------------------------
//Type : qml_format_t
//model file format a qml_model_base_t was opened from
//------------------------------------------------------------
typedef enum
{
    QML_FORMAT_UNKNOWN     = 0,
    QML_FORMAT_GGUF        = 1, // base -> ggml   (model/gguf)
    QML_FORMAT_SAFETENSORS = 2, // base -> safetensors (model/hf)
} qml_format_t;

//------------------------------------------------------------
//Type : qml_engine_id_t
//engine that produced a session record. values 0..2 keep the
//qml-router QML_ENGINE_* numbering so imported rows stay valid.
//------------------------------------------------------------
typedef enum
{
    QML_ENGINE_LLAMA_CPP = 0,
    QML_ENGINE_VLLM      = 1,
    QML_ENGINE_SGLANG    = 2,
    QML_ENGINE_QML       = 3, // this engine
} qml_engine_id_t;

//------------------------------------------------------------
//Type : qml_tensor_role_t
//canonical meaning of a weight tensor, independent of its file name.
//engine/model/qml_tensor_map.h holds the GGUF name and HF name of each
//role. Q/K/V appear both separately and fused because checkpoints ship
//either form (see qml_qkv_layout_t in qml_model.h).
//------------------------------------------------------------
typedef enum
{
    QML_ROLE_UNKNOWN        = 0,

    // model-level
    QML_ROLE_TOKEN_EMBD     = 1,
    QML_ROLE_OUTPUT_NORM    = 2,
    QML_ROLE_OUTPUT         = 3,  // lm_head (absent when tied to TOKEN_EMBD)
    QML_ROLE_ROPE_FREQS     = 4,
    QML_ROLE_ROPE_FACTORS_LONG  = 5, // LongRoPE (Phi-3): frequency factors when the context passes the original one
    QML_ROLE_ROPE_FACTORS_SHORT = 6, // LongRoPE: factors within the original context

    // attention (per layer)
    QML_ROLE_ATTN_NORM      = 16,
    QML_ROLE_ATTN_Q         = 17,
    QML_ROLE_ATTN_K         = 18,
    QML_ROLE_ATTN_V         = 19,
    QML_ROLE_ATTN_QKV       = 20, // fused Q|K|V
    QML_ROLE_ATTN_KV        = 21, // fused K|V
    QML_ROLE_ATTN_OUT       = 22,
    QML_ROLE_ATTN_Q_NORM    = 23,
    QML_ROLE_ATTN_K_NORM    = 24,
    QML_ROLE_ATTN_Q_BIAS    = 25,
    QML_ROLE_ATTN_K_BIAS    = 26,
    QML_ROLE_ATTN_V_BIAS    = 27,
    QML_ROLE_ATTN_QKV_BIAS  = 28,
    QML_ROLE_ATTN_POST_NORM = 29,
    QML_ROLE_ATTN_SINKS     = 30,
    QML_ROLE_ATTN_OUT_BIAS  = 31,
    QML_ROLE_ATTN_GATE      = 32, // output gate of a recurrent layer (z)
    // multi-head latent attention (deepseek2: DeepSeek-V2 / V3, GLM-4.7-Flash)
    QML_ROLE_ATTN_Q_A       = 33, // Q down-projection to q_lora_rank
    QML_ROLE_ATTN_Q_A_NORM  = 34,
    QML_ROLE_ATTN_Q_B       = 35, // Q up-projection to heads x key_length_mla
    QML_ROLE_ATTN_KV_A_MQA  = 36, // compressed KV (kv_lora_rank) | rope part of K
    QML_ROLE_ATTN_KV_A_NORM = 37,
    QML_ROLE_ATTN_K_B       = 38, // per head: K "nope" part from the latent (absorbed into Q)
    QML_ROLE_ATTN_V_B       = 39, // per head: V from the latent

    // feed-forward (per layer)
    QML_ROLE_FFN_NORM       = 48,
    QML_ROLE_FFN_GATE       = 49,
    QML_ROLE_FFN_UP         = 50,
    QML_ROLE_FFN_GATE_UP    = 51, // fused gate|up
    QML_ROLE_FFN_DOWN       = 52,
    QML_ROLE_FFN_POST_NORM  = 53,

    // mixture of experts (per layer)
    QML_ROLE_FFN_GATE_INP   = 64, // router
    QML_ROLE_FFN_GATE_EXPS  = 65,
    QML_ROLE_FFN_UP_EXPS    = 66,
    QML_ROLE_FFN_DOWN_EXPS  = 67,
    QML_ROLE_FFN_GATE_INP_BIAS  = 68,
    QML_ROLE_FFN_GATE_EXPS_BIAS = 69,
    QML_ROLE_FFN_UP_EXPS_BIAS   = 70,
    QML_ROLE_FFN_DOWN_EXPS_BIAS = 71,
    QML_ROLE_FFN_GATE_INP_SHEXP = 72, // shared expert gate (one value per token)
    QML_ROLE_FFN_UP_SHEXP       = 73,
    QML_ROLE_FFN_GATE_SHEXP     = 74,
    QML_ROLE_FFN_DOWN_SHEXP     = 75,
    QML_ROLE_FFN_GATE_UP_EXPS   = 76, // experts' gate | up in one tensor (gate first)
    QML_ROLE_FFN_EXP_PROBS_B    = 77, // expert selection bias (e_score_correction_bias)
    QML_ROLE_ATTN_KV_B          = 78, // deepseek2 before the K_B / V_B split: K nope | V per head from the latent

    // gated delta net (per recurrent layer)
    QML_ROLE_SSM_CONV1D     = 80,
    QML_ROLE_SSM_DT_BIAS    = 81,
    QML_ROLE_SSM_A          = 82, // -exp(A_log)
    QML_ROLE_SSM_BETA       = 83,
    QML_ROLE_SSM_ALPHA      = 84,
    QML_ROLE_SSM_NORM       = 85,
    QML_ROLE_SSM_OUT        = 86,
    QML_ROLE_SSM_BETA_ALPHA = 87, // Qwen3-Next: per key head [beta | alpha] of its value heads

    // per-layer embeddings (Gemma 4): global table and projection, per layer gate / projection / norm
    QML_ROLE_PLE_TOKEN_EMBD = 90, // [n_embd_per_layer x n_layer, n_vocab]
    QML_ROLE_PLE_MODEL_PROJ = 91, // [n_embd, n_embd_per_layer x n_layer]
    QML_ROLE_PLE_PROJ_NORM  = 92, // [n_embd_per_layer]
    QML_ROLE_PLE_INP_GATE   = 93, // per layer [n_embd, n_embd_per_layer]
    QML_ROLE_PLE_PROJ       = 94, // per layer [n_embd_per_layer, n_embd]
    QML_ROLE_PLE_POST_NORM  = 95, // per layer [n_embd]
    QML_ROLE_LAYER_OUT_SCALE = 96, // per layer, one value: the layer output times it
    // Gemma 4 MoE: router input scale, per-expert output scale, norms around the shared MLP and the experts
    QML_ROLE_FFN_GATE_INP_SCALE = 97,  // [n_embd]
    QML_ROLE_FFN_DOWN_EXPS_SCALE = 98, // [n_expert]
    QML_ROLE_FFN_PRE_NORM_2  = 99,     // before the experts
    QML_ROLE_FFN_POST_NORM_1 = 100,    // after the shared MLP
    QML_ROLE_FFN_POST_NORM_2 = 101,    // after the experts
    // RoPE THW (SenseNova U1): the second half of each Q / K head has its own RMS norm weight; ATTN_Q_NORM / ATTN_K_NORM norm the first
    QML_ROLE_ATTN_Q_NORM_HW = 102,     // [head_dim / 2]
    QML_ROLE_ATTN_K_NORM_HW = 103,     // [head_dim / 2]
    // MoT generation weights (SenseNova U1 `*_mot_gen`): the generation layers are layers n_layer .. 2 n_layer - 1 of the usual
    // roles (generation layer l = layer l + n_layer); their final norm has a role of its own
    QML_ROLE_OUTPUT_NORM_GEN = 104,    // [n_embd]
    // gated delta net with a decay per key channel (Raon-1 RDA): the decay's low-rank projections, the write gate
    QML_ROLE_SSM_DECAY_A    = 105,     // [ssm_decay_rank, n_embd]
    QML_ROLE_SSM_DECAY_B    = 106,     // [key heads x head size, ssm_decay_rank]
    QML_ROLE_SSM_WRITE      = 107,     // [value heads, n_embd]: write gate = sigmoid(beta + this), erase gate = sigmoid(beta)
    QML_ROLE_FFN_STEER      = 108,     // [n_embd] f32: added to the layer's FFN output times the request's reasoning-effort factor
    // multi-stream residual (Raon-mHC, mhc_n_stream streams of n_embd): per layer one site before attention and one before
    // the FFN. PRE selects the branch input from the streams, POST writes the branch output back, RES mixes the streams;
    // each has a weight over the flattened streams, a scale (one value) and a bias; RES_MIX is the mixing strength (one value)
    QML_ROLE_MHC_ATTN_PRE        = 109,   // [n, n x n_embd]
    QML_ROLE_MHC_ATTN_PRE_SCALE  = 110,   // [1]
    QML_ROLE_MHC_ATTN_PRE_BIAS   = 111,   // [n]
    QML_ROLE_MHC_ATTN_POST       = 112,   // [n, n x n_embd]
    QML_ROLE_MHC_ATTN_POST_SCALE = 113,   // [1]
    QML_ROLE_MHC_ATTN_POST_BIAS  = 114,   // [n]
    QML_ROLE_MHC_ATTN_RES        = 115,   // [(n - 1)^2, n x n_embd]
    QML_ROLE_MHC_ATTN_RES_SCALE  = 116,   // [1]
    QML_ROLE_MHC_ATTN_RES_BIAS   = 117,   // [(n - 1)^2]
    QML_ROLE_MHC_ATTN_RES_MIX    = 118,   // [1] f32
    QML_ROLE_MHC_FFN_PRE         = 119,
    QML_ROLE_MHC_FFN_PRE_SCALE   = 120,
    QML_ROLE_MHC_FFN_PRE_BIAS    = 121,
    QML_ROLE_MHC_FFN_POST        = 122,
    QML_ROLE_MHC_FFN_POST_SCALE  = 123,
    QML_ROLE_MHC_FFN_POST_BIAS   = 124,
    QML_ROLE_MHC_FFN_RES         = 125,
    QML_ROLE_MHC_FFN_RES_SCALE   = 126,
    QML_ROLE_MHC_FFN_RES_BIAS    = 127,
    QML_ROLE_MHC_FFN_RES_MIX     = 128,
    // Qwen4 MoE gated multi-stream residual (hc_count streams of n_embd, rank mhc_rank): per site a norm per stream [n
    // n_embd], down [n n_embd -> rank], up [rank -> n n_embd] and, on the attention and FFN sites, inject [n n_embd -> n];
    // the OUT site reads the streams into the final hidden state (no inject)
    QML_ROLE_MHC_ATTN_NORM       = 129,
    QML_ROLE_MHC_ATTN_DOWN       = 130,
    QML_ROLE_MHC_ATTN_UP         = 131,
    QML_ROLE_MHC_ATTN_INJ        = 132,
    QML_ROLE_MHC_FFN_NORM        = 133,
    QML_ROLE_MHC_FFN_DOWN        = 134,
    QML_ROLE_MHC_FFN_UP          = 135,
    QML_ROLE_MHC_FFN_INJ         = 136,
    QML_ROLE_MHC_OUT_NORM        = 137,
    QML_ROLE_MHC_OUT_DOWN        = 138,
    QML_ROLE_MHC_OUT_UP          = 139,
    // per-layer embedding of kind QML_PLE_NGRAM (hparams.ple_kind; Qwen4 MoE, the layers of ple_layer_mask): the layer's hashed
    // tables [rows][ple_dim / tables], key [ple_dim -> n n_embd], value [ple_dim -> n n_embd], the key / query / conv norms per
    // stream [n n_embd], the depthwise conv [n n_embd][K]
    QML_ROLE_PLE_TABLE           = 140,
    QML_ROLE_PLE_KEY             = 141,
    QML_ROLE_PLE_VALUE           = 142,
    QML_ROLE_PLE_KEY_NORM        = 143,
    QML_ROLE_PLE_QUERY_NORM      = 144,
    QML_ROLE_PLE_CONV_NORM       = 145,
    QML_ROLE_PLE_CONV            = 146,
    // Qwen4 MoE QSA indexer of an attention layer: Q (idx_n_head heads) | K (one head) [n_embd -> (heads + 1) idx_head_dim],
    // the Q and K norms [idx_head_dim]
    QML_ROLE_IDX_QK              = 147,
    QML_ROLE_IDX_Q_NORM          = 148,
    QML_ROLE_IDX_K_NORM          = 149,
    // MTP (multi-token prediction) layer, kept as layer n_layer: the next token's embedding and the main model's last streams
    // enter it through RMS norms (1 + w) and projections [n_embd -> n_embd] (fc_hidden shared by the streams)
    QML_ROLE_MTP_FC_EMBD         = 150,
    QML_ROLE_MTP_FC_HIDDEN       = 151,
    QML_ROLE_MTP_NORM_EMBD       = 152,   // [n_embd]
    QML_ROLE_MTP_NORM_HIDDEN     = 153,   // [mhc_n_stream n_embd]: one RMS over all streams
    // the MTP layer's final RMS norm (1 + w) before the shared output layer, of a model without the
    // gated multi-stream residual (Qwen3.5 MoE mtp.norm; its hidden input is the stack's normed output) [n_embd]
    QML_ROLE_MTP_NORM_OUT        = 154,
    // the QSA indexer's K rows [n_embd -> idx_head_dim] where the file keeps them apart from the Q rows
    // (GGUF qwen4exp: indexer.k_proj); the loader puts them after QML_ROLE_IDX_QK's Q rows
    QML_ROLE_IDX_K               = 155,
    // DeepSeek-V4.1 attention: the output in o_groups low-rank groups (attn_out_a [n_head head_dim / o_groups
    // -> o_groups o_lora_rank] per group, attn_out_b [o_groups o_lora_rank -> n_embd]), the KV compressor of the compressed
    // layers (its KV and gate rows [n_embd -> kv width], its RMS norm), the indexer's Q from the Q latent [q_lora_rank ->
    // idx_n_head idx_head_dim] and its per-head weights [n_embd -> idx_n_head]. Its indexer K (QML_ROLE_IDX_K) reads the
    // compressed KV [kv width -> idx_head_dim], not n_embd
    QML_ROLE_ATTN_OUT_A          = 156,
    QML_ROLE_ATTN_OUT_B          = 157,
    QML_ROLE_ATTN_COMPRESS_KV    = 158,
    QML_ROLE_ATTN_COMPRESS_GATE  = 159,
    QML_ROLE_ATTN_COMPRESS_NORM  = 160,
    QML_ROLE_IDX_Q_B             = 161,
    QML_ROLE_IDX_WEIGHTS         = 162,
    // Amazon Ergo: the residual blend after a branch's post norm, h = sigmoid(w) branch +
    // sqrt(1 - sigmoid(w)^2) h per channel (w [n_embd]); each routed expert's output RMS norm weight [n_expert][n_embd]
    QML_ROLE_ATTN_RESIDUAL_SCALE = 163,
    QML_ROLE_FFN_RESIDUAL_SCALE  = 164,
    QML_ROLE_FFN_EXP_OUT_NORM    = 165,
    // NVFP4 experts: the global scales of each expert's gate, up and down matrices, F32 [3][n_expert]
    // (ne0 = n_expert; rows gate, up, down: the checkpoint's weight_scale_2)
    QML_ROLE_FFN_GSCALE_EXPS     = 166,
    // Mistral 5: the wide residual's factors per block, F32 (the loader computes them from the logits): read [3][n_stream]
    // (rows: mixer input, FFN input, MoE shortcut; model-level [n_stream]: the final read), write [2][n_stream] and retain
    // [2][n_stream] (rows: mixer, FFN); the latent MoE's projections into and out of the experts' width and the RMS norm of
    // the experts' sum; the RMS norm of the MoE shortcut read
    QML_ROLE_WIDE_READ           = 167,
    QML_ROLE_WIDE_WRITE          = 168,
    QML_ROLE_WIDE_RETAIN         = 169,
    QML_ROLE_LATENT_DOWN         = 170,   // [n_embd -> latent]
    QML_ROLE_LATENT_UP           = 171,   // [latent -> n_embd]
    QML_ROLE_LATENT_NORM         = 172,   // [latent]
    QML_ROLE_SHORTCUT_NORM       = 173,   // [n_embd]
    // Nemotron-H's Mamba2 layer: the input projection [z (H P) | x B C (H P + 2 G N) | dt (H)] rows, the conv's bias, the
    // skip factor D per head
    QML_ROLE_SSM_IN              = 174,
    QML_ROLE_SSM_CONV1D_BIAS     = 175,
    QML_ROLE_SSM_D               = 176,
    // Mistral 5's sparse attention indexer, next to QML_ROLE_IDX_Q_B, _IDX_K, _IDX_WEIGHTS and _IDX_K_NORM: its layer norms' other
    // parts, the key's bias [idx_head_dim], the query input's weight and bias [n_embd]
    QML_ROLE_IDX_K_NORM_B        = 177,
    QML_ROLE_IDX_IN_NORM         = 178,
    QML_ROLE_IDX_IN_NORM_B       = 179,
} qml_tensor_role_t;

//------------------------------------------------------------
//Type : qml_tensor_xform_t
//transform the loader applies when it copies a tensor out of the file.
//convert_hf_to_gguf.py permutes the rows of llama-family Q/K weights so
//GGUF uses interleaved (NORM) RoPE; HF safetensors keep the original
//order and use NEOX RoPE. A loader either applies the permutation or
//leaves the weight as is and sets hparams.rope_type accordingly.
//------------------------------------------------------------
typedef enum
{
    QML_XFORM_NONE           = 0,
    QML_XFORM_PERMUTE_QK     = 1, // HF row order -> GGUF interleaved RoPE order
    QML_XFORM_SPLIT_QKV      = 2, // fused tensor served as separate Q, K, V views
    QML_XFORM_TRANSPOSE      = 3,
} qml_tensor_xform_t;

#define QML_MAX_DIMS        4
#define QML_TENSOR_NAME_MAX 96

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_tensor_desc_t
//one weight tensor as the engine sees it, whichever file it came from.
//ne[] uses ggml order (ne[0] = innermost / fastest-varying dimension);
//the safetensors loader reverses its row-major shape into this order.
//------------------------------------------------------------
typedef struct
{
    int64_t  ne[QML_MAX_DIMS];          // element count per dim, unused dims = 1
    uint64_t file_offset;               // absolute byte offset inside the shard file
    uint64_t n_bytes;                   // stored byte size
    uint32_t name_hash;                 // FNV-1a of name, for fast lookup
    uint16_t dtype;                     // qml_dtype_t
    uint16_t role;                      // qml_tensor_role_t
    int16_t  layer;                     // -1 = model-level tensor
    uint16_t shard;                     // file index (safetensors shards; 0 for GGUF)
    uint8_t  n_dims;
    uint8_t  xform;                     // qml_tensor_xform_t
    uint8_t  reserved[2];
    char     name[QML_TENSOR_NAME_MAX]; // native name in the source file
} qml_tensor_desc_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_tensor_desc_t) == 160, "qml_tensor_desc_t layout");

//------------------------------------------------------------
//Type : qml_tool_call_t — a tool call (name, arguments as JSON text) or a tool result (name, content
//in arguments); not packed: holds pointers
//------------------------------------------------------------
typedef struct
{
    const char * name;
    const char * arguments;
} qml_tool_call_t;

QML_EXTERN_C_END

#endif // QML_TYPES_H
