// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_qkvf.h
//
// QKVF — QML KV Tensor Format: the LOGICAL KV of a token range.
//
// QKVF is not the physical KV. It fixes what the K and V tensors mean
// (shape, dtype, position range, RoPE state) and leaves the device memory
// layout (blocks, pages, tiles) to the backend (model/backend,
// engine/kvsched). The KV Materializer converts between the two.
//
// Only K and V are cached. Q is recomputed for every new token, so the
// "QKV state" of a session is stored as K and V plus the QTF they cover.
//
// Logical payload layout, one entry per cached layer l = 0..n_layer-1:
//   K_l : [n_tokens][n_head_kv][head_dim_k]  dtype_k
//   V_l : [n_tokens][n_head_kv][head_dim_v]  dtype_v
// Codec INT8_ABSMAX stores int8 values plus one fp16 scale per
// (token, head) group of head_dim values (qml-router vLLM INT8 at-rest).
// dtype_k = dtype_v = QML_DTYPE_I8 (the pool itself holds such values;
// codec RAW): per layer K_l is [n_head_kv][head_dim] uint8 codes and V_l
// is [n_head_kv][head_dim] codes followed by 128 bytes: the K scales
// (f16 per head, 16 bytes), the V scales (16 bytes), the rest unused.
// code = round(value / scale) + 128, scale = absmax / 127 per (token,
// head), value = (code - 128) scale.
//
// K is stored after RoPE (k_roped = 1) because that is what attention
// reads. Such K is valid only at the positions it was computed for:
// a range can be reused at pos0 only, and a renumbering (TAWT) makes it
// stale unless the backend re-rotates it.
//
// The geometry depends only on qml_hparams_t, so a GGUF model and a
// safetensors model of one checkpoint describe their KV identically.

#ifndef QML_QKVF_H
#define QML_QKVF_H

#include "qml_model.h"

QML_EXTERN_C_BEGIN

#define QML_QKVF_MAGIC 0x46564B51u // "QKVF"
// the payload ends with the recurrent states (qml_exec_state_save) at pos0 + n_tokens, after the KV rows
#define QML_QKVF_FLAG_STATE 0x0001u
// the payload starts with a qml_qkvf_desc_ext_t: the fingerprint of the model description the KV rows and states were
// made under (qml/qml_model_desc.h); rows and states follow it. Segments
// without the flag (written before 2026-10-16) carry none and are checked as before (model fingerprint, geometry)
#define QML_QKVF_FLAG_DESC 0x0002u
// storage format 2: a qml_qkvf_blocks_ext_t follows the description extension (or
// the header); the store keeps the image in chunks of identity-block pieces. Images without the flag are format 1
#define QML_QKVF_FLAG_BLOCKS 0x0004u
// with QML_QKVF_FLAG_BLOCKS: a token digest per stored piece follows qml_qkvf_blocks_ext_t (32 bytes each, in position
// order; piece k's = SHA-256(piece k-1's | token ids of piece k), the first chained from the digest of the tokens before
// the range), and config.reserved[0] = piece rows, so the extension's size follows from the header
#define QML_QKVF_FLAG_DIGESTS 0x0008u

//------------------------------------------------------------
//Type : qml_kv_codec_t
//------------------------------------------------------------
typedef enum
{
    QML_KV_CODEC_RAW         = 0,
    QML_KV_CODEC_INT8_ABSMAX = 1,
} qml_kv_codec_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_qkvf_geometry_t
//------------------------------------------------------------
typedef struct
{
    uint64_t bytes_per_token;  // all layers, K + V, under dtype_k / dtype_v
    uint32_t n_layer;          // layers that own a KV cache
    uint32_t n_head_kv;
    uint32_t head_dim_k;
    uint32_t head_dim_v;
    uint32_t n_swa;            // sliding window, 0 = none
    uint16_t swa_pattern;
    uint16_t n_head_kv_swa;    // sliding-window layers' KV heads (Gemma 4 26B), 0 = n_head_kv (the former upper half of a
                               // 32-bit swa_pattern: 0 in earlier files)
    uint16_t dtype_k;          // qml_dtype_t
    uint16_t dtype_v;
    uint8_t  attn_kind;        // qml_attn_kind_t
    uint8_t  rope_kind;        // qml_rope_kind_t
    uint8_t  k_roped;          // 1 = K stored after RoPE
    uint8_t  v_in_k;           // 1 = V is the first head_dim_v values of the K row (MLA latent), no V row
    uint16_t head_dim_k_swa;   // sliding-window layers' widths (Gemma 4), 0 = head_dim_k / head_dim_v; a layer
    uint16_t head_dim_v_swa;   // is sliding-window when n_swa and layer % swa_pattern != swa_pattern - 1
} qml_qkvf_geometry_t;

//------------------------------------------------------------
//Type : qml_kv_config_t
//everything stored KV depends on. compared before any payload byte is
//read (engine/materializer/qml_validate.h).
//------------------------------------------------------------
typedef struct
{
    qml_qkvf_geometry_t geom;
    uint8_t  model_fp[QML_FINGERPRINT_SIZE];   // qml_model_base_t.fingerprint
    uint8_t  adapter_fp[QML_FINGERPRINT_SIZE]; // LoRA adapter, zero = none
    uint16_t codec;                            // qml_kv_codec_t
    uint16_t reserved[3];
} qml_kv_config_t;

//------------------------------------------------------------
//Type : qml_qkvf_header_t
//header of one serialized QKVF range (host buffer or segment payload)
//------------------------------------------------------------
typedef struct
{
    uint32_t        magic;          // QML_QKVF_MAGIC
    uint16_t        abi_version;
    uint16_t        flags;          // QML_QKVF_FLAG_*
    uint64_t        owner_hash;     // qml_identity_t.hash
    uint64_t        payload_bytes;  // bytes after this header
    int32_t         pos0;           // position of the first token
    uint32_t        n_tokens;
    qml_kv_config_t config;
    uint8_t         qtf_digest[32]; // qml_qtf_digest() of the covered range
} qml_qkvf_header_t;

//------------------------------------------------------------
//Type : qml_qkvf_tensor_t
//location of one layer's K or V inside a QKVF payload
//------------------------------------------------------------
typedef struct
{
    uint64_t offset;        // from the payload start
    uint64_t n_bytes;       // values (+ scales for INT8_ABSMAX)
    uint64_t scale_offset;  // INT8_ABSMAX scales, 0 otherwise
    uint32_t layer;
    uint8_t  kv;            // 0 = K, 1 = V
    uint8_t  reserved[3];
} qml_qkvf_tensor_t;

QML_PACK_END

//------------------------------------------------------------
//Type : qml_qkvf_desc_ext_t — first bytes of a payload with QML_QKVF_FLAG_DESC
//------------------------------------------------------------
typedef struct
{
    uint8_t desc_fp[32];    // qml_model_desc_t.fp
} qml_qkvf_desc_ext_t;

//------------------------------------------------------------
//Type : qml_qkvf_blocks_ext_t — the image's layout for the store's identity-block chunks (QML_QKVF_FLAG_BLOCKS)
//------------------------------------------------------------
typedef struct
{
    uint64_t row_bytes;     // bytes of one stored token row (RAW: bytes_per_token; INT8_ABSMAX: the encoded row)
    uint64_t state_bytes;   // recurrent states after the rows (0: none)
    uint16_t piece_rows;    // rows of a stored piece (a power of two dividing 256; piece_rows x row_bytes <= QML_ENC_PLAIN_CHUNK)
    uint16_t reserved[3];
} qml_qkvf_blocks_ext_t;

//------------------------------------------------------------
//Func : qml_qkvf_ext_bytes
//  in: h — header
// out: bytes at the start of the payload before the KV rows (the description and identity-block extensions present)
//------------------------------------------------------------
static inline uint32_t qml_qkvf_n_pieces(const qml_qkvf_header_t * h);
static inline uint64_t qml_qkvf_ext_bytes(const qml_qkvf_header_t * h)
{
    return ((h->flags & QML_QKVF_FLAG_DESC) ? sizeof(qml_qkvf_desc_ext_t) : 0) +
           ((h->flags & QML_QKVF_FLAG_BLOCKS) ? sizeof(qml_qkvf_blocks_ext_t) : 0) +
           ((h->flags & QML_QKVF_FLAG_BLOCKS) && (h->flags & QML_QKVF_FLAG_DIGESTS) ? 32ull * qml_qkvf_n_pieces(h) : 0);
}

//------------------------------------------------------------
//Func : qml_qkvf_n_pieces
//  in: h — header with QML_QKVF_FLAG_DIGESTS
// out: stored pieces of its range (piece rows config.reserved[0], on the absolute grid), 0 without the flag
//------------------------------------------------------------
static inline uint32_t qml_qkvf_n_pieces(const qml_qkvf_header_t * h)
{
    const uint32_t P = h->config.reserved[0];
    if (!(h->flags & QML_QKVF_FLAG_DIGESTS) || !P || !h->n_tokens || h->pos0 < 0)
        return 0;
    return QML_CAST(uint32_t, (QML_CAST(uint64_t, h->pos0) + h->n_tokens - 1) / P - QML_CAST(uint64_t, h->pos0) / P + 1);
}

QML_STATIC_ASSERT(sizeof(qml_qkvf_desc_ext_t) == 32,  "qml_qkvf_desc_ext_t layout");
QML_STATIC_ASSERT(sizeof(qml_qkvf_blocks_ext_t) == 24, "qml_qkvf_blocks_ext_t layout");
QML_STATIC_ASSERT(sizeof(qml_qkvf_geometry_t) == 44,  "qml_qkvf_geometry_t layout");
QML_STATIC_ASSERT(sizeof(qml_kv_config_t)     == 116, "qml_kv_config_t layout");
QML_STATIC_ASSERT(sizeof(qml_qkvf_header_t)   == 180, "qml_qkvf_header_t layout");
QML_STATIC_ASSERT(sizeof(qml_qkvf_tensor_t)   == 32,  "qml_qkvf_tensor_t layout");

//------------------------------------------------------------
//Func : qml_qkvf_geometry_from
//  in: hp — model hyper-parameters (either loader)
//  in: dtype_k, dtype_v — KV element types chosen at engine start
//  in: out (out) — geometry
// out: QML_OK, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
QML_API qml_status_t qml_qkvf_geometry_from(const qml_hparams_t * hp,
                                            qml_dtype_t dtype_k, qml_dtype_t dtype_v,
                                            qml_qkvf_geometry_t * out);

//------------------------------------------------------------
//Func : qml_qkvf_payload_bytes
// out: payload size for n_tokens under codec
//------------------------------------------------------------
QML_API uint64_t qml_qkvf_payload_bytes(const qml_qkvf_geometry_t * g, qml_kv_codec_t codec,
                                        uint32_t n_tokens);

//------------------------------------------------------------
//Func : qml_kv_config_equal
// out: 1 if KV written under a can be used under b, else 0
//------------------------------------------------------------
QML_API int qml_kv_config_equal(const qml_kv_config_t * a, const qml_kv_config_t * b);

QML_EXTERN_C_END

#endif // QML_QKVF_H
