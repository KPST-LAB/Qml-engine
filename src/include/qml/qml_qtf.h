// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_qtf.h
//
// QTF — QML Token Tensor Format.
// Token sequence of a session as a columnar tensor. It is the in-memory
// and serialized form of the token log (the canonical state;
// "The token log: the engine-agnostic carrier"). Every KV the engine holds
// is derived from a QTF range, so QTF is what the KV Materializer
// prefills from and what a KV segment is checked against.
//
// Serialized layout (all little-endian, columns contiguous):
//   qml_qtf_header_t
//   int32_t  token_id[n_tokens]
//   int32_t  pos[n_tokens]
//   int64_t  turn_no[n_tokens]    (8-byte aligned: the header and the two int32 columns end on 8)
//   uint8_t  role[n_tokens]       qml_turn_role_t
//   uint8_t  flags[n_tokens]      QML_TOK_* bits
// "QTF1" (before 2026-10-11) had a uint16_t turn_no column; QTF is built in memory only, so no QTF1 is read.
//
// Token ids are meaningful only under one tokenizer, so the header
// carries the vocabulary fingerprint; a QTF from another tokenizer is
// re-tokenized from text, never reused as ids.

#ifndef QML_QTF_H
#define QML_QTF_H

#include "qml_identity.h"

QML_EXTERN_C_BEGIN

#define QML_QTF_MAGIC 0x32465451u // "QTF2": int64 turn numbers (2026-10-11; "QTF1" had uint16)

//------------------------------------------------------------
//Type : qml_turn_role_t
//------------------------------------------------------------
typedef enum
{
    QML_TURN_NONE      = 0,
    QML_TURN_SYSTEM    = 1,
    QML_TURN_USER      = 2,
    QML_TURN_ASSISTANT = 3,
    QML_TURN_TOOL      = 4,
    QML_TURN_INJECTED  = 5, // retrieval / connector text placed by the engine
} qml_turn_role_t;

#define QML_TOK_EOG        0x01 // end-of-turn id
#define QML_TOK_TURN_START 0x02 // first token of a turn
#define QML_TOK_SYSTEM_PFX 0x04 // part of the system prefix (exempt from TAWT)
#define QML_TOK_CONTROL    0x08 // control / special token (only trusted sources may produce one)
#define QML_TOK_TRANSIENT  0x10 // in the slot for one turn only (peer records of an agents shared session): never stored
#define QML_TOK_KV_IMPORTED 0x20 // its KV came from another session (qml_engine_kv_import): a rebuild computes it again here
#define QML_TOK_RECALLED   0x40 // an archived turn RIG put back into the context (turn mode): a copy of a stored turn, kept in
                                // the slot and the token log, never indexed, exported or counted as a turn again
#define QML_TOK_IMAGE      0x80 // an image row (Qwen3.5 <|image_pad|>): its input row comes from the vision encoder over the
                                // attachment the session's image table names (qml_image), not from its token

//------------------------------------------------------------
//Type : qml_tok_source_t
//who produced the text of a turn. Decides whether special-token strings
//in the text are parsed as control tokens (trusted) or encoded as plain
//text (untrusted), and is kept per turn for audit and for TAWT / RIG.
//  ENGINE     chat template scaffolding the engine itself emits
//  OPERATOR   tenant administrator content (system prompt, policy text)
//  USER       end-user message
//  ASSISTANT  this model's own output (ids, never re-tokenized)
//  TOOL       tool / connector result: web search, RSS, OCR, API calls
//  RETRIEVAL  archive / RAG / ontology text injected by the engine
//  PEER_MODEL output of another model handed over as text
//------------------------------------------------------------
typedef enum
{
    QML_SRC_ENGINE     = 0,
    QML_SRC_OPERATOR   = 1,
    QML_SRC_USER       = 2,
    QML_SRC_ASSISTANT  = 3,
    QML_SRC_TOOL       = 4,
    QML_SRC_RETRIEVAL  = 5,
    QML_SRC_PEER_MODEL = 6,
} qml_tok_source_t;

//------------------------------------------------------------
//Type : qml_tok_trust_t
//------------------------------------------------------------
typedef enum
{
    QML_TRUST_TRUSTED   = 0, // ENGINE, OPERATOR: special-token strings become control tokens
    QML_TRUST_UNTRUSTED = 1, // everything else: special-token strings stay plain text
} qml_tok_trust_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_qtf_header_t
//------------------------------------------------------------
typedef struct
{
    uint32_t magic;            // QML_QTF_MAGIC
    uint16_t abi_version;      // QML_ABI_VERSION
    uint16_t flags;            // reserved
    uint64_t owner_hash;       // qml_identity_t.hash
    int64_t  session_version;  // version at serialization time
    int32_t  pos0;             // position of the first token
    uint32_t n_tokens;
    uint32_t n_turns;
    uint32_t reserved;
    uint8_t  vocab_fp[32];     // tokenizer fingerprint
    uint8_t  digest[32];       // hash of token_id[0..n_tokens)
} qml_qtf_header_t;

//------------------------------------------------------------
//Type : qml_token_rec_t
//row form of one QTF element (SQLite qml_token_log row). 24 bytes since 2026-10-11 (int64 turn_no
//at the end); the 16-byte form before it (uint16 turn_no after token_id) is read from older encrypted
//token blocks and QSF files only (store/qml_token_rec_v1.h)
//------------------------------------------------------------
typedef struct
{
    int32_t  pos;
    int32_t  seq_id;
    int32_t  token_id;
    uint8_t  role;             // qml_turn_role_t
    uint8_t  flags;            // QML_TOK_* bits
    uint8_t  reserved[2];
    int64_t  turn_no;          // stored turn (question and answer share it), 1.. per session
} qml_token_rec_t;

//------------------------------------------------------------
//Type : qml_turn_meta_t
//one turn's provenance (row of qml_turn; token rows carry turn_no only)
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;       // session identity hash
    uint64_t source_ref;       // FNV-1a of the source name: tool id ("web_search", "rss:<feed>"),
                               // connector, peer model fingerprint; 0 = none
    int64_t  created_us;
    int32_t  pos0;             // first position of the turn
    uint32_t n_tokens;
    uint8_t  role;             // qml_turn_role_t
    uint8_t  source;           // qml_tok_source_t
    uint8_t  trust;            // qml_tok_trust_t
    uint8_t  n_control;        // control tokens in the turn (> 0 in an untrusted turn = violation)
    uint8_t  reserved[4];
    int64_t  turn_no;
} qml_turn_meta_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_qtf_header_t) == 104, "qml_qtf_header_t layout");
QML_STATIC_ASSERT(sizeof(qml_turn_meta_t) == 48, "qml_turn_meta_t layout");

//------------------------------------------------------------
//Func : qml_tok_source_trust
//trust level of a source
//  in: source — qml_tok_source_t
// out: QML_TRUST_TRUSTED for ENGINE and OPERATOR, QML_TRUST_UNTRUSTED otherwise
//------------------------------------------------------------
static inline qml_tok_trust_t qml_tok_source_trust(qml_tok_source_t source)
{
    return (source == QML_SRC_ENGINE || source == QML_SRC_OPERATOR) ? QML_TRUST_TRUSTED : QML_TRUST_UNTRUSTED;
}
QML_STATIC_ASSERT(sizeof(qml_token_rec_t)  == 24,  "qml_token_rec_t layout");

//------------------------------------------------------------
//Type : qml_qtf_view_t (not packed: column pointers)
//read-only view over a serialized QTF or over in-memory columns
//------------------------------------------------------------
typedef struct
{
    const qml_qtf_header_t * hdr;
    const int32_t *          token_id;
    const int32_t *          pos;
    const int64_t *          turn_no;
    const uint8_t *          role;
    const uint8_t *          flags;
} qml_qtf_view_t;

//------------------------------------------------------------
//Func : qml_qtf_bytes
// out: serialized size of a QTF with n_tokens tokens
//------------------------------------------------------------
QML_API uint64_t qml_qtf_bytes(uint32_t n_tokens);

//------------------------------------------------------------
//Func : qml_qtf_build
//serializes token records into a QTF buffer
//  in: hdr — header template (n_tokens, digest are filled)
//  in: recs, n — records with consecutive pos
//  in: dst (out), dst_bytes — buffer of qml_qtf_bytes(n) bytes
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_qtf_build(const qml_qtf_header_t * hdr, const qml_token_rec_t * recs,
                                   uint32_t n, void * dst, uint64_t dst_bytes);

//------------------------------------------------------------
//Func : qml_qtf_view
//maps a serialized QTF buffer
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
QML_API qml_status_t qml_qtf_view(const void * buf, uint64_t bytes, qml_qtf_view_t * out);

//------------------------------------------------------------
//Func : qml_qtf_digest
//hash of token_id over [from, from + n): identity of a token range, compared with a segment's qtf_digest
//  in: v — QTF view
//  in: from, n — range
//  in: out (out) — 32 bytes
// out: none
//------------------------------------------------------------
QML_API void qml_qtf_digest(const qml_qtf_view_t * v, uint32_t from, uint32_t n, uint8_t out[32]);

//------------------------------------------------------------
//Func : qml_qtf_turn_end
//  in: from — index to search from
// out: index after the next QML_TOK_EOG token at or after from, or QML_ERR_NOT_FOUND
//------------------------------------------------------------
QML_API int64_t qml_qtf_turn_end(const qml_qtf_view_t * v, uint32_t from);

QML_EXTERN_C_END

#endif // QML_QTF_H
