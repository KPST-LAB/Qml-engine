// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_qmlt.h
//
// QMLT — QML Tokenizer format: one self-contained file that fixes the
// meaning of token ids. The runtime (model/tokenizer) executes only this IR;
// GGUF tokenizer keys and HF tokenizer.json are converter inputs
// (qml_tokenizer_save_qmlt, tools/tok_families.py qmlt). Chat templates are
// not part of tokenization semantics and are not in the fingerprint.
//
// File layout (little endian, pack(1)):
//   qml_qmlt_header_t
//   qml_qmlt_section_t[n_sections]
//   section payloads, each QML_QMLT_ALIGN aligned, in section-table order
//
// Sections (each exactly once, order META, STAGES, VOCAB, ATTR, MERGES):
//   META    qml_qmlt_meta_t
//   STAGES  n_stage NUL-terminated stage strings:
//           "R" + regex   HF Split, behavior Isolated (QML_QMLT_DIALECT)
//           "D1" / "D"    HF Digits, individual / grouped
//   VOCAB   uint32_t off[n_vocab + 1], then the token texts (byte-level form,
//           no terminators); token i = bytes [off[i], off[i+1])
//   ATTR    uint8_t[n_vocab] qml_tok_attr_t
//   MERGES  int32_t[n_merges][2] (left id, right id) in rank order
//
// Versioning: abi_version changes with the container layout, ir_version with
// the meaning of any IR field or stage kind (the "op set"); a runtime refuses
// a newer ir_version instead of guessing.
//
// Fingerprint (normative): SHA-256 over, in order,
//   each of these strings followed by one NUL byte:
//     QML_QMLT_IR_TAG, meta.dialect, meta.unicode, "bpe-byte-level",
//     "none" | "nfc", "merges" | "ignore_merges", every stage string
//   uint32_t n_vocab
//   for every token: text bytes, NUL, attr byte
//   for every merge: int32_t left, int32_t right
// Equal fingerprints mean equal tokenization; QTF / QSF headers store it as
// vocab_fp, so a token log is never read under another tokenizer.

#ifndef QML_QMLT_H
#define QML_QMLT_H

#include "qml_types.h"

QML_EXTERN_C_BEGIN

#define QML_QMLT_MAGIC     0x544C4D51u          // "QMLT"
#define QML_QMLT_ABI       1                    // container layout
#define QML_QMLT_IR        1                    // tokenizer IR / stage kinds
#define QML_QMLT_ALIGN     64
#define QML_QMLT_IR_TAG    "qml-tok-ir/1"
#define QML_QMLT_DIALECT   "onig-subset/1"      // regex subset of model/tokenizer/qml_pretok.h

//------------------------------------------------------------
//Type : qml_qmlt_sec_type_t
//------------------------------------------------------------
typedef enum
{
    QML_QMLT_SEC_META   = 1,
    QML_QMLT_SEC_STAGES = 2,
    QML_QMLT_SEC_VOCAB  = 3,
    QML_QMLT_SEC_ATTR   = 4,
    QML_QMLT_SEC_MERGES = 5,
} qml_qmlt_sec_type_t;

//------------------------------------------------------------
//Type : qml_qmlt_model_t — tokenization model of the IR
//------------------------------------------------------------
typedef enum
{
    QML_QMLT_MODEL_BPE_BYTE = 1,   // byte-level BPE (GPT-2 byte alphabet)
    QML_QMLT_MODEL_SPM      = 2,   // reserved: SentencePiece BPE with byte fallback
    QML_QMLT_MODEL_UNIGRAM  = 3,   // reserved
    QML_QMLT_MODEL_WPM      = 4,   // reserved
} qml_qmlt_model_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_qmlt_header_t
//------------------------------------------------------------
typedef struct
{
    uint32_t magic;              // QML_QMLT_MAGIC
    uint16_t abi_version;        // QML_QMLT_ABI
    uint16_t ir_version;         // QML_QMLT_IR
    uint32_t n_sections;
    uint32_t header_crc32;       // CRC-32C over this header (field = 0) + section table
    uint64_t file_size;
    uint8_t  fingerprint[32];    // see above
    uint8_t  reserved[8];
} qml_qmlt_header_t;

//------------------------------------------------------------
//Type : qml_qmlt_section_t
//------------------------------------------------------------
typedef struct
{
    uint64_t offset;             // from file start, QML_QMLT_ALIGN aligned
    uint64_t n_bytes;
    uint32_t crc32;              // CRC-32C of the payload
    uint16_t type;               // qml_qmlt_sec_type_t
    uint16_t flags;              // 0
} qml_qmlt_section_t;

//------------------------------------------------------------
//Type : qml_qmlt_meta_t — META payload
//------------------------------------------------------------
typedef struct
{
    uint32_t n_vocab;
    uint32_t n_merges;
    int32_t  bos_id;             // -1 = none (policy, not in the fingerprint)
    int32_t  eos_id;             // -1 = none
    uint8_t  model;              // qml_qmlt_model_t
    uint8_t  normalizer;         // 0 none, 1 NFC
    uint8_t  ignore_merges;
    uint8_t  add_bos;
    uint8_t  n_stage;
    uint8_t  reserved[3];
    char     pre[32];            // GGUF tokenizer.ggml.pre of the family
    char     family[32];
    char     dialect[64];        // QML_QMLT_DIALECT
    char     unicode[96];        // Unicode table tag the IR was built with
} qml_qmlt_meta_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_qmlt_header_t)  == 64,  "qml_qmlt_header_t layout");
QML_STATIC_ASSERT(sizeof(qml_qmlt_section_t) == 24,  "qml_qmlt_section_t layout");
QML_STATIC_ASSERT(sizeof(qml_qmlt_meta_t)    == 248, "qml_qmlt_meta_t layout");

QML_EXTERN_C_END

#endif // QML_QMLT_H
