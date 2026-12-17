// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_qsf.h
//
// QSF — QML State Format: the top-level persistent representation of one
// session. It bundles the canonical state (metadata + QTF) with optional
// KV (I-SKV segments, a cache that can always be rebuilt from QTF).
//
// Where QSF is used:
//   - export / import / migration between processes or hosts (interop/)
//   - point-in-time snapshot of a session (control: BACKUP_NOW)
// Inside a running store the same data lives decomposed in SQLite (meta,
// token log, archive, segment index) and LMDB (segment payloads); QSF is
// its serialized form, and a QSF without KV sections is still complete.
//
// File layout:
//   qml_qsf_header_t
//   qml_qsf_section_t[n_sections]
//   section payloads (each 64-byte aligned)

#ifndef QML_QSF_H
#define QML_QSF_H

#include "qml_session.h"
#include "qml_iskv.h"
#include "qml_qtf.h"

QML_EXTERN_C_BEGIN

struct qml_store;

#define QML_QSF_MAGIC     0x31465351u // "QSF1"
#define QML_QSF_ALIGN     64

//------------------------------------------------------------
//Type : qml_qsf_sec_type_t
//------------------------------------------------------------
typedef enum
{
    QML_QSF_SEC_META         = 1, // qml_session_meta_t
    QML_QSF_SEC_QTF_LIVE     = 2, // QTF of the live window
    QML_QSF_SEC_QTF_ARCHIVE  = 3, // QTF of turns moved out by TAWT
    QML_QSF_SEC_OPLOG        = 4, // qml_op_record_t[]
    QML_QSF_SEC_ISKV_INDEX   = 5, // qml_iskv_segment_t[]
    QML_QSF_SEC_ISKV_DATA    = 6, // QKVF payloads, in index order (optional)
    QML_QSF_SEC_KEYREF       = 7, // qml_session_key_t (wrapped DEK, encrypted QSF only)
} qml_qsf_sec_type_t;

#define QML_QSF_F_ENCRYPTED  0x0001 // sections are AEAD ciphertext under the session DEK
#define QML_QSF_F_HAS_KV  0x0002 // ISKV_DATA present

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_qsf_header_t
//------------------------------------------------------------
typedef struct
{
    uint32_t       magic;            // QML_QSF_MAGIC
    uint16_t       abi_version;      // 2 since 2026-10-11 (int64 turn numbers in token and segment rows); 1 is read
    uint16_t       flags;            // QML_QSF_F_*
    int64_t        session_version;
    int64_t        created_us;
    uint32_t       n_sections;
    uint32_t       header_crc32;     // over this header (crc field = 0) + section table
    qml_identity_t id;               // owner (may be remapped on import)
    uint8_t        model_fp[32];     // model the KV sections were built for
    uint8_t        vocab_fp[32];     // tokenizer of the QTF sections
} qml_qsf_header_t;

//------------------------------------------------------------
//Type : qml_qsf_section_t
//------------------------------------------------------------
typedef struct
{
    uint64_t offset;      // from file start, QML_QSF_ALIGN aligned
    uint64_t n_bytes;
    uint32_t crc32;
    uint16_t type;        // qml_qsf_sec_type_t
    uint16_t flags;       // QML_QSF_F_ENCRYPTED per section
} qml_qsf_section_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_qsf_header_t)  == 616, "qml_qsf_header_t layout");
QML_STATIC_ASSERT(sizeof(qml_qsf_section_t) == 24,  "qml_qsf_section_t layout");

//------------------------------------------------------------
//Func : qml_qsf_write
//serializes one session from the store into a QSF file: META, QTF_LIVE and QTF_ARCHIVE (token
//rows, qml_token_rec_t form), with_kv: ISKV_INDEX + ISKV_DATA (the READY chain's QKVF images).
//A session with the encryption option is exported with every section encrypted under its DEK
//(QML_QSF_F_ENCRYPTED) and its wrapped DEK in KEYREF: reading it back needs the same KEK.
//  in: store — open store; id — session; with_kv — 1 = include the KV
//  in: model_fp, vocab_fp — fingerprints of the engine (header; NULL = zero)
//  in: path — output file (written to path + ".tmp", then renamed)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_qsf_write(struct qml_store * store, const qml_identity_t * id, int with_kv, const uint8_t * model_fp,
                                   const uint8_t * vocab_fp, const char * path);

//------------------------------------------------------------
//Func : qml_qsf_read
//loads a QSF file into the store as session dest (its own identity when NULL), which must not
//hold tokens yet. Token rows are refused under another tokenizer (vocab_fp differs); KV
//sections are dropped when model_fp differs or is NULL (a restore then rebuilds from the rows).
//An encrypted export gets a new DEK for dest (the store re-encrypts on write).
//The file is not trusted: section sizes are bounded by the file, KV images must match their headers,
//token ids must lie in the vocabulary.
//  in: store; path; dest (NULL = the file's identity); model_fp, vocab_fp — engine (NULL = no check / no KV)
//  in: n_vocab — vocabulary size (0 = ids not checked); out_id (out, may be NULL) — identity written
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_INTEGRITY (CRC / tag), QML_ERR_MISMATCH (tokenizer),
//      QML_ERR_STATE (dest has tokens), store errors
//------------------------------------------------------------
QML_API qml_status_t qml_qsf_read(struct qml_store * store, const char * path, const qml_identity_t * dest,
                                  const uint8_t * model_fp, const uint8_t * vocab_fp, uint32_t n_vocab, qml_identity_t * out_id);

QML_EXTERN_C_END

#endif // QML_QSF_H
