// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_validate.h
//
// Configuration checks and self-healing restore
// ("Configuration checks and self-healing restore"), applied per
// I-SKV segment before the Materializer reads its payload:
//   USE     : every segment of the chain matches config, owner, version
//             and its QTF digest -> restore the chain
//   PREFIX  : a leading part of the chain matches -> restore it, prefill
//             the rest from QTF
//   REBUILD : nothing usable (model / adapter / geometry change, foreign
//             lineage, rollback, AEAD failure) -> prefill from QTF

#ifndef QML_VALIDATE_H
#define QML_VALIDATE_H

#include "qml/qml_iskv.h"
#include "qml/qml_qtf.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_restore_path_t
//------------------------------------------------------------
typedef enum
{
    QML_RESTORE_USE     = 0,
    QML_RESTORE_PREFIX  = 1,
    QML_RESTORE_REBUILD = 2,
} qml_restore_path_t;

#define QML_MM_MODEL      0x0001 // model fingerprint
#define QML_MM_ADAPTER    0x0002 // LoRA adapter fingerprint
#define QML_MM_GEOMETRY   0x0004 // layers / heads / dims / dtype / RoPE state
#define QML_MM_CTX        0x0008 // chain longer than the slot context
#define QML_MM_TOKENS     0x0010 // segment qtf_digest differs (foreign lineage, edit)
#define QML_MM_VERSION    0x0020 // segment newer than the session (rollback / replay)
#define QML_MM_OWNER      0x0040 // segment owner differs from the identity
#define QML_MM_INTEGRITY  0x0080 // CRC or AEAD failure
#define QML_MM_STALE      0x0100 // segment marked STALE (TAWT)
#define QML_MM_VOCAB      0x0200 // QTF built by another tokenizer
#define QML_MM_DESC       0x0400 // segment made under another model description (QML_QKVF_FLAG_DESC fingerprint)

//------------------------------------------------------------
//Func : qml_validate_segment
//  in: seg — segment row
//  in: hdr — its QKVF header (NULL = header not read yet: config not checked)
//  in: run — configuration of the running engine
//  in: id, session_version — requested identity and current version
//  in: qtf — live token log
// out: QML_MM_* bits, 0 = usable
//------------------------------------------------------------
uint32_t qml_validate_segment(const qml_iskv_segment_t * seg, const qml_qkvf_header_t * hdr,
                              const qml_kv_config_t * run, const qml_identity_t * id,
                              int64_t session_version, const qml_qtf_view_t * qtf);

//------------------------------------------------------------
//Func : qml_qkvf_route
//where one streamed piece of a stored QKVF image goes, past its header: KV rows first, then recurrent states. The
//stored image is not trusted (a store written by someone else): a piece reaching past the sizes the
//header gives is refused instead of being copied past the buffers
//  in: rel — offset of the piece past the header; bytes — its length
//  in: kv_bytes, st_bytes — KV rows and state bytes the header gives
//  in: kv_n (out) — bytes of KV rows (at row offset rel); st_off, st_n (out) — state offset and bytes
// out: QML_OK, QML_ERR_FORMAT (past the image)
//------------------------------------------------------------
qml_status_t qml_qkvf_route(uint64_t rel, uint64_t bytes, uint64_t kv_bytes, uint64_t st_bytes, uint64_t * kv_n, uint64_t * st_off,
                            uint64_t * st_n);

//------------------------------------------------------------
//Func : qml_validate_engine_truth
//after materialization, compares the tokens the physical KV covers with
//the QTF; a difference discards the restored state
// out: QML_OK, QML_ERR_MISMATCH
//------------------------------------------------------------
qml_status_t qml_validate_engine_truth(uint32_t n_materialized, const qml_qtf_view_t * qtf);

QML_EXTERN_C_END

#endif // QML_VALIDATE_H
