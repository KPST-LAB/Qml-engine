// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_materializer.h
//
// ④ KV Materializer — turns persistent / logical state into executable KV.
//
//   QTF  -> QKVF      : prefill the token range (engine/exec) and export
//                       the produced K/V as a QKVF range
//   I-SKV -> QKVF     : read segment payloads (L2 or L3), open (AEAD),
//                       decode (codec), concatenate along the chain
//   QKVF -> Physical  : qml_kv_pool_copy_in into the slot span (one copy)
//   Physical -> QKVF  : qml_kv_pool_copy_out (capture path, then persist/)
//
// Before any payload byte is used the plan is validated
// (qml_validate.h): USE the chain, use a chain PREFIX and prefill the tail,
// or REBUILD everything from QTF.

#ifndef QML_MATERIALIZER_H
#define QML_MATERIALIZER_H

#include "engine/materializer/qml_validate.h"
#include "engine/kvsched/qml_kv_pool.h"
#include "model/backend/qml_backend.h"
#include "qml/qml_store.h"

QML_EXTERN_C_BEGIN

typedef struct qml_materializer qml_materializer_t; // opaque

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_mat_plan_t
//------------------------------------------------------------
typedef struct
{
    uint32_t n_from_kv;      // tokens restored from segments
    uint32_t n_prefill;      // tokens recomputed from QTF
    uint32_t n_segs;         // chain segments used
    uint32_t mismatch;       // QML_MM_* bits when REBUILD / PREFIX
    uint8_t  path;           // qml_restore_path_t
    uint8_t  source_tier;    // qml_kv_tier_t of the first segment
    uint8_t  leave_tail;     // in: rows past the stored KV are left to the caller (its next forward pass takes them with
                             // its own rows: one pass less) when some KV was read; out: 1 when it happened
    uint8_t  reserved[5];
    uint32_t us_kv;          // qml_materialize_run: segments read, decoded and copied to the slot (us)
    uint32_t us_prefill;     // qml_materialize_run: the tokens not covered computed (us)
} qml_mat_plan_t;

QML_PACK_END

struct qml_exec;

//------------------------------------------------------------
//Func : qml_materializer_create
//creates the materializer
//  in: store — segment payloads
//  in: be — backend
//  in: exec — executor used to prefill
//  in: run — KV config of the running engine
//  in: out (out) — materializer
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_materializer_create(qml_store_t * store, qml_backend_t * be,
                                     struct qml_exec * exec, const qml_kv_config_t * run,
                                     qml_materializer_t ** out);
//------------------------------------------------------------
//Func : qml_materializer_set_l2
//segment images are read from the L2 host tier first, the store when not held there
//  in: m — materializer; l2 — tier (not owned, NULL = none)
// out: none
//------------------------------------------------------------
void qml_materializer_set_l2(qml_materializer_t * m, struct qml_kv_l2 * l2);

//------------------------------------------------------------
//Func : qml_materializer_set_prefill_chunk
//tokens per forward pass when a restore computes rows from the token log (default 2048); the engine passes its
//prefill-only pass size, so a rebuilt session takes the same passes (and kernels) as a prompt
//  in: m; n — a multiple of 64 (other values are rounded down, at least 64)
// out: none
//------------------------------------------------------------
void qml_materializer_set_prefill_chunk(qml_materializer_t * m, uint32_t n);

//------------------------------------------------------------
//Func : qml_materializer_set_desc
//the model description fingerprint (qml_model_desc_t.fp): captures carry it (QML_QKVF_FLAG_DESC), restores refuse a
//segment that carries another (QML_MM_DESC, the session is computed again from its token log)
//  in: m; fp — 32 bytes, NULL = none (captures without it, nothing checked)
// out: none
//------------------------------------------------------------
void qml_materializer_set_desc(qml_materializer_t * m, const uint8_t * fp);

//------------------------------------------------------------
//Func : qml_materializer_destroy
//frees the materializer
//  in: m (NULL is a no-op)
// out: none
//------------------------------------------------------------
void         qml_materializer_destroy(qml_materializer_t * m);

//------------------------------------------------------------
//Func : qml_materialize_plan
//chooses the path for a session without moving any KV
//  in: chain — READY segment chain
//  in: qtf — live token log
// out: QML_OK
//------------------------------------------------------------
qml_status_t qml_materialize_plan(qml_materializer_t * m, const qml_identity_t * id,
                                  int64_t session_version, const qml_iskv_chain_t * chain,
                                  const qml_qtf_view_t * qtf, qml_mat_plan_t * out);

//------------------------------------------------------------
//Func : qml_materialize_run
//executes a plan into the slot span (I-SKV -> QKVF -> Physical, then
//prefill of the tail). runs engine-truth validation at the end.
// out: QML_OK, QML_ERR_MISMATCH (state discarded, caller rebuilds)
//------------------------------------------------------------
qml_status_t qml_materialize_run(qml_materializer_t * m, const qml_identity_t * id,
                                 const qml_mat_plan_t * plan, const qml_iskv_chain_t * chain,
                                 const qml_qtf_view_t * qtf, uint32_t slot);

//------------------------------------------------------------
//Func : qml_materialize_capture
//Physical -> QKVF host buffer for [pos0, pos0 + n_tokens), for persist/
//  in: out_buf (out) — malloc'd header + payload
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_materialize_capture(qml_materializer_t * m, const qml_identity_t * id,
                                     uint32_t slot,
                                     int32_t pos0, uint32_t n_tokens,
                                     const qml_qtf_view_t * qtf, void ** out_buf,
                                     uint64_t * out_bytes);

//------------------------------------------------------------
//Func : qml_materialize_capture_states
//as qml_materialize_capture, with recurrent states kept by the caller (the states at pos0 +
//n_tokens, saved when the slot's states stood there, e.g. at the system prefix end)
//  in: m; id; slot; pos0, n_tokens; qtf
//  in: states — qml_exec_state_bytes bytes standing at pos0 + n_tokens
//  in: out_buf (out), out_bytes (out)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_materialize_capture_states(qml_materializer_t * m, const qml_identity_t * id, uint32_t slot, int32_t pos0,
                                            uint32_t n_tokens, const qml_qtf_view_t * qtf, const void * states, void ** out_buf,
                                            uint64_t * out_bytes);

//------------------------------------------------------------
//Func : qml_kv_config_make
//KV configuration of a running engine (what stored KV must match)
//  in: m — model; dtype_k, dtype_v — KV types; codec — at-rest codec
//  in: out (out) — configuration
// out: QML_OK, QML_ERR_UNSUPPORTED (geometry)
//------------------------------------------------------------
qml_status_t qml_kv_config_make(const qml_model_base_t * m, qml_dtype_t dtype_k, qml_dtype_t dtype_v,
                                qml_kv_codec_t codec, qml_kv_config_t * out);

//------------------------------------------------------------
//Func : qml_materialize_last
//what the last qml_materialize_run actually did: the plan may change while
//running (a segment header that fails validation, a CRC error) and the
//rest is then prefilled
//  in: m — materializer; out (out) — effective plan (path, n_from_kv, n_prefill, mismatch)
// out: none
//------------------------------------------------------------
void qml_materialize_last(const qml_materializer_t * m, qml_mat_plan_t * out);

QML_EXTERN_C_END

#endif // QML_MATERIALIZER_H
