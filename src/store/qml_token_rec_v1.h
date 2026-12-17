// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/qml_token_rec_v1.h — token rows and segment index rows as stored before 2026-10-11 (uint16 turn
// numbers). Read only: encrypted token blocks of 16-byte rows and QSF files of abi 1 are converted to the
// current qml_token_rec_t / qml_iskv_segment_t when read. Nothing writes them.

#ifndef QML_TOKEN_REC_V1_H
#define QML_TOKEN_REC_V1_H

#include "qml/qml_iskv.h"
#include "qml/qml_qtf.h"

#include <cstring>

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_token_rec_v1_t — qml_token_rec_t before 2026-10-11
//------------------------------------------------------------
typedef struct
{
    int32_t  pos;
    int32_t  seq_id;
    int32_t  token_id;
    uint16_t turn_no;
    uint8_t  role;
    uint8_t  flags;
} qml_token_rec_v1_t;

//------------------------------------------------------------
//Type : qml_iskv_segment_v1_t — qml_iskv_segment_t before 2026-10-11 (QSF abi 1 ISKV_INDEX rows)
//------------------------------------------------------------
typedef struct
{
    qml_seg_key_t key;
    qml_seg_key_t parent;
    qml_seg_key_t ref_target;
    int64_t       session_version;
    int64_t       created_us;
    int64_t       last_used_us;
    uint64_t      payload_bytes;
    int32_t       pos0;
    uint32_t      n_tokens;
    uint32_t      ref_count;
    uint32_t      n_chunks;
    uint16_t      turn_first;
    uint16_t      turn_last;
    uint8_t       kind;
    uint8_t       state;
    uint8_t       tier;
    uint8_t       encrypted;
    uint8_t       qtf_digest[32];
} qml_iskv_segment_v1_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_token_rec_v1_t) == 16, "qml_token_rec_v1_t layout");
QML_STATIC_ASSERT(sizeof(qml_iskv_segment_v1_t) == 136, "qml_iskv_segment_v1_t layout");

//------------------------------------------------------------
//Func : qml_token_rec_from_v1
//converts 16-byte rows to the current form
//  in: src — n rows of qml_token_rec_v1_t (any alignment); n; dst (out) — n rows
// out: none
//------------------------------------------------------------
static inline void qml_token_rec_from_v1(const void * src, size_t n, qml_token_rec_t * dst)
{
    for (size_t i = 0; i < n; i++)
    {
        qml_token_rec_v1_t o;
        memcpy(&o, QML_PTR_CAST(const uint8_t *, src) + i * sizeof o, sizeof o);
        qml_token_rec_t r;
        memset(&r, 0, sizeof r);
        r.pos = o.pos;
        r.seq_id = o.seq_id;
        r.token_id = o.token_id;
        r.turn_no = o.turn_no;
        r.role = o.role;
        r.flags = o.flags;
        dst[i] = r;
    }
}

//------------------------------------------------------------
//Func : qml_iskv_segment_from_v1
//  in: src — one qml_iskv_segment_v1_t (any alignment); dst (out)
// out: none
//------------------------------------------------------------
static inline void qml_iskv_segment_from_v1(const void * src, qml_iskv_segment_t * dst)
{
    qml_iskv_segment_v1_t o;
    memcpy(&o, src, sizeof o);
    memset(dst, 0, sizeof *dst);
    dst->key = o.key;
    dst->parent = o.parent;
    dst->ref_target = o.ref_target;
    dst->session_version = o.session_version;
    dst->created_us = o.created_us;
    dst->last_used_us = o.last_used_us;
    dst->payload_bytes = o.payload_bytes;
    dst->pos0 = o.pos0;
    dst->n_tokens = o.n_tokens;
    dst->ref_count = o.ref_count;
    dst->n_chunks = o.n_chunks;
    dst->turn_first = o.turn_first;
    dst->turn_last = o.turn_last;
    dst->kind = o.kind;
    dst->state = o.state;
    dst->tier = o.tier;
    dst->encrypted = o.encrypted;
    memcpy(dst->qtf_digest, o.qtf_digest, sizeof o.qtf_digest);
}

#endif // QML_TOKEN_REC_V1_H
