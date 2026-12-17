// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_iskv.h
//
// I-SKV — Identity-Indexed Segmented KV.
// The persistent KV of a session is a chain of segments keyed by
// (owner identity hash, seg_id), never by content hash. Each segment holds
// one QKVF range:
//
//   CHECKPOINT : self-contained KV for [pos0, pos0 + n_tokens), pos0 = 0
//   DELTA      : KV for a range that continues its parent segment
//   REF        : copy-on-write reference to another owner's segment (not used:
//                a shared system prefix is an engine-owned session whose
//                segments are read into the new session, tenant share_scope)
//
// Restore of a session up to position p = materialize the chain
// CHECKPOINT -> DELTA -> ... that ends at or before p; tokens after the
// chain end are prefilled from QTF. This generalizes qml-router's single
// per-session blob:
//   - capture_min_delta growth   -> one DELTA instead of rewriting the blob
//   - prefix restore              -> restore a chain prefix, prefill the tail
//   - shared prefix blocks        -> REF with ref_count
// Segment boundaries are placed at turn ends (QML_TOK_EOG), so a chain
// prefix always ends on a whole turn. TAWT renumbers positions, which
// makes every segment after the cut STALE (K is stored after RoPE).

#ifndef QML_ISKV_H
#define QML_ISKV_H

#include "qml_qkvf.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_seg_kind_t
//------------------------------------------------------------
typedef enum
{
    QML_SEG_CHECKPOINT = 1,
    QML_SEG_DELTA      = 2,
    QML_SEG_REF        = 3,
} qml_seg_kind_t;

//------------------------------------------------------------
//Type : qml_seg_state_t
//------------------------------------------------------------
typedef enum
{
    QML_SEG_WRITING = 0, // persister has not committed it yet
    QML_SEG_READY   = 1,
    QML_SEG_STALE   = 2, // token range changed (TAWT, edit); kept until swept
} qml_seg_state_t;

//------------------------------------------------------------
//Type : qml_kv_tier_t
//------------------------------------------------------------
typedef enum
{
    QML_TIER_NONE = 0,
    QML_TIER_L1   = 1, // device memory
    QML_TIER_L2   = 2, // pinned host RAM
    QML_TIER_L3   = 3, // store (LMDB / NVMe)
} qml_kv_tier_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_seg_key_t
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;  // qml_identity_t.hash
    uint32_t seg_id;      // 1.. per owner, 0 = none
    uint32_t reserved;
} qml_seg_key_t;

//------------------------------------------------------------
//Type : qml_iskv_segment_t
//one segment (row of qml_iskv_segment). payload = one QKVF range
//(qml_qkvf_header_t + data) stored in LMDB chunks.
//------------------------------------------------------------
typedef struct
{
    qml_seg_key_t key;
    qml_seg_key_t parent;          // previous segment in the chain (seg_id 0 = none)
    qml_seg_key_t ref_target;      // REF only: segment being referenced
    int64_t       session_version; // version at capture
    int64_t       created_us;
    int64_t       last_used_us;    // L3 LRU
    uint64_t      payload_bytes;   // stored bytes (encoded, maybe encrypted)
    int32_t       pos0;
    uint32_t      n_tokens;
    uint32_t      ref_count;       // REF segments pointing here
    uint32_t      n_chunks;        // LMDB chunks
    int64_t       turn_first;      // int64 since 2026-10-11 (uint16 before: 136-byte rows in QSF abi 1)
    int64_t       turn_last;
    uint8_t       kind;            // qml_seg_kind_t
    uint8_t       state;           // qml_seg_state_t
    uint8_t       tier;            // highest tier holding it (qml_kv_tier_t)
    uint8_t       encrypted;       // 1 = chunks are AEAD ciphertext
    uint8_t       reserved2[4];
    uint8_t       qtf_digest[32];  // covered token range
} qml_iskv_segment_t;

//------------------------------------------------------------
//Type : qml_iskv_chain_t
//ordered segments that reconstruct [0, n_tokens) of a session
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;
    uint32_t n_segs;
    uint32_t n_tokens;      // tokens covered by the chain
    uint32_t max_segs;
    uint32_t reserved;
    qml_iskv_segment_t * segs;
} qml_iskv_chain_t;

//------------------------------------------------------------
//Type : qml_iskv_policy_t
//------------------------------------------------------------
typedef struct
{
    uint32_t min_delta_tokens;   // growth below this is not captured (qml-router 512)
    uint32_t max_chain;          // compact deltas into a checkpoint above this length
    uint32_t align_to_turn;      // 1 = cut segments at turn ends
    uint32_t reserved;
} qml_iskv_policy_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_seg_key_t)      == 16,  "qml_seg_key_t layout");
QML_STATIC_ASSERT(sizeof(qml_iskv_segment_t) == 152, "qml_iskv_segment_t layout");

//------------------------------------------------------------
//Func : qml_iskv_plan_capture
//decides what to persist after a turn
//  in: chain — current READY chain
//  in: n_tokens_live — tokens now resident for the session
//  in: turn_end — last turn-end position <= n_tokens_live
//  in: pol — policy
//  in: out (out) — segment to write (kind, pos0, n_tokens filled)
// out: QML_OK (write out), QML_EMPTY (growth below min delta: nothing to write)
//------------------------------------------------------------
QML_API qml_status_t qml_iskv_plan_capture(const qml_iskv_chain_t * chain, uint32_t n_tokens_live,
                                  uint32_t turn_end, const qml_iskv_policy_t * pol,
                                  qml_iskv_segment_t * out);

//------------------------------------------------------------
//Func : qml_iskv_chain_upto
//selects the longest READY chain prefix ending at or before pos
// out: tokens covered by the selected prefix
//------------------------------------------------------------
QML_API uint32_t qml_iskv_chain_upto(const qml_iskv_chain_t * chain, uint32_t pos,
                                     uint32_t * out_n_segs);

QML_EXTERN_C_END

#endif // QML_ISKV_H
