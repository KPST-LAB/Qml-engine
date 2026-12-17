// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/qml_qtf.cpp — QTF serialization, views, range digests.

#include "qml/qml_qtf.h"
#include "common/qml_common.h"

#include <cstring>

//------------------------------------------------------------
//Func : qml_qtf_bytes
//  in: n_tokens — tokens
// out: serialized size of a QTF with n_tokens tokens
//------------------------------------------------------------
extern "C" uint64_t qml_qtf_bytes(uint32_t n_tokens)
{
    return sizeof(qml_qtf_header_t) + QML_CAST(uint64_t, n_tokens) * (4 + 4 + 8 + 1 + 1);
}

//------------------------------------------------------------
//Func : qml_qtf_build
//serializes token records into a QTF buffer (columns), fills n_tokens,
//n_turns and the digest of the token ids
//  in: hdr — header template
//  in: recs, n — records with consecutive pos
//  in: dst (out), dst_bytes — buffer of qml_qtf_bytes(n) bytes
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
extern "C" qml_status_t qml_qtf_build(const qml_qtf_header_t * hdr, const qml_token_rec_t * recs, uint32_t n, void * dst,
                                      uint64_t dst_bytes)
{
    if (dst_bytes < qml_qtf_bytes(n))
        return qml_error_set(QML_ERR_INVALID_ARG, "qtf: buffer %llu < %llu", QML_CAST(unsigned long long, dst_bytes),
                             QML_CAST(unsigned long long, qml_qtf_bytes(n)));
    for (uint32_t i = 1; i < n; i++)
        if (recs[i].pos != recs[i - 1].pos + 1)
            return qml_error_set(QML_ERR_INVALID_ARG, "qtf: position gap at %u", i);
    qml_qtf_header_t h = *hdr;
    h.magic = QML_QTF_MAGIC;
    h.abi_version = QML_ABI_VERSION;
    h.n_tokens = n;
    h.pos0 = n ? recs[0].pos : hdr->pos0;
    h.n_turns = 0;
    uint8_t * p = QML_PTR_CAST(uint8_t *, dst) + sizeof h;
    int32_t * tok = QML_CAST(int32_t *, QML_CAST(void *, p));
    int32_t * pos = tok + n;
    int64_t * turn = QML_CAST(int64_t *, QML_CAST(void *, pos + n));
    uint8_t * role = QML_PTR_CAST(uint8_t *, turn + n);
    uint8_t * flags = role + n;
    for (uint32_t i = 0; i < n; i++)
    {
        tok[i] = recs[i].token_id;
        pos[i] = recs[i].pos;
        turn[i] = recs[i].turn_no;
        role[i] = recs[i].role;
        flags[i] = recs[i].flags;
        h.n_turns += (recs[i].flags & QML_TOK_TURN_START) ? 1 : 0;
    }
    qml_sha256(tok, QML_CAST(size_t, n) * 4, h.digest);
    memcpy(dst, &h, sizeof h);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_qtf_view
//maps a serialized QTF buffer
//  in: buf, bytes — serialized QTF
//  in: out (out) — view (points into buf)
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
extern "C" qml_status_t qml_qtf_view(const void * buf, uint64_t bytes, qml_qtf_view_t * out)
{
    const qml_qtf_header_t * h = QML_PTR_CAST(const qml_qtf_header_t *, buf);
    if (bytes < sizeof *h || h->magic != QML_QTF_MAGIC || bytes < qml_qtf_bytes(h->n_tokens))
        return qml_error_set(QML_ERR_FORMAT, "qtf: bad header or size");
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, buf) + sizeof *h;
    uint32_t n = h->n_tokens;
    out->hdr = h;
    out->token_id = QML_CAST(const int32_t *, QML_CAST(const void *, p));
    out->pos = out->token_id + n;
    out->turn_no = QML_CAST(const int64_t *, QML_CAST(const void *, out->pos + n));
    out->role = QML_PTR_CAST(const uint8_t *, out->turn_no + n);
    out->flags = out->role + n;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_qtf_digest
//SHA-256 of token_id over [from, from + n) — the identity of a token range,
//compared with a segment's qtf_digest
//  in: v — view; from, n — index range
//  in: out (out) — 32 bytes
// out: none
//------------------------------------------------------------
extern "C" void qml_qtf_digest(const qml_qtf_view_t * v, uint32_t from, uint32_t n, uint8_t out[32])
{
    qml_sha256(v->token_id + from, QML_CAST(size_t, n) * 4, out);
}

//------------------------------------------------------------
//Func : qml_qtf_turn_end
//  in: v — view; from — index to search from
// out: index after the next QML_TOK_EOG token at or after from, or QML_ERR_NOT_FOUND
//------------------------------------------------------------
extern "C" int64_t qml_qtf_turn_end(const qml_qtf_view_t * v, uint32_t from)
{
    for (uint32_t i = from; i < v->hdr->n_tokens; i++)
        if (v->flags[i] & QML_TOK_EOG)
            return QML_CAST(int64_t, i) + 1;
    return QML_ERR_NOT_FOUND;
}
