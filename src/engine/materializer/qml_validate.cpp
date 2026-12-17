// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_validate.cpp — may a stored segment be used?

#include "engine/materializer/qml_validate.h"
#include "common/qml_common.h"

#include <cstring>

//------------------------------------------------------------
//Func : qml_validate_segment
//  in: seg — segment row
//  in: hdr — its QKVF header (NULL = header not read yet: config not checked)
//  in: run — configuration of the running engine
//  in: id, session_version — requested identity and current version
//  in: qtf — live token log (NULL = token range not checked)
// out: QML_MM_* bits, 0 = usable
//------------------------------------------------------------
uint32_t qml_validate_segment(const qml_iskv_segment_t * seg, const qml_qkvf_header_t * hdr, const qml_kv_config_t * run,
                              const qml_identity_t * id, int64_t session_version, const qml_qtf_view_t * qtf)
{
    uint32_t mm = 0;
    if (seg->key.owner_hash != id->hash)
        mm |= QML_MM_OWNER;
    if (seg->state == QML_SEG_STALE)
        mm |= QML_MM_STALE;
    if (seg->session_version > session_version)
        mm |= QML_MM_VERSION;
    if (qtf)
    {
        int64_t from = QML_CAST(int64_t, seg->pos0) - qtf->hdr->pos0;
        if (from < 0 || from + seg->n_tokens > qtf->hdr->n_tokens)
            mm |= QML_MM_TOKENS;
        else
        {
            uint8_t d[32];
            qml_qtf_digest(qtf, QML_CAST(uint32_t, from), seg->n_tokens, d);
            if (memcmp(d, seg->qtf_digest, 32) != 0)
                mm |= QML_MM_TOKENS;
        }
    }
    if (hdr)
    {
        if (hdr->owner_hash != id->hash)
            mm |= QML_MM_OWNER;
        if (hdr->pos0 != seg->pos0 || hdr->n_tokens != seg->n_tokens || memcmp(hdr->qtf_digest, seg->qtf_digest, 32) != 0)
            mm |= QML_MM_TOKENS;
        if (memcmp(hdr->config.model_fp, run->model_fp, sizeof run->model_fp) != 0)
            mm |= QML_MM_MODEL;
        if (memcmp(hdr->config.adapter_fp, run->adapter_fp, sizeof run->adapter_fp) != 0)
            mm |= QML_MM_ADAPTER;
        if (memcmp(&hdr->config.geom, &run->geom, sizeof run->geom) != 0)
            mm |= QML_MM_GEOMETRY;
    }
    return mm;
}

//------------------------------------------------------------
//Func : qml_qkvf_route
//  in: rel, bytes; kv_bytes, st_bytes; kv_n, st_off, st_n (out)
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_qkvf_route(uint64_t rel, uint64_t bytes, uint64_t kv_bytes, uint64_t st_bytes, uint64_t * kv_n, uint64_t * st_off,
                            uint64_t * st_n)
{
    *kv_n = *st_off = *st_n = 0;
    const uint64_t total = kv_bytes + st_bytes;
    if (kv_bytes > UINT64_MAX / 2 || st_bytes > UINT64_MAX / 2 || rel > total || bytes > total - rel)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_FORMAT), "segment piece at %llu (+%llu) past its %llu bytes",
                             QML_CAST(unsigned long long, rel), QML_CAST(unsigned long long, bytes), QML_CAST(unsigned long long, total));
    *kv_n = rel >= kv_bytes ? 0 : (bytes < kv_bytes - rel ? bytes : kv_bytes - rel);
    *st_n = bytes - *kv_n;
    *st_off = *st_n ? rel + *kv_n - kv_bytes : 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_validate_engine_truth
//the physical KV must cover exactly the live token log
//  in: n_materialized — tokens now in the slot
//  in: qtf — live token log
// out: QML_OK, QML_ERR_MISMATCH
//------------------------------------------------------------
qml_status_t qml_validate_engine_truth(uint32_t n_materialized, const qml_qtf_view_t * qtf)
{
    if (n_materialized != qtf->hdr->n_tokens)
        return qml_error_set(QML_ERR_MISMATCH, "materialized %u of %u tokens", n_materialized, qtf->hdr->n_tokens);
    return QML_OK;
}
