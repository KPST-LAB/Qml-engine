// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_kv_codec.cpp — at-rest KV codecs: RAW, INT8_ABSMAX (per head, fp16 scale).

#include "engine/materializer/qml_kv_codec.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace
{
const uint32_t k_max_groups = 1u << 16;   // heads of one token row (layers x KV heads x 2)
}

//------------------------------------------------------------
//Func : qml_kv_int8_groups
//  in: g; widths (out, NULL = count only); max
// out: groups, 0 = not encodable
//------------------------------------------------------------
uint32_t qml_kv_int8_groups(const qml_qkvf_geometry_t * g, uint32_t * widths, uint32_t max)
{
    if (!g || g->dtype_k != QML_DTYPE_F16 || g->dtype_v != QML_DTYPE_F16 || !g->n_layer || !g->n_head_kv)
        return 0;
    uint32_t n = 0;
    uint64_t elems = 0;
    auto add = [&](uint32_t heads, uint32_t w) {
        for (uint32_t h = 0; h < heads; h++)
        {
            if (widths && n < max)
                widths[n] = w;
            n++;
            elems += w;
        }
    };
    // the pool's row: K row then V row per layer, each layer at its kind's widths (qml_kv_pool_create)
    for (uint32_t l = 0; l < g->n_layer; l++)
    {
        const bool swa = g->head_dim_k_swa && g->n_swa && g->swa_pattern && l % g->swa_pattern != QML_CAST(uint32_t, g->swa_pattern) - 1;
        const uint32_t hkv = swa && g->n_head_kv_swa ? g->n_head_kv_swa : g->n_head_kv;
        add(hkv, swa ? g->head_dim_k_swa : g->head_dim_k);
        if (!g->v_in_k)
            add(hkv, swa ? g->head_dim_v_swa : g->head_dim_v);
    }
    if (n > k_max_groups || (widths && n > max) || elems * 2 != g->bytes_per_token)
        return 0;
    return n;
}

//------------------------------------------------------------
//Func : qml_kv_int8_row_bytes
//  in: widths, n
// out: encoded row bytes
//------------------------------------------------------------
uint64_t qml_kv_int8_row_bytes(const uint32_t * widths, uint32_t n)
{
    uint64_t b = 0;
    for (uint32_t i = 0; i < n; i++)
        b += widths[i] + 2;
    return b;
}

//------------------------------------------------------------
//Func : qml_kv_int8_encode_rows
//  in: widths, n; src, src_stride; n_rows; dst (out)
// out: none
//------------------------------------------------------------
void qml_kv_int8_encode_rows(const uint32_t * widths, uint32_t n, const void * src, uint64_t src_stride, uint32_t n_rows, void * dst)
{
    const qml_cpu_ops_t * ops = qml_cpu_ops();
    uint64_t vals = 0;
    for (uint32_t i = 0; i < n; i++)
        vals += widths[i];
    const uint64_t row = vals + 2ull * n;
    for (uint32_t r = 0; r < n_rows; r++)
    {
        const uint16_t * x = QML_CAST(const uint16_t *, QML_CAST(const void *, QML_PTR_CAST(const uint8_t *, src) + QML_CAST(uint64_t, r) * src_stride));
        int8_t * q = QML_PTR_CAST(int8_t *, QML_PTR_CAST(uint8_t *, dst) + QML_CAST(uint64_t, r) * row);
        uint8_t * sc = QML_PTR_CAST(uint8_t *, dst) + QML_CAST(uint64_t, r) * row + vals;
        for (uint32_t gi = 0; gi < n; gi++)
        {
            uint16_t s16;
            ops->kv_int8_enc(x, widths[gi], q, &s16);
            memcpy(sc + 2ull * gi, &s16, sizeof s16);
            x += widths[gi];
            q += widths[gi];
        }
    }
}

//------------------------------------------------------------
//Func : qml_kv_int8_decode_rows
//  in: widths, n; src; n_rows; dst (out), dst_stride
// out: none
//------------------------------------------------------------
void qml_kv_int8_decode_rows(const uint32_t * widths, uint32_t n, const void * src, uint32_t n_rows, void * dst, uint64_t dst_stride)
{
    const qml_cpu_ops_t * ops = qml_cpu_ops();
    uint64_t vals = 0;
    for (uint32_t i = 0; i < n; i++)
        vals += widths[i];
    const uint64_t row = vals + 2ull * n;
    for (uint32_t r = 0; r < n_rows; r++)
    {
        const int8_t * q = QML_PTR_CAST(const int8_t *, QML_PTR_CAST(const uint8_t *, src) + QML_CAST(uint64_t, r) * row);
        const uint8_t * sc = QML_PTR_CAST(const uint8_t *, src) + QML_CAST(uint64_t, r) * row + vals;
        uint16_t * x = QML_CAST(uint16_t *, QML_CAST(void *, QML_PTR_CAST(uint8_t *, dst) + QML_CAST(uint64_t, r) * dst_stride));
        for (uint32_t gi = 0; gi < n; gi++)
        {
            uint16_t s16;
            memcpy(&s16, sc + 2ull * gi, sizeof s16);
            ops->kv_int8_dec(q, widths[gi], s16, x);
            x += widths[gi];
            q += widths[gi];
        }
    }
}

//------------------------------------------------------------
//Func : qml_kv_codec_encode
//  in: hdr — header of the RAW range; src — RAW payload past its extension (qml_qkvf_ext_bytes)
//  in: codec — target codec
//  in: dst (out), dst_bytes — encoded payload
// out: QML_OK, QML_ERR_INVALID_ARG (buffer), QML_ERR_UNSUPPORTED (codec / geometry)
//------------------------------------------------------------
qml_status_t qml_kv_codec_encode(const qml_qkvf_header_t * hdr, const void * src, qml_kv_codec_t codec, void * dst,
                                 uint64_t dst_bytes)
{
    if (hdr->payload_bytes < qml_qkvf_ext_bytes(hdr))
        return QML_ERR_INVALID_ARG;
    const uint64_t pb = hdr->payload_bytes - qml_qkvf_ext_bytes(hdr);   // rows and states
    if (codec == QML_KV_CODEC_RAW)
    {
        if (dst_bytes < pb)
            return QML_ERR_INVALID_ARG;
        memcpy(dst, src, pb);
        return QML_OK;
    }
    if (codec != QML_KV_CODEC_INT8_ABSMAX)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STATE, QML_E_UNSUPPORTED), "kv codec %d not built", QML_CAST(int, codec));
    const qml_qkvf_geometry_t & g = hdr->config.geom;
    std::vector<uint32_t> w(k_max_groups);
    const uint32_t n = qml_kv_int8_groups(&g, w.data(), QML_CAST(uint32_t, w.size()));
    const uint64_t raw_kv = QML_CAST(uint64_t, hdr->n_tokens) * g.bytes_per_token;
    if (!n || pb < raw_kv)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STATE, QML_E_UNSUPPORTED), "kv codec int8: KV not F16 or rows of another size");
    const uint64_t enc_kv = QML_CAST(uint64_t, hdr->n_tokens) * qml_kv_int8_row_bytes(w.data(), n), st = pb - raw_kv;
    if (dst_bytes < enc_kv + st)
        return QML_ERR_INVALID_ARG;
    qml_kv_int8_encode_rows(w.data(), n, src, g.bytes_per_token, hdr->n_tokens, dst);
    memcpy(QML_PTR_CAST(uint8_t *, dst) + enc_kv, QML_PTR_CAST(const uint8_t *, src) + raw_kv, st);    // recurrent states as they are
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_codec_decode
//  in: hdr — header of the encoded range; src — payload past its extension (qml_qkvf_ext_bytes)
//  in: dst (out), dst_bytes — RAW rows and states
// out: QML_OK, QML_ERR_FORMAT (codec unknown or size)
//------------------------------------------------------------
qml_status_t qml_kv_codec_decode(const qml_qkvf_header_t * hdr, const void * src, void * dst, uint64_t dst_bytes)
{
    if (hdr->payload_bytes < qml_qkvf_ext_bytes(hdr))
        return qml_error_set(QML_ERR_FORMAT, "kv codec: payload of %llu bytes", QML_CAST(unsigned long long, hdr->payload_bytes));
    const uint64_t pb = hdr->payload_bytes - qml_qkvf_ext_bytes(hdr);   // rows and states
    if (hdr->config.codec == QML_KV_CODEC_RAW)
    {
        if (dst_bytes < pb)
            return qml_error_set(QML_ERR_FORMAT, "kv codec raw / %llu bytes", QML_CAST(unsigned long long, dst_bytes));
        memcpy(dst, src, pb);
        return QML_OK;
    }
    const qml_qkvf_geometry_t & g = hdr->config.geom;
    std::vector<uint32_t> w(k_max_groups);
    const uint32_t n = hdr->config.codec == QML_KV_CODEC_INT8_ABSMAX ? qml_kv_int8_groups(&g, w.data(), QML_CAST(uint32_t, w.size())) : 0;
    const uint64_t enc_kv = n ? QML_CAST(uint64_t, hdr->n_tokens) * qml_kv_int8_row_bytes(w.data(), n) : 0, raw_kv = QML_CAST(uint64_t, hdr->n_tokens) * g.bytes_per_token;
    if (!n || pb < enc_kv || dst_bytes < raw_kv + (pb - enc_kv))
        return qml_error_set(QML_ERR_FORMAT, "kv codec %u / %llu bytes", hdr->config.codec, QML_CAST(unsigned long long, dst_bytes));
    qml_kv_int8_decode_rows(w.data(), n, src, hdr->n_tokens, dst, g.bytes_per_token);
    memcpy(QML_PTR_CAST(uint8_t *, dst) + raw_kv, QML_PTR_CAST(const uint8_t *, src) + enc_kv, pb - enc_kv);
    return QML_OK;
}
