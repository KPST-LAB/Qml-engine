// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_kv_codec.h
//
// QKVF payload encoding at rest. RAW: values as exported. INT8_ABSMAX:
// per (token, head) group of head_dim values, one fp16 scale + int8
// values (qml-router vLLM INT8 at-rest; compute stays in dtype_k/dtype_v).
// Encryption (AEAD per chunk, sessions with the encryption option) runs after encoding (security/qml_keyring.h).
//
// INT8_ABSMAX layout: a token row of the KV pool is, layer by layer, the K row (n_head_kv heads of head_dim_k
// values) and the V row (n_head_kv heads of head_dim_v; none with MLA, where V is inside K), at each layer kind's
// widths (Gemma 4 sliding-window layers). Every head is one group: scale = absmax / 127 (fp16), value =
// round(x / scale) in [-127, 127]. An encoded token row is [int8 values of every group | fp16 scales of every
// group] (qml_qkvf_payload_bytes gives the same size); recurrent states after the KV rows stay as they are.
// Decoding gives F16 values whose re-encoding is the same bytes (the scale of a group is its own largest value).
// Only F16 KV is encoded; other KV types are stored RAW.

#ifndef QML_KV_CODEC_H
#define QML_KV_CODEC_H

#include "qml/qml_qkvf.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Func : qml_kv_codec_encode
//  in: hdr — header of the RAW range (config.codec = RAW)
//  in: src — RAW payload
//  in: codec — target codec
//  in: dst (out), dst_bytes — buffer of qml_qkvf_payload_bytes(codec) bytes (plus the recurrent states)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_UNSUPPORTED (geometry not encodable)
//------------------------------------------------------------
qml_status_t qml_kv_codec_encode(const qml_qkvf_header_t * hdr, const void * src,
                                 qml_kv_codec_t codec, void * dst, uint64_t dst_bytes);

//------------------------------------------------------------
//Func : qml_kv_codec_decode
//  in: hdr — header of the encoded range
//  in: dst (out) — RAW payload buffer (n_tokens x bytes_per_token, plus the recurrent states)
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_kv_codec_decode(const qml_qkvf_header_t * hdr, const void * src,
                                 void * dst, uint64_t dst_bytes);

//------------------------------------------------------------
//Func : qml_kv_int8_groups
//the heads of one token row in pool order
//  in: g — geometry; widths (out) — values per group (NULL: count only); max — room in widths
// out: groups, 0 when the geometry is not encodable (KV not F16, or the groups do not make bytes_per_token)
//------------------------------------------------------------
uint32_t qml_kv_int8_groups(const qml_qkvf_geometry_t * g, uint32_t * widths, uint32_t max);

//------------------------------------------------------------
//Func : qml_kv_int8_row_bytes
//  in: widths, n — groups of a token row
// out: bytes of one encoded token row
//------------------------------------------------------------
uint64_t qml_kv_int8_row_bytes(const uint32_t * widths, uint32_t n);

//------------------------------------------------------------
//Func : qml_kv_int8_encode_rows
//  in: widths, n — groups; src — F16 token rows, src_stride bytes apart; n_rows
//  in: dst (out) — n_rows encoded rows, back to back
// out: none
//------------------------------------------------------------
void qml_kv_int8_encode_rows(const uint32_t * widths, uint32_t n, const void * src, uint64_t src_stride, uint32_t n_rows, void * dst);

//------------------------------------------------------------
//Func : qml_kv_int8_decode_rows
//  in: widths, n — groups; src — encoded rows, back to back; n_rows
//  in: dst (out) — F16 token rows, dst_stride bytes apart
// out: none
//------------------------------------------------------------
void qml_kv_int8_decode_rows(const uint32_t * widths, uint32_t n, const void * src, uint32_t n_rows, void * dst, uint64_t dst_stride);

QML_EXTERN_C_END

#endif // QML_KV_CODEC_H
