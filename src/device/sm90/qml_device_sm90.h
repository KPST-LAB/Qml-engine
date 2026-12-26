// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90.h — the H200 module's kernels (sm_90a, WGMMA + TMA), gathered into its device kernel set by
// qml_device_sm90.cpp (device/qml_device.h): the expert block of a pass (qml_device_sm90_moe.cu), split-wide short-pass
// attention and decode attention in any order (qml_device_sm90_attn.cu). Callers use the set, not these.

#pragma once

#include "attention/qml_attention.h"
#include "device/qml_device.h"

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------
//Func : sm90_moe_create / sm90_moe_destroy / sm90_moe_supported / sm90_moe_ffn
//the expert block (as qml_device_ops_t's moe entries)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
qml_tensor_status_t sm90_moe_create(void ** out);
void sm90_moe_destroy(void * m);
int sm90_moe_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width, int quant);
qml_tensor_status_t sm90_moe_ffn(void * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_attn_supported / sm90_attn_ws_bytes / sm90_attn
//split-wide attention of a short pass (as qml_device_ops_t's attn entries)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_attn_supported(const qml_attention_t * p);
size_t sm90_attn_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs);
qml_tensor_status_t sm90_attn(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_attn_dev_supported / sm90_attn_dev_ws_bytes / sm90_attn_dev
//decode attention of a step with sums in any order (as qml_device_ops_t's attn_dev entries)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_attn_dev_supported(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
size_t sm90_attn_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
qml_tensor_status_t sm90_attn_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                  cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_i8_supported / sm90_i8_rows / sm90_i8_gemm
//weight matmuls with int8 operands (as qml_device_ops_t's i8 entries; qml_device_sm90_i8.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_i8_supported(int w_type, uint32_t n_rows, uint32_t K);
uint32_t sm90_i8_rows(uint32_t T);
qml_tensor_status_t sm90_i8_gemm(const qml_device_i8_gemm_t * g, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_i8_group_supported / sm90_i8_group_gemm
//the device set's i8_group_supported / i8_group_gemm (device/qml_device.h)
//------------------------------------------------------------
int sm90_i8_group_supported(int w_type, uint32_t n_rows, uint32_t K);
qml_tensor_status_t sm90_i8_group_gemm(const qml_device_i8_group_t * g, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_gdn_supported / sm90_gdn
//a prefill pass's gated delta net (as qml_device_ops_t's gdn entries; device/qml_device_sm90_gdn.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_gdn_supported(const qml_tensor_gdn_t * p);
qml_tensor_status_t sm90_gdn(const qml_tensor_gdn_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_mhc_supported / sm90_mhc_route / sm90_mhc_mix_route
//a gated hyper-connection site's read of many rows, with the previous site's mix or not (as qml_device_ops_t's mhc entries;
//engine/device/qml_device_sm90_mhc.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_mhc_supported(const qml_tensor_mhc_t * p);
qml_tensor_status_t sm90_mhc_route(const qml_tensor_mhc_t * p, cudaStream_t st);
qml_tensor_status_t sm90_mhc_mix_route(const qml_tensor_mhc_t * mix, const qml_tensor_mhc_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_dense_supported / sm90_dense
//a decode step's dense product of few token rows (as qml_device_ops_t's dense entries; device/qml_device_sm90_dense.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_dense_supported(const qml_tensor_dense_call_t * c);
qml_tensor_status_t sm90_dense(const qml_tensor_dense_call_t * c, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_dense_set_supported / sm90_dense_set
//several dense calls of a decode step on the same token rows in one launch (as qml_device_ops_t's dense_set entries)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_dense_set_supported(const qml_tensor_dense_call_t * c, uint32_t n);
qml_tensor_status_t sm90_dense_set(const qml_tensor_dense_call_t * c, uint32_t n, cudaStream_t st);

//------------------------------------------------------------
//Func : sm90_mvq_rows_supported / sm90_mvq_rows
//the device set's mvq_rows_supported / mvq_rows (device/qml_device.h; qml_device_sm90_mv.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm90_mvq_rows_supported(const qml_tensor_mv_t * p);
qml_tensor_status_t sm90_mvq_rows(const qml_tensor_mv_t * p, cudaStream_t st);

#ifdef __cplusplus
}
#endif
