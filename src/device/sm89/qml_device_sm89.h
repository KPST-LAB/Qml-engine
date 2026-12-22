// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm89.h — the RTX 4090 module's kernels (sm_89, mma.sync; no TMA or WGMMA), gathered into its
// device kernel set by qml_device_sm89.cpp (device/qml_device.h): decode attention in any order
// (qml_device_sm89_attn.cu). Entries without an sm_89 kernel yet answer "not supported", so the runner takes its generic
// paths (qml_attention_run / cuDNN attention, the generic expert kernels).
// Callers use the set, not these.

#pragma once

#include "attention/qml_attention.h"
#include "device/qml_device.h"

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------
//Func : sm89_moe_create / sm89_moe_destroy / sm89_moe_supported / sm89_moe_ffn
//the expert block (as qml_device_ops_t's moe entries)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
qml_tensor_status_t sm89_moe_create(void ** out);
void sm89_moe_destroy(void * m);
int sm89_moe_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width, int quant);
qml_tensor_status_t sm89_moe_ffn(void * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st);

//------------------------------------------------------------
//Func : sm89_attn_supported / sm89_attn_ws_bytes / sm89_attn
//split-wide attention of a short pass (as qml_device_ops_t's attn entries)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm89_attn_supported(const qml_attention_t * p);
size_t sm89_attn_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs);
qml_tensor_status_t sm89_attn(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st);

//------------------------------------------------------------
//Func : sm89_i8_supported / sm89_i8_rows / sm89_i8_gemm / sm89_i8_group_supported / sm89_i8_group_gemm
//the device set's i8_supported / i8_rows / i8_gemm / i8_group_supported / i8_group_gemm (device/qml_device.h;
//qml_device_sm89_i8.cu)
//------------------------------------------------------------
int sm89_i8_supported(int w_type, uint32_t n_rows, uint32_t K);
uint32_t sm89_i8_rows(uint32_t T);
qml_tensor_status_t sm89_i8_gemm(const qml_device_i8_gemm_t * g, cudaStream_t st);
int sm89_i8_group_supported(int w_type, uint32_t n_rows, uint32_t K);
qml_tensor_status_t sm89_i8_group_gemm(const qml_device_i8_group_t * g, cudaStream_t st);

//------------------------------------------------------------
//Func : sm89_mvq_rows_supported / sm89_mvq_rows
//the device set's mvq_rows_supported / mvq_rows (device/qml_device.h; qml_device_sm89_mv.cu)
//------------------------------------------------------------
int sm89_mvq_rows_supported(const qml_tensor_mv_t * p);
qml_tensor_status_t sm89_mvq_rows(const qml_tensor_mv_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : sm89_attn_dev_supported / sm89_attn_dev_ws_bytes / sm89_attn_dev
//decode attention of a step with sums in any order (as qml_device_ops_t's attn_dev entries; qml_device_sm89_attn.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm89_attn_dev_supported(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
size_t sm89_attn_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
qml_tensor_status_t sm89_attn_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                  cudaStream_t st);

#ifdef __cplusplus
}
#endif
