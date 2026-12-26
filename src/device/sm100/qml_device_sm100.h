// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100.h — the sm100 kind of the device library (libqml_device):
// B200 (sm_100a) tcgen05 + Tensor Memory + TMA in qml_device_sm100_moe.cu; builds without that target link qml_device_sm100_stub.cpp
// (every call reports "not supported").

#pragma once

#include "device/qml_device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sm100_moe sm100_moe_t;

//------------------------------------------------------------
//Func : sm100_moe_create
//the whole expert block of a pass on tensor cores (sm100_moe_ffn); buffers grow with the largest pass seen
//  in: out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_moe_create(sm100_moe_t ** out);

//------------------------------------------------------------
//Func : sm100_moe_destroy
//  in: m (NULL is a no-op)
// out: none
//------------------------------------------------------------
void sm100_moe_destroy(sm100_moe_t * m);

//------------------------------------------------------------
//Func : sm100_moe_supported
//  in: gate_type, up_type, down_type — QML_TENSOR_T_* of the expert weights; hidden, width; quant — qml_device_quant_t
// out: 1 when this build and the current device run sm100_moe_ffn for them (gate and up of one type; Q3_K, Q4_K, Q5_K,
//      Q6_K, Q8_0, Q4_0; hidden and width multiples of 256)
//------------------------------------------------------------
int sm100_moe_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width, int quant);

//------------------------------------------------------------
//Func : sm100_moe_ffn
//sum[t] = sum over slots j in order of w[t][j] * down_e(silu(gate_e x_t) * up_e x_t), e = ids[t][j] (as qml_tensor_moe_ffn), on
//tensor cores in the given number format; queued on st without waiting, no read-back to the host
//  in: m; f — the block; quant — qml_device_quant_t; st
// out: status (QML_TENSOR_E_ARG: types, sizes or device refused, nothing launched)
//------------------------------------------------------------
qml_tensor_status_t sm100_moe_ffn(sm100_moe_t * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st);

//------------------------------------------------------------
// attention of short passes, split-wide definition: keys in 256-key splits at fixed
// positions; inside a split one S = Q K^T, the row's maximum over the split, p = exp2(s - m) once, the row sum per 32-key
// group as four partial sums (keys k mod 4, each in key order) added (s0 + s1) + (s2 + s3), the groups in order, P (f16)
// times V in one MMA chain; the splits merged in position order with qml_attention_run's merge formula. A row's bits depend only
// on its query and its keys (not on the other rows of the pass, nor on where the pass was cut). Another definition than
// qml_attention_run: about 8 % of bf16 outputs differ by about one unit in the last place.
//------------------------------------------------------------

//------------------------------------------------------------
//Func : sm100_attn_supported
//  in: p — call (dims, pool layout, options)
// out: 1 when this build and the current device run sm100_attn for it (head width 128, query heads per KV head dividing
//      128, no output gate, no sliding window or ring, pool rows a whole number per slot, 16-byte aligned rows)
//------------------------------------------------------------
int sm100_attn_supported(const qml_attention_t * p);

//------------------------------------------------------------
//Func : sm100_attn_ws_bytes
//  in: p — call (dims); seqs, n_seqs
// out: workspace bytes of sm100_attn (the split records)
//------------------------------------------------------------
size_t sm100_attn_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs);

//------------------------------------------------------------
//Func : sm100_attn
//causal attention of the pass's sequences over their slots' KV rows (as qml_attention_run: KV for 0 .. pos0 + n - 1 already in
//the pool) in the split-wide definition; queued on st without waiting
//  in: p — call (q f16 [n_all][HQ][D]; out bf16 or fp32 with out_f32); seqs, n_seqs (<= 128, one per slot); ws,
//      ws_bytes (sm100_attn_ws_bytes); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused: nothing launched), QML_TENSOR_E_SPACE, QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t sm100_attn(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_i8_supported / sm100_i8_rows / sm100_i8_gemm
//the device set's i8_supported / i8_rows / i8_gemm (device/qml_device.h; qml_device_sm100_i8_gemm.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm100_i8_supported(int w_type, uint32_t n_rows, uint32_t K);
uint32_t sm100_i8_rows(uint32_t T);
qml_tensor_status_t sm100_i8_gemm(const qml_device_i8_gemm_t * g, cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_i8_group_supported / sm100_i8_group_gemm
//the device set's i8_group_supported / i8_group_gemm (device/qml_device.h; qml_device_sm100_i8.cu): MXFP4 experts
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm100_i8_group_supported(int w_type, uint32_t n_rows, uint32_t K);
qml_tensor_status_t sm100_i8_group_gemm(const qml_device_i8_group_t * g, cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_attn_dev_supported / sm100_attn_dev_ws_bytes / sm100_attn_dev
//decode attention of a step with sums in any order (as qml_device_ops_t's attn_dev entries; range_k of qml_device_attn.cuh)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm100_attn_dev_supported(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
size_t sm100_attn_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);
qml_tensor_status_t sm100_attn_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                   cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_gdn_supported / sm100_gdn
//a prefill pass's gated delta net, the whole 64-token chunks in one kernel (as qml_device_ops_t's gdn entries;
//qml_device_sm100_gdn.cu)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
int sm100_gdn_supported(const qml_tensor_gdn_t * p);
qml_tensor_status_t sm100_gdn(const qml_tensor_gdn_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_mhc_supported / sm100_mhc_route
//a gated hyper-connection site's read of many rows (as qml_device_ops_t's mhc entries; device/qml_device_sm100_mhc.cu)
//  in: p — the site (qml_tensor_mhc_route's arguments); st
// out: 1 when the kind takes it / status
//------------------------------------------------------------
int sm100_mhc_supported(const qml_tensor_mhc_t * p);
qml_tensor_status_t sm100_mhc_route(const qml_tensor_mhc_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_dense_supported / sm100_dense
//a decode step's dense product of few token rows (as qml_device_ops_t's dense entries; device/qml_device_sm100_dense.cu)
//  in: c — the call; st
// out: 1 when the kind takes it / status
//------------------------------------------------------------
int sm100_dense_supported(const qml_tensor_dense_call_t * c);
qml_tensor_status_t sm100_dense(const qml_tensor_dense_call_t * c, cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_dense_set_supported / sm100_dense_set
//two storing dense calls on the same token rows in one launch (as qml_device_ops_t's dense_set entries)
//  in: c, n — the calls; st
// out: 1 when the kind takes them together / status
//------------------------------------------------------------
int sm100_dense_set_supported(const qml_tensor_dense_call_t * c, uint32_t n);
qml_tensor_status_t sm100_dense_set(const qml_tensor_dense_call_t * c, uint32_t n, cudaStream_t st);

//------------------------------------------------------------
//Func : sm100_moe_products
//a decode step's expert products (as qml_device_ops_t's moe_products entry; device/qml_device_sm100_experts.cu)
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_moe_products(const qml_tensor_moe_products_t * p, cudaStream_t st);

#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__
//------------------------------------------------------------
//Func : sm100_elect
//one lane of the warp (all 32 call it together) to issue tcgen05 products and commits. Under elect.sync the compiler knows that one lane
//runs the code; under a test of the thread index it puts a lane-election loop around every product, and a product that is issued late
//restarts the pipeline (B200, bf16, M 128, a wait and a commit every 4 products: 118 clocks a product, with this 65 - 70)
//  in: none
// out: true on that lane
//------------------------------------------------------------
__device__ __forceinline__ bool sm100_elect()
{
    uint32_t r;
    asm volatile("{\n.reg .pred p;\n.reg .b32 x;\nelect.sync x|p, -1;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(r)::"memory");
    return r != 0;
}
#endif
