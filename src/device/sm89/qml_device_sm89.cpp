// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm89.cpp — the RTX 4090 module's device kernel set (device/qml_device.h). The expert
// block and short-pass attention have no sm_89 kernel yet: their entries answer "not supported", and the runner runs those
// layers on its generic paths (expert layers on the generic expert kernels, attention on qml_attention_run and the cuDNN
// plans). Decode attention in any order: qml_device_sm89_attn.cu. Grouped int8 expert matmuls (the expert-major path of
// qml_tensor_moe_decode and the runner's grouped prefill) and the int8 matmul of one matrix (a short pass's weight
// matmuls with batch_invariant 0): qml_device_sm89_i8.cu. A decode step's int8-input matvec of several rows with the one-row
// kernel's bits: qml_device_sm89_mv.cu.

#include "device/qml_device.h"
#include "device/sm89/qml_device_sm89.h"

namespace
{
char g_moe_handle;      // the expert block's handle: there is no state to keep

const qml_device_ops_t k_set = { "sm89 mma.sync", sm89_moe_create, sm89_moe_destroy, sm89_moe_supported, sm89_moe_ffn,
                                  sm89_attn_supported, sm89_attn_ws_bytes, sm89_attn, sm89_i8_supported, sm89_i8_rows, sm89_i8_gemm,
                                  sm89_i8_group_supported, sm89_i8_group_gemm, sm89_attn_dev_supported, sm89_attn_dev_ws_bytes, sm89_attn_dev,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  3,      // mhc_dot_warps: 192 blocks at 260 outputs (RTX 4090 Qwen4 site 6.05 -> 5.20 us)
                                  1,      // mhc_q8r: Q8_0 rows read as they are (RTX 4090 site 6.85 + 6.55 -> 5.20 + 5.14 us)
                                  0, 0, 0, sm89_mvq_rows_supported, sm89_mvq_rows };
}   // namespace

//------------------------------------------------------------
//Func : sm89_moe_create
//  in: out (out) — the handle
// out: QML_TENSOR_OK
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_moe_create(void ** out)
{
    *out = &g_moe_handle;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : sm89_moe_destroy
//  in: m — the handle
// out: none
//------------------------------------------------------------
extern "C" void sm89_moe_destroy(void * m)
{
    (void) m;
}

//------------------------------------------------------------
//Func : sm89_moe_supported
//  in: weight types, sizes, quant
// out: 0 (no sm_89 expert block: the runner's generic expert kernels)
//------------------------------------------------------------
extern "C" int sm89_moe_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width, int quant)
{
    (void) gate_type, (void) up_type, (void) down_type, (void) hidden, (void) width, (void) quant;
    return 0;
}

//------------------------------------------------------------
//Func : sm89_moe_ffn
//  in: m, f, quant, st
// out: QML_TENSOR_E_ARG (never called: sm89_moe_supported takes nothing)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_moe_ffn(void * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st)
{
    (void) m, (void) f, (void) quant, (void) st;
    return QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : sm89_attn_supported
//  in: p
// out: 0 (no sm_89 split kernel: qml_attention_run)
//------------------------------------------------------------
extern "C" int sm89_attn_supported(const qml_attention_t * p)
{
    (void) p;
    return 0;
}

//------------------------------------------------------------
//Func : sm89_attn_ws_bytes
//  in: p, seqs, n_seqs
// out: 0
//------------------------------------------------------------
extern "C" size_t sm89_attn_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    (void) p, (void) seqs, (void) n_seqs;
    return 0;
}

//------------------------------------------------------------
//Func : sm89_attn
//  in: p, seqs, n_seqs, ws, ws_bytes, st
// out: QML_TENSOR_E_ARG (never called: sm89_attn_supported takes nothing)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_attn(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws,
                                         size_t ws_bytes, cudaStream_t st)
{
    (void) p, (void) seqs, (void) n_seqs, (void) ws, (void) ws_bytes, (void) st;
    return QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : sm89_ops
//  in: none
// out: the set
//------------------------------------------------------------
extern "C" const qml_device_ops_t * sm89_ops(void)
{
    return &k_set;
}
