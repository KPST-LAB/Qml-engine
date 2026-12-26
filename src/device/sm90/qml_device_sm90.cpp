// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90.cpp — the H200 module's device kernel set (device/qml_device.h): the WGMMA expert
// block and split-wide attention of qml_device_sm90_moe.cu / qml_device_sm90_attn.cu, the int8 weight matmul of qml_device_sm90_i8.cu,
// the gated delta net chunk kernel of qml_device_sm90_gdn.cu, the gated hyper-connection read of qml_device_sm90_mhc.cu, the
// dense product of a decode step's few token rows of qml_device_sm90_dense.cu, the int8-input matvec of several rows with the
// one-row kernel's bits of qml_device_sm90_mv.cu.

#include "device/qml_device.h"
#include "device/sm90/qml_device_sm90.h"

namespace
{
const qml_device_ops_t k_set = { "sm90 wgmma", sm90_moe_create, sm90_moe_destroy, sm90_moe_supported, sm90_moe_ffn,
                                  sm90_attn_supported, sm90_attn_ws_bytes, sm90_attn, sm90_i8_supported, sm90_i8_rows, sm90_i8_gemm,
                                  sm90_i8_group_supported, sm90_i8_group_gemm, sm90_attn_dev_supported, sm90_attn_dev_ws_bytes,
                                  sm90_attn_dev, sm90_gdn_supported, sm90_gdn, sm90_mhc_supported, sm90_mhc_route, sm90_mhc_mix_route,
                                  sm90_dense_supported, sm90_dense, sm90_dense_set_supported, sm90_dense_set,
                                  0, 0, 0, 0, 0,   // mhc_dot_warps, mhc_q8r, moe_down_pipe, host_shared, i8_long_only: the shared code's choices
                                  sm90_mvq_rows_supported, sm90_mvq_rows };
}   // namespace

//------------------------------------------------------------
//Func : sm90_ops
//  in: none
// out: the set
//------------------------------------------------------------
extern "C" const qml_device_ops_t * sm90_ops(void)
{
    return &k_set;
}
