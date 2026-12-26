// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100.cpp — the B200 module's device kernel set (device/qml_device.h): the tcgen05
// expert block and split-wide attention of qml_device_sm100_moe.cu / qml_device_sm100_attn.cu, the gated delta net chunk
// kernel of qml_device_sm100_gdn.cu, the grouped int8 expert matmuls of qml_device_sm100_i8.cu and a pass's int8 matmul of
// qml_device_sm100_i8_gemm.cu, a decode step's dense and expert products (qml_device_sm100_dense.cu, qml_device_sm100_experts.cu).

#include "device/qml_device.h"
#include "device/sm100/qml_device_sm100.h"

namespace
{
//------------------------------------------------------------
//Func : moe_create / moe_destroy / moe_ffn
//the set's expert-block entries over sm100_moe_* (an opaque handle)
//  in: as qml_device_ops_t
// out: as qml_device_ops_t
//------------------------------------------------------------
qml_tensor_status_t moe_create(void ** out)
{
    return sm100_moe_create((sm100_moe_t **) out);
}
void moe_destroy(void * m)
{
    sm100_moe_destroy((sm100_moe_t *) m);
}
qml_tensor_status_t moe_ffn(void * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st)
{
    return sm100_moe_ffn((sm100_moe_t *) m, f, quant, st);
}

const qml_device_ops_t k_set = { "sm100 tcgen05", moe_create, moe_destroy, sm100_moe_supported, moe_ffn,
                                  sm100_attn_supported, sm100_attn_ws_bytes, sm100_attn, sm100_i8_supported, sm100_i8_rows, sm100_i8_gemm, sm100_i8_group_supported, sm100_i8_group_gemm,
                                  sm100_attn_dev_supported, sm100_attn_dev_ws_bytes, sm100_attn_dev, sm100_gdn_supported, sm100_gdn, sm100_mhc_supported, sm100_mhc_route, nullptr, sm100_dense_supported, sm100_dense,
                                  sm100_dense_set_supported, sm100_dense_set, 0, 0, 0, 0, 1, nullptr, nullptr, sm100_moe_products };
}   // namespace

//------------------------------------------------------------
//Func : sm100_ops
//  in: none
// out: the set
//------------------------------------------------------------
extern "C" const qml_device_ops_t * sm100_ops(void)
{
    return &k_set;
}
