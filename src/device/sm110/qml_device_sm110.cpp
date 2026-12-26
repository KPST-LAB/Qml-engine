// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/sm110/qml_device_sm110.cpp — the device set of Jetson AGX Thor (sm_110a): the sm100 set; 20 SMs and memory shared with the CPU
#include "device/qml_device.h"

//------------------------------------------------------------
//Func : sm110_ops
//the sm100 set with this target's values (qml_device_ops_t's values part)
//  in: none
// out: the set
//------------------------------------------------------------
extern "C" const qml_device_ops_t * sm110_ops(void)
{
    static const qml_device_ops_t s = [] {
        qml_device_ops_t o = *sm100_ops();
        o.name = "sm100 tcgen05 (sm_110a)";
        o.mhc_dot_warps = 6;        // g_dot_k blocks of 6 warps with W_up pulled into L2 (Qwen4 site Q8_0R 34.0 -> 31.4 us)
        o.mhc_q8r = 1;              // Q8_0 rows read as they are (as the RTX 4090)
        o.moe_down_pipe = 1;        // down_pipe_k (expert block of Qwen4 Q8_0 156.7 -> 135.7 us)
        o.host_shared = 1;          // the GPU shares its memory with the CPU
        o.i8_group_supported = nullptr, o.i8_group_gemm = nullptr;      // qml_device_sm100_i8.cu takes compute capability 10.0 only
        o.moe_products = nullptr;    // qml_device_sm100_experts.cu was not measured here
        return o;
    }();
    return &s;
}
