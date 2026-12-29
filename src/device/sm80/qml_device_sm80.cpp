// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/sm80/qml_device_sm80.cpp — the device set of A100 (sm_80): the sm89 values (measured on the RTX 4090) but moe_down_pipe
#include "device/qml_device.h"

//------------------------------------------------------------
//Func : sm80_ops
//the sm89 set with this target's values (qml_device_ops_t's values part)
//  in: none
// out: the set
//------------------------------------------------------------
extern "C" const qml_device_ops_t * sm80_ops(void)
{
    static const qml_device_ops_t s = [] {
        qml_device_ops_t o = *sm89_ops();
        o.name = "sm89 mma.sync (sm_80)";
        o.moe_down_pipe = 1;        // down_pipe_k (Qwen4 Q8_0, A100 PCIe: down 18.2 -> 11.6 us a layer, 8 users 443 -> 481 tok/s)
        return o;
    }();
    return &s;
}
