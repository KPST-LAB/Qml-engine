// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/sm87/qml_device_sm87.cpp — the device set of Jetson AGX Orin (sm_87): the sm89 values; the GPU shares its memory with the CPU
#include "device/qml_device.h"

//------------------------------------------------------------
//Func : sm87_ops
//the sm89 set with this target's values (qml_device_ops_t's values part)
//  in: none
// out: the set
//------------------------------------------------------------
extern "C" const qml_device_ops_t * sm87_ops(void)
{
    static const qml_device_ops_t s = [] {
        qml_device_ops_t o = *sm89_ops();
        o.name = "sm89 mma.sync (sm_87)";
        o.host_shared = 1;          // the GPU shares its memory with the CPU
        return o;
    }();
    return &s;
}
