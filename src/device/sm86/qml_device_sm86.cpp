// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/sm86/qml_device_sm86.cpp — the device set of RTX A6000, RTX 30 series (sm_86): the sm89 values (measured on the RTX 4090)
#include "device/qml_device.h"

//------------------------------------------------------------
//Func : sm86_ops
//the sm89 set with this target's values (qml_device_ops_t's values part)
//  in: none
// out: the set
//------------------------------------------------------------
extern "C" const qml_device_ops_t * sm86_ops(void)
{
    static const qml_device_ops_t s = [] {
        qml_device_ops_t o = *sm89_ops();
        o.name = "sm89 mma.sync (sm_86)";
        return o;
    }();
    return &s;
}
