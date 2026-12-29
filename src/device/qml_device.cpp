// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device.cpp — the device kernel set registry (qml_device.h): a device's compute capability picks the
// module; one lookup per device.

#include "device/qml_device.h"

#include <cuda_runtime.h>

#include <mutex>

namespace
{
const int k_max_devices = 16;

//------------------------------------------------------------
//Func : pick
//the build's one device folder (QML_SM -> QML_DEVICE_DIR_sm<QML_SM>, src/device/CMakeLists.txt) when the device is of its target
//  in: major, minor
// out: its set, or NULL (a GPU of another generation: this build does not run on it)
//------------------------------------------------------------
const qml_device_ops_t * pick(int major, int minor)
{
#if defined(QML_DEVICE_DIR_sm100)
    return major == 10 ? sm100_ops() : nullptr;                 // B200, B300 data center Blackwell (sm_100a)
#elif defined(QML_DEVICE_DIR_sm110)
    return major == 11 && minor == 0 ? sm110_ops() : nullptr;   // Jetson AGX Thor (sm_110a)
#elif defined(QML_DEVICE_DIR_sm90)
    return major == 9 && minor == 0 ? sm90_ops() : nullptr;     // H100, H200 (sm_90a)
#elif defined(QML_DEVICE_DIR_sm89)
    return major == 8 && minor == 9 ? sm89_ops() : nullptr;     // RTX 4090, RTX 40 series (sm_89)
#elif defined(QML_DEVICE_DIR_sm86)
    return major == 8 && minor == 6 ? sm86_ops() : nullptr;     // RTX A6000, RTX 30 series (sm_86)
#elif defined(QML_DEVICE_DIR_sm80)
    return major == 8 && minor == 0 ? sm80_ops() : nullptr;     // A100 (sm_80)
#elif defined(QML_DEVICE_DIR_sm87)
    return major == 8 && minor == 7 ? sm87_ops() : nullptr;     // Jetson AGX Orin (sm_87)
#elif defined(QML_DEVICE_DIR_sm61)
    return major == 6 && minor == 1 ? sm61_ops() : nullptr;   // TITAN Xp, GTX 10x0 (sm_61)
#else
#error "qml_device: no device kind (QML_SM in src/CMakeLists.txt)"
#endif
}
}   // namespace

//------------------------------------------------------------
//Func : qml_device_ops
//  in: device
// out: set or NULL
//------------------------------------------------------------
extern "C" const qml_device_ops_t * qml_device_ops(int device)
{
    static std::once_flag once[k_max_devices];
    static const qml_device_ops_t * set[k_max_devices] = {};
    if (device < 0 || device >= k_max_devices)
        return nullptr;
    std::call_once(once[device], [device] {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess)
            set[device] = pick(major, minor);
        else
            cudaGetLastError();
    });
    return set[device];
}
