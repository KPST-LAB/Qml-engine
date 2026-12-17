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
//the build's one kind (QML_SM -> QML_DEVICE_KIND_<kind>, src/device/CMakeLists.txt) when the device is of its generation
//  in: major, minor
// out: its set, or NULL (a GPU of another generation: this build does not run on it)
//------------------------------------------------------------
const qml_device_ops_t * pick(int major, int minor)
{
#if defined(QML_DEVICE_KIND_sm100)
    // B200, B300 data center Blackwell (sm_100a); Jetson AGX Thor (sm_110a)
    return major == 10 || (major == 11 && minor == 0) ? sm100_ops() : nullptr;
#elif defined(QML_DEVICE_KIND_sm90)
    return major == 9 && minor == 0 ? sm90_ops() : nullptr;   // H100, H200 (sm_90a)
#elif defined(QML_DEVICE_KIND_sm89)
    // RTX 4090 (sm_89); RTX A6000, RTX 3090 (sm_86); Jetson AGX Orin (sm_87): the same int8 mma.sync, ldmatrix and cp.async,
    // 99 KB of shared memory per block
    return major == 8 && (minor == 9 || minor == 6 || minor == 7) ? sm89_ops() : nullptr;
#elif defined(QML_DEVICE_KIND_sm61)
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
