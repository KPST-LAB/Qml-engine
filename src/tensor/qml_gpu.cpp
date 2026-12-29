// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_gpu.cpp — the choice of the generation table (qml_gpu.h), and the table of any other GPU

#include "tensor/qml_gpu.h"

#include <cuda_runtime.h>
#include <mutex>

// a generation without its own file: the values every generation started from
extern const qml_gpu_tune_t k_qml_gpu_other = {
    "other", QML_GPU_OTHER, 0, { 0, 0 }, 0, 0, 0, 0, 0, 0,
};

//------------------------------------------------------------
//Func : qml_gpu_tune_cc
//  in: major, minor — compute capability
// out: table
//------------------------------------------------------------
const qml_gpu_tune_t * qml_gpu_tune_cc(int major, int minor)
{
    if (major == 10 || (major == 11 && minor == 0))
        return &k_qml_gpu_sm100;                              // sm_100, sm_103; sm_110 (Jetson AGX Thor)
    if (major == 9)
        return &k_qml_gpu_sm90;
    if (major == 8 && (minor == 9 || minor == 6 || minor == 7 || minor == 0))
        return &k_qml_gpu_sm89;                               // sm_89; sm_86 (RTX A6000, RTX 3090) and sm_87 (Jetson AGX
                                                              // Orin), sm_80 (A100) run the same module
    return &k_qml_gpu_other;
}

//------------------------------------------------------------
//Func : qml_gpu_tune
//  in: device — CUDA device index
// out: table of that device (the shared one when the query fails)
//------------------------------------------------------------
const qml_gpu_tune_t * qml_gpu_tune(int device)
{
    static std::mutex mu;
    static const qml_gpu_tune_t * by_dev[64] = {};
    if (device < 0 || device >= 64)
        return &k_qml_gpu_other;
    std::lock_guard<std::mutex> g(mu);
    if (!by_dev[device])
    {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
            return &k_qml_gpu_other;
        by_dev[device] = qml_gpu_tune_cc(major, minor);
    }
    return by_dev[device];
}
