// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_i8_gemm.cu — the sm100 kind's int8 matmul of a pass's rows (device/qml_device.h qml_device_i8_gemm_t),
// B200 (sm_100a) and Jetson AGX Thor (sm_110a): i8g_k of device/common/qml_device_i8.cuh, mma.sync, which both have (tcgen05
// kind::i8 is sm_100a's alone). One read of the weights serves 64 rows, where the decode step's matvec costs the same for
// every row. B200, us, matvec / i8g_k (relative rms error against fp64 8.2e-8 / 2.0e-7), 2,688 x 4,096 Q8_0: 8 rows 17.3 / 32.6,
// 16 34.2 / 35.5, 64 134 / 52, 256 533 / 83; Q4_0 256 rows 563 / 87; 8,192 x 4,096 Q8_0 256 rows 1,211 / 165.

#include "qml/qml_platform.h"
#include "device/sm100/qml_device_sm100.h"
#include "device/common/qml_device_i8.cuh"

//------------------------------------------------------------
//Func : sm100_i8_supported
//  in: w_type; n_rows; K
// out: 1 when sm100_i8_gemm takes the shape (compute capability 10 and up; a type of gemm_type; rows a multiple of 64, K of 256)
//------------------------------------------------------------
extern "C" int sm100_i8_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    static const bool cc10 = [] {
        int dev = 0, major = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 10;
    }();
    return cc10 && gemm_type(w_type) && n_rows && K && n_rows % k_wm == 0 && K % 256 == 0 ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm100_i8_rows
//  in: T — rows of a pass
// out: rows the x buffers of sm100_i8_gemm must hold: T (rows past it are not read)
//------------------------------------------------------------
extern "C" uint32_t sm100_i8_rows(uint32_t T)
{
    return T;
}

//------------------------------------------------------------
//Func : sm100_i8_gemm
//out[t][n] = W x[t] for a pass (i8g_k on one matrix, chunks of input rows)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm100_i8_gemm(const qml_device_i8_gemm_t * g, cudaStream_t st)
{
    return gemm_run(g, g && sm100_i8_supported(g->w_type, g->n_rows, g->K), st);
}
