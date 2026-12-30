// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm89_i8.cu — the RTX 4090 module's int8 matmuls (device/qml_device.h qml_device_i8_gemm_t,
// qml_device_i8_group_t): the kernels of device/common/qml_device_i8.cuh on compute capability 8.9 / 8.6.

#include "qml/qml_platform.h"
#include "device/sm89/qml_device_sm89.h"
#include "device/common/qml_device_i8.cuh"


//------------------------------------------------------------
//Func : sm89_i8_supported
//  in: w_type; n_rows; K
// out: 1 when sm89_i8_gemm takes the shape (as sm89_i8_group_supported, without MXFP4)
//------------------------------------------------------------
extern "C" int sm89_i8_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    return gemm_type(w_type) && sm89_i8_group_supported(w_type, n_rows, K);
}

//------------------------------------------------------------
//Func : sm89_i8_rows
//  in: T — rows of a pass
// out: rows the x buffers of sm89_i8_gemm must hold: T (rows past it are not read)
//------------------------------------------------------------
extern "C" uint32_t sm89_i8_rows(uint32_t T)
{
    return T;
}

//------------------------------------------------------------
//Func : sm89_i8_gemm
//out[t][n] = W x[t] for a pass (i8g_k on one matrix, chunks of input rows; see the file comment)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_i8_gemm(const qml_device_i8_gemm_t * g, cudaStream_t st)
{
    return gemm_run(g, g && sm89_i8_supported(g->w_type, g->n_rows, g->K), st);
}

//------------------------------------------------------------
//Func : sm89_i8_group_supported
//  in: w_type; n_rows — rows of one matrix; K
// out: 1 when sm89_i8_group_gemm takes the shape (compute capability 8.9, 8.6 or 8.0; Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS,
//      MXFP4: its doubled E2M1 values are int8 codes as they are (gdec); rows a multiple of 64, K of 256)
//------------------------------------------------------------
extern "C" int sm89_i8_group_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    // (8.0: A100 PCIe, Qwen4-35B-A3B Q8_0, 3,165-token prompt 722 -> 590 ms)
    static const bool cc89 = [] {
        int dev = 0, major = 0, minor = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && (minor == 9 || minor == 6 || minor == 0);
    }();
    return cc89 && (gemm_type(w_type) || w_type == QML_TENSOR_T_MXFP4) && n_rows && K && n_rows % k_wm == 0 && K % 256 == 0 ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm89_i8_group_gemm
//the groups' matmuls in one launch (i8g_k; see the file comment)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_i8_group_gemm(const qml_device_i8_group_t * g, cudaStream_t st)
{
    if (!g || !g->w || !g->xq || !g->xd || !g->xs || !g->nu || !g->eu || !g->eo || !g->out || !g->rows || !g->n_group || !g->max_groups ||
        !g->max_rows || g->max_rows > 64 || !sm89_i8_group_supported(g->w_type, g->n_rows, g->K) || g->out_ld < g->n_rows || g->w_nb1 % 2 ||
        QML_PTR_CAST(uintptr_t, g->w) % 2 || QML_PTR_CAST(uintptr_t, g->xq) % 16 ||
        ((g->w_type == QML_TENSOR_T_Q4_K || g->w_type == QML_TENSOR_T_Q5_K) && (g->w_nb1 % 16 || QML_PTR_CAST(uintptr_t, g->w) % 16)))
        return QML_TENSOR_E_ARG;
    switch (g->w_type)
    {
    case QML_TENSOR_T_Q8_0: return group_launch<QML_TENSOR_T_Q8_0>(g, st);
    case QML_TENSOR_T_Q4_0: return group_launch<QML_TENSOR_T_Q4_0>(g, st);
    case QML_TENSOR_T_MXFP4: return group_launch<QML_TENSOR_T_MXFP4>(g, st);
    case QML_TENSOR_T_Q4_K: return group_launch<QML_TENSOR_T_Q4_K>(g, st);
    case QML_TENSOR_T_Q5_K: return group_launch<QML_TENSOR_T_Q5_K>(g, st);
    case QML_TENSOR_T_Q6_K: return group_launch<QML_TENSOR_T_Q6_K>(g, st);
    case QML_TENSOR_T_IQ2_XXS: return group_launch<QML_TENSOR_T_IQ2_XXS>(g, st);
    case QML_TENSOR_T_IQ3_XXS: return group_launch<QML_TENSOR_T_IQ3_XXS>(g, st);
    case QML_TENSOR_T_IQ3_S: return group_launch<QML_TENSOR_T_IQ3_S>(g, st);
    case QML_TENSOR_T_IQ4_XS: return group_launch<QML_TENSOR_T_IQ4_XS>(g, st);
    default: return group_launch<QML_TENSOR_T_Q3_K>(g, st);
    }
}
