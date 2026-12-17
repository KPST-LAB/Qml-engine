// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_gpu.h — what the engine does differently per GPU generation, one source file per generation (as
// common/cpu does per CPU tier). The engine reads the table of the device it runs on (qml_gpu_tune) instead of
// comparing compute capabilities in place.
//   qml_gpu_sm89.cpp    Ada (RTX 4090, L40)
//   qml_gpu_sm90.cpp    Hopper (H100, H200)
//   qml_gpu_sm100.cpp   Blackwell data center (B200, B300)
//   qml_gpu.cpp         the choice by compute capability, and the table of any other GPU
// Kernels written for one generation's instructions go next to its table (qml_gpu_sm100_*.cu, built for that
// architecture only) and are reached through the table.

#ifndef QML_GPU_H
#define QML_GPU_H

#include "qml/qml_platform.h"

#include <stdint.h>

//------------------------------------------------------------
//Type : qml_gpu_tier_t
//------------------------------------------------------------
typedef enum
{
    QML_GPU_OTHER = 0,    // a generation without its own file (the shared values)
    QML_GPU_SM89  = 1,
    QML_GPU_SM90  = 2,
    QML_GPU_SM100 = 3,
} qml_gpu_tier_t;

//------------------------------------------------------------
//Type : qml_gpu_tune_t — the values of one GPU generation
//------------------------------------------------------------
typedef struct
{
    const char * name;
    uint8_t      tier;                                    // qml_gpu_tier_t
    uint8_t      gdn_tensor_core;                         // 1 = Gated DeltaNet chunks on tensor cores (sm_100), 0 = SIMT
    uint8_t      reserved[2];
    uint32_t     moe_em_min_s;                            // engine decode MoE expert-major (each used expert's rows decoded
                                                          // once for all its sequences, the same bits) from this many
                                                          // sequences in a step; 0 = token-major always
    uint32_t     mv_mma_min_s;                            // engine decode int8 matmuls on tensor cores (mma) from this many
                                                          // sequences in a step; 0 = dp4a always
    uint32_t     mv_mma_order;                            // their sum order: 0 the dp4a path's (the same bits, batch invariant
                                                          // across the switch), 1 the tensor-core path's own
    uint32_t     dec_bf16_mma;                            // 1: engine decode BF16 weights on bf16 tensor cores for every number
                                                          // of sequences (batch invariant); 0 = fp32
    uint32_t     dec_gpu_sample;                          // 1: decode steps choose the next tokens on the GPU; 0 = host
    uint32_t     dec_overlap;                             // 1: the next decode step queued ahead; 0 = one at a time
} qml_gpu_tune_t;

//------------------------------------------------------------
//Func : qml_gpu_tune
//the table of a CUDA device (looked up once per device)
//  in: device — CUDA device index
// out: table (never NULL: the shared one for a generation without its own file or when the query fails)
//------------------------------------------------------------
QML_API const qml_gpu_tune_t * qml_gpu_tune(int device);

//------------------------------------------------------------
//Func : qml_gpu_tune_cc
//the table of a compute capability (tests, tools)
//  in: major, minor — compute capability
// out: table (never NULL)
//------------------------------------------------------------
const qml_gpu_tune_t * qml_gpu_tune_cc(int major, int minor);

// the tables of the generation files
extern const qml_gpu_tune_t k_qml_gpu_sm89;
extern const qml_gpu_tune_t k_qml_gpu_sm90;
extern const qml_gpu_tune_t k_qml_gpu_sm100;
extern const qml_gpu_tune_t k_qml_gpu_other;

#endif // QML_GPU_H
