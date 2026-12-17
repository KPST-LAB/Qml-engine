// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_gpu_sm90.cpp — Hopper (H100, H200): the engine's values for this generation (qml_gpu.h)
//   Gated DeltaNet: gdn_tensor_core 0 = SIMT for the tensor library's chunk kernels (its tensor-core path measured slower on H200,
//   2026-12-06: scan 130 ms against 84 a 32 x 483-token round); a prefill pass's whole chunks run on the device kernel set's
//   sm90_gdn by default
//   (the measurements of the graph executor's switches, removed 2026-11-09)
//   dec_gpu_sample 1 (2026-11-29, in service on H200 since 2026-11-13): 8 concurrent requests, H200, tok/s 0 / 1:
//   Llama-3.1-8B Q8_0 605 / 680, Llama-3.2-3B F16 675 / 770, Qwen3.5-0.8B Q8_0 1,407 / 2,343

#include "tensor/qml_gpu.h"

extern const qml_gpu_tune_t k_qml_gpu_sm90 = {
    "sm90", QML_GPU_SM90, 0, { 0, 0 }, 0, 0, 0, 0, 1, 0,
};
