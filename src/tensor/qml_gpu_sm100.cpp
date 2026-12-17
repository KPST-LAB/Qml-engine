// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_gpu_sm100.cpp — Blackwell data center (B200, B300): the engine's values for this generation (qml_gpu.h)
//   Gated DeltaNet: the tensor-core path (B200 1.6x (1K) to 2.4x (16K) over ggml)
//   (the measurements of the graph executor's switches, removed 2026-11-09)
//   dec_gpu_sample 1 (2026-12-07, as sm90): B200, tok/s at 1 / 8 / 32 concurrent requests 0 / 1: Llama-3.2-3B BF16 325 / 372,
//   2,273 / 2,857, 6,107 / 8,526; Qwen3-30B-A3B BF16 227 / 257, 1,315 / 1,611, 3,085 / 4,312

#include "tensor/qml_gpu.h"

extern const qml_gpu_tune_t k_qml_gpu_sm100 = {
    "sm100", QML_GPU_SM100, 1, { 0, 0 }, 0, 0, 0, 0, 1, 0,
};
