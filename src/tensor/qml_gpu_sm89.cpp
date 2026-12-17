// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_gpu_sm89.cpp — Ada (RTX 4090, L40): the engine's values for this generation (qml_gpu.h)
//   Gated DeltaNet: the SIMT path measured faster here
//   dec_gpu_sample 1 (2026-12-10, as sm90): the next token chosen on the GPU instead of the whole logits row (1 MB for
//   Qwen3.5's 248K vocabulary) copied over PCIe and sampled on the host each step; RTX 4090 Qwen3.5-35B-A3B Q4_K_M decode
//   4.75 -> 4.50 ms/token (the GPU's idle time between steps about 0.95 ms -> 0 under nsys); dec_overlap 1 gave 4.49 (kept 0:
//   it doubles the recurrent state rows)

#include "tensor/qml_gpu.h"

extern const qml_gpu_tune_t k_qml_gpu_sm89 = {
    "sm89", QML_GPU_SM89, 0, { 0, 0 }, 0, 0, 0, 0, 1, 0,
};
