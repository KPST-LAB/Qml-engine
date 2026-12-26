# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/device/sm100/CMakeLists.txt — the sm100 kind of libqml_device (B200, B300 (sm_100a): tcgen05 + Tensor Memory); built when QML_SM picks it (src/CMakeLists.txt)

add_library(qml_device_kind OBJECT qml_device_sm100_moe.cu qml_device_sm100_i8.cu qml_device_sm100_i8_gemm.cu qml_device_sm100_attn.cu qml_device_sm100_gdn.cu qml_device_sm100_mhc.cu qml_device_sm100_dense.cu qml_device_sm100_experts.cu qml_device_sm100.cpp)
