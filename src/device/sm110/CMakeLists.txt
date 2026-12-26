# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/device/sm110/CMakeLists.txt — libqml_device_sm110.so for Jetson AGX Thor (sm_110a); built when QML_SM is 110 (src/CMakeLists.txt)
# sm_110a: the sm100 kernels (tcgen05 + Tensor Memory) on 20 SMs; the GPU shares its memory with the CPU; the sources are the sm100 folder's, compiled for this target

add_library(qml_device_kind OBJECT ../sm100/qml_device_sm100_moe.cu ../sm100/qml_device_sm100_i8.cu ../sm100/qml_device_sm100_i8_gemm.cu ../sm100/qml_device_sm100_attn.cu ../sm100/qml_device_sm100_gdn.cu ../sm100/qml_device_sm100_mhc.cu ../sm100/qml_device_sm100_dense.cu ../sm100/qml_device_sm100_experts.cu ../sm100/qml_device_sm100.cpp qml_device_sm110.cpp)
target_include_directories(qml_device_kind PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../sm100)
