# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/device/sm90/CMakeLists.txt — the sm90 kind of libqml_device (H100, H200 (sm_90a): WGMMA, TMA); built when QML_SM picks it (src/CMakeLists.txt)

add_library(qml_device_kind OBJECT qml_device_sm90_moe.cu qml_device_sm90_attn.cu qml_device_sm90_i8.cu qml_device_sm90_gdn.cu qml_device_sm90_mhc.cu qml_device_sm90_dense.cu qml_device_sm90_mv.cu qml_device_sm90.cpp)
