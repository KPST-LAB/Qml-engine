# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/device/sm89/CMakeLists.txt — the sm89 kind of libqml_device (RTX 4090 (sm_89), RTX A6000 / RTX 3090 (sm_86), Jetson AGX Orin (sm_87): mma.sync, ldmatrix, cp.async); built when QML_SM picks it (src/CMakeLists.txt)

add_library(qml_device_kind OBJECT qml_device_sm89_attn.cu qml_device_sm89_i8.cu qml_device_sm89_mv.cu qml_device_sm89.cpp)
