# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/device/sm87/CMakeLists.txt — libqml_device_sm87.so for Jetson AGX Orin (sm_87); built when QML_SM is 87 (src/CMakeLists.txt)
# sm_87: the sm89 kernels (Ampere instructions only); the GPU shares its memory with the CPU; the sources are the sm89 folder's, compiled for this target

add_library(qml_device_kind OBJECT ../sm89/qml_device_sm89_attn.cu ../sm89/qml_device_sm89_i8.cu ../sm89/qml_device_sm89_mv.cu ../sm89/qml_device_sm89.cpp qml_device_sm87.cpp)
target_include_directories(qml_device_kind PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../sm89)
