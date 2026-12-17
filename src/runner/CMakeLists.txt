# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/runner/CMakeLists.txt — libqml_runner (split from src/CMakeLists.txt 2026-12-14; the layers: src/CMakeLists.txt)

add_library(qml_runner_obj OBJECT qml_runner.cpp qml_runner_cpu.cpp)
# --expert-host-cpu's workers: every fp32 step rounded on its own, as the decode kernels' __fadd_rn / __fmul_rn (no contraction into fma)
set_source_files_properties(qml_runner_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(qml_runner_obj PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(qml_runner_obj PUBLIC qml_tensor_obj qml_attention_obj qml_device_obj qml_common_obj)   # qml_common: logging and errors
add_library(qml_runner SHARED)
target_link_libraries(qml_runner PUBLIC qml_runner_obj qml_tensor qml_attention qml_device qml_common)
