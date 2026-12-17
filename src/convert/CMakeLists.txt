# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/convert/CMakeLists.txt — qml_convert, the model format converter (its own program; 2026-12-14)

# qml_convert: an HF model directory into a qml model directory (model.qimg + config / tokenizer files) for qml_serve --model
add_executable(qml_convert qml_convert_main.cpp)
target_link_libraries(qml_convert qml_model qml_engine)   # qml_engine: a Wan expert's layout (wan_weights)
