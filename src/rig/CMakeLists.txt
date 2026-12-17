# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/rig/CMakeLists.txt — libqml_rig (split from src/CMakeLists.txt 2026-12-14; the layers: src/CMakeLists.txt)

add_library(qml_rig_obj OBJECT
    qml_embed.cpp
    qml_retrieval.cpp
    qml_rig_recall.cpp
    qml_window.cpp
    qml_knowledge.cpp
    qml_extract.cpp
    qml_decide.cu
)
target_link_libraries(qml_rig_obj PUBLIC qml_model_obj qml_attention_obj qml_tensor_obj qml_common_obj ${QML_SQLITE_TARGET} CUDA::cudart)   # knowledge index in SQLite
add_library(qml_rig SHARED)
target_link_libraries(qml_rig PUBLIC qml_rig_obj qml_model qml_attention qml_tensor qml_common)
