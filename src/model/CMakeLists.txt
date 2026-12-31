# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/model/CMakeLists.txt — libqml_model (split from src/CMakeLists.txt; the layers: src/CMakeLists.txt)

add_library(qml_model_obj OBJECT
    qml_model.cpp
    qml_tensor_map.cpp
    qml_model_spec.cpp
    gguf/qml_gguf_model.cpp
    gguf/qml_gguf_file.cpp
    hf/qml_st_model.cpp
    qml_model_load.cpp
    qml_model_desc.cpp
    yarn/qml_rope_yarn.cpp
    common/qml_mxfp4.cpp
    common/qml_e8fp4.cpp
    backend/qml_backend.cpp
    tokenizer/qml_pretok.cpp
    tokenizer/qml_tokenizer.cpp
    tokenizer/qml_chat_spec.cpp
    tokenizer/qml_jinja.cpp
    tokenizer/qml_call_syntax.cpp
    tokenizer/qml_ugm.cpp
    tokenizer/qml_chat_split.cpp
    vision/qml_vision.cpp
    vision/qml_media_spec.cpp
    vision/qml_vision_vit.cu
    tokenizer/qml_qmlt.cpp
    qml_arch.cpp
    oss/qml_oss.cpp
    except/qml_except_oss.cpp
)
target_include_directories(qml_model_obj SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party)   # minja includes <nlohmann/json.hpp>
target_link_libraries(qml_model_obj PUBLIC qml_attention_obj qml_tensor_obj qml_common_obj CUDA::cudart CUDA::cuda_driver)   # backend: device attributes
add_library(qml_model SHARED)
target_link_libraries(qml_model PUBLIC qml_model_obj qml_attention qml_tensor qml_common)
