# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/attention/CMakeLists.txt — libqml_attention (split from src/CMakeLists.txt 2026-12-14; the layers: src/CMakeLists.txt)

add_library(qml_attention_obj OBJECT qml_attention.cu qml_attention_encoder.cu
            qml_attention_sdpa.cpp qml_attention_sdpa_cvt.cu)
target_include_directories(qml_attention_obj PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(qml_attention_obj PUBLIC qml_tensor_obj qml_common_obj CUDA::cudart)
set_target_properties(qml_attention_obj PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
add_library(qml_attention SHARED)
target_link_libraries(qml_attention PUBLIC qml_attention_obj qml_tensor qml_common)
set_source_files_properties(qml_attention.cu qml_attention_encoder.cu PROPERTIES
                            COMPILE_OPTIONS "-O3;--fmad=true")
if(QML_CUDNN_INCLUDE_DIR AND QML_CUDNN_LIB AND QML_CUDNN_FE_DIR)
    target_compile_definitions(qml_attention_obj PUBLIC QML_HAVE_CUDNN=1)
    target_include_directories(qml_attention_obj SYSTEM PRIVATE ${QML_CUDNN_INCLUDE_DIR} ${QML_CUDNN_FE_DIR})
    # cudnn_frontend's own code (OperationBuilder_v8::extract_feature_vector), inlined into this source, trips gcc's
    # -Warray-bounds=2 inside memcpy: that one warning is off for this one file
    set_source_files_properties(qml_attention_sdpa.cpp PROPERTIES COMPILE_OPTIONS "-Wno-array-bounds")
    target_link_libraries(qml_attention_obj PUBLIC ${QML_CUDNN_LIB} CUDA::nvrtc CUDA::cuda_driver)   # the frontend header compiles some engines at run time
    message(STATUS "qml_attention: cuDNN ${QML_CUDNN_LIB} (headers ${QML_CUDNN_INCLUDE_DIR}, frontend ${QML_CUDNN_FE_DIR})")
else()
    message(STATUS "qml_attention: cuDNN not found (cudnn.h ${QML_CUDNN_INCLUDE_DIR}, lib ${QML_CUDNN_LIB}, frontend ${QML_CUDNN_FE_DIR}): prefill attention without SDPA")
endif()
