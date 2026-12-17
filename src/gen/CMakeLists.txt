# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/gen/CMakeLists.txt — image, video and sound generation (split from src/CMakeLists.txt 2026-12-14; the layers: src/CMakeLists.txt).
# Compiled into libqml_engine as before (qml_gen calls the executor, the engine calls qml_gen): its own folder, no library of its own.

target_sources(qml_engine_obj PRIVATE
    qml_gen.cu
    qml_gen_wan.cu
    qml_gen_text.cu
    qml_gen_vae.cu
    qml_gen_conv.cpp
    qml_gen_attn.cu
    qml_gen_mp4.cpp
    qml_gen_video.cpp
    qml_gen_dit.cu
    qml_gen_audio.cu
    qml_gen_qimage.cu
    qml_gen_image.cpp
    qml_gen_acestep.cu
    qml_gen_music.cpp
)
# AAC sound tracks in gen/qml_gen_mp4 (video generation with audio): libavcodec's encoder, when CMake finds libavcodec
find_path(AV_CODEC_INCLUDE_DIR libavcodec/avcodec.h)
find_library(AV_CODEC_LIB avcodec)
find_library(AV_UTIL_LIB avutil)
if(AV_CODEC_INCLUDE_DIR AND AV_CODEC_LIB AND AV_UTIL_LIB)
    target_compile_definitions(qml_engine_obj PRIVATE QML_GEN_AAC)
    target_include_directories(qml_engine_obj SYSTEM PRIVATE ${AV_CODEC_INCLUDE_DIR})
    target_link_libraries(qml_engine_obj PUBLIC ${AV_CODEC_LIB} ${AV_UTIL_LIB})
endif()
# cuDNN convolutions (qml_gen_conv: the graph API); the frontend header trips gcc's -Warray-bounds=2 as in attention/
if(QML_CUDNN_INCLUDE_DIR AND QML_CUDNN_LIB AND QML_CUDNN_FE_DIR)
    target_include_directories(qml_engine_obj SYSTEM PRIVATE ${QML_CUDNN_INCLUDE_DIR} ${QML_CUDNN_FE_DIR})
    set_source_files_properties(qml_gen_conv.cpp TARGET_DIRECTORY qml_engine_obj PROPERTIES COMPILE_OPTIONS "-Wno-array-bounds")
endif()
