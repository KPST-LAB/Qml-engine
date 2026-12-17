# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/device/CMakeLists.txt — libqml_device_<kind>.so: the kind of the build's GPU generation (QML_SM; one kind a build)

# qml_device: one library of one kind — the kind of the build's GPU generation (QML_SM -> QML_SM_KIND, src/CMakeLists.txt):
# its folder's sources (src/device/<kind>/) into libqml_device_<kind>.so; the other kinds are not built. Shared headers of
# several kinds: src/device/common/
if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${QML_SM_KIND}/CMakeLists.txt)
    message(FATAL_ERROR "qml_device: the ${QML_SM_KIND} kind (QML_SM ${QML_SM}) is not in this tree (src/device/${QML_SM_KIND}/); "
                        "sm_61 (TITAN Xp) support is in progress and not in this release")
endif()
add_subdirectory(${QML_SM_KIND})
set_target_properties(qml_device_kind PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(qml_device_kind PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=-fvisibility=hidden>)
target_include_directories(qml_device_kind PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qml_device_kind PRIVATE qml_attention_obj CUDA::cudart)
message(STATUS "qml_device: ${QML_SM_KIND} kind for sm_${CMAKE_CUDA_ARCHITECTURES} (libqml_device_${QML_SM_KIND}.so)")
add_library(qml_device_obj OBJECT qml_device.cpp)
target_include_directories(qml_device_obj PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(qml_device_obj PUBLIC qml_attention_obj qml_tensor_obj qml_common_obj CUDA::cudart CUDA::cuda_driver)
target_compile_definitions(qml_device_obj PRIVATE QML_DEVICE_KIND_${QML_SM_KIND})   # qml_device.cpp: the one kind's ops
set(QML_DEVICE_KIND_OBJECTS $<TARGET_OBJECTS:qml_device_kind>)
add_library(qml_device SHARED ${QML_DEVICE_KIND_OBJECTS})
target_link_libraries(qml_device PUBLIC qml_device_obj qml_attention qml_tensor qml_common)
set_target_properties(qml_device PROPERTIES OUTPUT_NAME qml_device_${QML_SM_KIND})


set(QML_DEVICE_KIND_OBJECTS ${QML_DEVICE_KIND_OBJECTS} PARENT_SCOPE)   # src/CMakeLists.txt: qml_core
