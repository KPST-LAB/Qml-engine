# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/engine/CMakeLists.txt — libqml_engine (with the DeepSeek-V4.1 executor) (split from src/CMakeLists.txt; the layers: src/CMakeLists.txt)

# DeepSeek-V4.1 executor (engine/deepseek41: a separate program taken over as it is): sm_90a kernels (H200), sm_100a for B200
# (the kernels' compute capability 10.x branches of that program), the CPU expert workers with its -march (Intel Sapphire
# Rapids: AVX-512 BF16; checked at run time); other targets get the stub that refuses it
set(QML_DS41_ARCHS "")
if("90" IN_LIST CMAKE_CUDA_ARCHITECTURES OR "90a" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    list(APPEND QML_DS41_ARCHS 90a)
endif()
if("100" IN_LIST CMAKE_CUDA_ARCHITECTURES OR "100a" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    list(APPEND QML_DS41_ARCHS 100a)
endif()
if("110" IN_LIST CMAKE_CUDA_ARCHITECTURES OR "110a" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    list(APPEND QML_DS41_ARCHS 110a)             # Jetson AGX Thor: the sm_100a kernels; no CPU expert workers (aarch64)
endif()
if(QML_DS41_ARCHS)
    set(QML_DS41_MARCH "")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        set(QML_DS41_MARCH -march=sapphirerapids)
    endif()
    add_library(qml_deepseek41 OBJECT deepseek41/qml_deepseek41.cu deepseek41/qml_deepseek41_cpu.cpp)
    set_target_properties(qml_deepseek41 PROPERTIES CUDA_ARCHITECTURES "${QML_DS41_ARCHS}")
    target_compile_options(qml_deepseek41 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -w> $<$<COMPILE_LANGUAGE:CXX>:-O3 ${QML_DS41_MARCH} -w>)
    message(STATUS "qml_deepseek41: DeepSeek-V4.1 executor for ${QML_DS41_ARCHS}")
else()
    add_library(qml_deepseek41 OBJECT deepseek41/qml_deepseek41_stub.cpp)
endif()
target_include_directories(qml_deepseek41 PRIVATE ${PROJECT_SOURCE_DIR} ${LMDB_INCLUDE})
set_target_properties(qml_deepseek41 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(qml_deepseek41 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden> $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden>)
target_link_libraries(qml_deepseek41 PRIVATE CUDA::cudart CUDA::cuda_driver)
add_library(qml_engine_obj OBJECT
    kvsched/qml_kv_pool.cpp
    kvsched/qml_kv_tier.cpp
    exec/qml_exec.cpp
    dflash2/qml_dflash2.cu
    interop/qml_qsf.cpp
    interop/qml_interop.cpp
    collab/qml_collab.cpp
    materializer/qml_kv_codec.cpp
    materializer/qml_kv_codec_cuda.cu
    materializer/qml_validate.cpp
    materializer/qml_materializer.cpp
    persist/qml_persist.cpp
    tools/qml_tool_gate.cpp
    tools/qml_mcp.cpp
    attach/qml_attach.cpp
    shared/qml_shared_session.cpp
    vla/qml_vla.cpp
    train_expert/qml_train_expert.cpp
    sampling/qml_sampler.cpp
    sampling/qml_grammar.cpp
    sampling/qml_json_schema.cpp
    sched/qml_sched.cpp
    telemetry/qml_telemetry.cpp
    runtime/qml_engine.cpp
    bus/qml_topic.cpp
)
target_include_directories(qml_engine_obj SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(qml_engine_obj PUBLIC qml_rig_obj qml_model_obj qml_runner_obj qml_device_obj qml_attention_obj qml_tensor_obj
                      qml_store_obj qml_security_obj qml_common_obj CUDA::cudart CUDA::cuda_driver OpenSSL::SSL)
add_library(qml_engine SHARED)
target_link_libraries(qml_engine PUBLIC qml_engine_obj qml_rig qml_model qml_runner qml_device qml_attention qml_tensor qml_store
                      qml_security qml_common)
target_sources(qml_engine PRIVATE $<TARGET_OBJECTS:qml_deepseek41>)   # the DeepSeek-V4.1 executor (qml_exec)
target_link_libraries(qml_engine PRIVATE ${LMDB_LIB} Threads::Threads)
