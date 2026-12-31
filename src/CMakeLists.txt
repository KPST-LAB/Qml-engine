# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
cmake_minimum_required(VERSION 3.22)
project(qml_engine VERSION 0.1.9 LANGUAGES C CXX)   # 0.1.9: Muse Glimmer SubFP4, A100 with several users, Qwen4 chat template, qml__read_chat; 0.1.8: --draft-lookup, Qwen4 over several GPUs, A100, import on the chat workers; 0.1.7: songs with lyrics, stored Muse Glimmer conversations; 0.1.6: Mistral 5 Nano on one GPU, faster small-GPU MoE; 0.1.5: KV of long conversations saved in part; 0.1.4: the pip package; 0.1.3: database interface, Muse Glimmer 1.5, Cascade-3; 0.1.2: Mistral 5, Ergo on two B200, RTX 3080; 0.1.1: one device folder per GPU target

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
add_compile_options(-Wall -Wextra $<$<COMPILE_LANGUAGE:CUDA>:-Wno-address-of-packed-member> $<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-fvisibility=hidden>)   # nvcc puts its own -fvisibility after -Xcompiler
# the warnings the C++ sources are kept free of (gcc 13). Casts are written
# with QML_CAST / QML_PTR_CAST / QML_CONST_CAST and exact float comparisons with QML_FLOAT_EQ / QML_FLOAT_NOT_EQ
# (include/qml/qml_platform.h). Third-party headers are system headers (their include directories, or the pragma in
# common/qml_image_decode.h). The CUDA sources take the same set through nvcc's -Xcompiler, without the kinds that come
# from nvcc's own output and not from the source: its stub code and the casts it writes back (old-style-cast, useless-cast,
# zero-as-null-pointer-constant), its line markers (pedantic), anonymous namespaces it names (missing-declarations),
# macros it has already expanded (unused-macros).
set(QML_CXX_WARNINGS -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast -Wuseless-cast -Wcast-qual -Wcast-align=strict
    -Wformat=2 -Wformat-signedness -Wnull-dereference -Wduplicated-cond -Wduplicated-branches -Wlogical-op -Wdouble-promotion
    -Wfloat-equal -Wundef -Wredundant-decls -Wmissing-declarations -Woverloaded-virtual -Wnon-virtual-dtor -Wimplicit-fallthrough=5
    -Wswitch-enum -Wswitch-default -Wstrict-aliasing=2 -Walloca -Wvla -Warray-bounds=2 -Wstringop-overflow=4 -Wextra-semi
    -Wzero-as-null-pointer-constant -Wsuggest-override -Wdeprecated-copy-dtor -Waddress-of-packed-member -Wunused-macros
    -Wstrict-overflow=2)
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${QML_CXX_WARNINGS}>")
set(QML_CUDA_WARNINGS ${QML_CXX_WARNINGS})
list(REMOVE_ITEM QML_CUDA_WARNINGS -Wpedantic -Wold-style-cast -Wuseless-cast -Wzero-as-null-pointer-constant -Wmissing-declarations
     -Wunused-macros)
string(REPLACE ";" "," QML_CUDA_WARNINGS "${QML_CUDA_WARNINGS}")
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${QML_CUDA_WARNINGS}>)
# parser fuzzing: -DQML_FUZZ=ON with clang instruments everything with ASan / UBSan and builds the
# libFuzzer targets fuzz_<name>; the normal build replays their stored inputs instead (ctest fuzz_<name>)
option(QML_FUZZ "libFuzzer targets (clang)" OFF)
if(QML_FUZZ)
    add_compile_options(-fsanitize=address,undefined,fuzzer-no-link -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
    add_link_options(-fsanitize=address,undefined)
endif()

find_package(OpenSSL REQUIRED COMPONENTS Crypto SSL)   # SSL: the TLS client of remote MCP servers (engine/tools/qml_mcp, kind mcp-http)
find_package(Threads REQUIRED)
find_package(SQLite3 REQUIRED)
if(TARGET SQLite3::SQLite3)          # CMake >= 4: new target name
    set(QML_SQLITE_TARGET SQLite3::SQLite3)
else()
    set(QML_SQLITE_TARGET SQLite::SQLite3)
endif()
find_library(LMDB_LIB lmdb REQUIRED)
find_path(LMDB_INCLUDE lmdb.h REQUIRED)
# PostgreSQL meta backend (store profile PG_IPC): its kind library is built when libpq is found; without it
# the PG_IPC profile is refused when the store opens
find_package(PostgreSQL QUIET)
find_package(CUDAToolkit REQUIRED)

# QML_SM: the one GPU generation this build is for — its compute capability without the dot (61, 80, 86, 87, 89, 90, 100, 110).
# Every library's CUDA code is built for it alone, and src/device builds only its kind (src/device/<kind>/) into one
# libqml_device_<kind>.so; a build runs on that generation only (qml_device_ops refuses another). Taken from -DQML_SM,
# else from a CMAKE_CUDA_ARCHITECTURES of one value, else from this host's nvidia-smi (every GPU the same generation)
set(QML_SM "" CACHE STRING "GPU generation of this build: compute capability without the dot (61, 80, 86, 87, 89, 90, 100, 110)")
if(NOT QML_SM AND DEFINED CMAKE_CUDA_ARCHITECTURES)
    list(LENGTH CMAKE_CUDA_ARCHITECTURES QML_N_ARCH)
    if(NOT QML_N_ARCH EQUAL 1)
        message(FATAL_ERROR "qml: CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}' names several GPU generations; a build is for one: give -DQML_SM=<61|80|86|87|89|90|100|110>")
    endif()
    string(REGEX REPLACE "[a-z]+$" "" QML_SM "${CMAKE_CUDA_ARCHITECTURES}")
endif()
if(NOT QML_SM)
    execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                    OUTPUT_VARIABLE QML_GPU_CC OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    string(REPLACE "." "" QML_GPU_CC "${QML_GPU_CC}")
    string(REPLACE "\n" ";" QML_GPU_CC "${QML_GPU_CC}")
    list(REMOVE_DUPLICATES QML_GPU_CC)
    list(LENGTH QML_GPU_CC QML_N_CC)
    if(QML_N_CC EQUAL 1)
        set(QML_SM ${QML_GPU_CC})
    elseif(QML_N_CC GREATER 1)
        message(FATAL_ERROR "qml: this host has GPUs of several generations (${QML_GPU_CC}); give -DQML_SM=<one of them>")
    else()
        message(FATAL_ERROR "qml: no GPU seen by nvidia-smi; give -DQML_SM=<61|80|86|87|89|90|100|110>")
    endif()
endif()
# the device kind of the generation (src/device/<kind>/) and the CUDA target (arch-specific a targets for tcgen05 / WGMMA)
if(QML_SM STREQUAL "100")
    set(QML_SM_KIND sm100)
    set(CMAKE_CUDA_ARCHITECTURES 100a)
elseif(QML_SM STREQUAL "110")
    set(QML_SM_KIND sm100)                       # Jetson AGX Thor: the same tcgen05 / Tensor Memory kernels
    set(CMAKE_CUDA_ARCHITECTURES 110a)
elseif(QML_SM STREQUAL "90")
    set(QML_SM_KIND sm90)
    set(CMAKE_CUDA_ARCHITECTURES 90a)
elseif(QML_SM STREQUAL "80" OR QML_SM STREQUAL "86" OR QML_SM STREQUAL "87" OR QML_SM STREQUAL "89")
    set(QML_SM_KIND sm89)                        # A100 (80), RTX A6000 / RTX 3090 (86), Jetson AGX Orin (87), RTX 4090 (89)
    set(CMAKE_CUDA_ARCHITECTURES ${QML_SM})
elseif(QML_SM STREQUAL "61")
    set(QML_SM_KIND sm61)                        # TITAN Xp, GTX 10x0: in progress, src/device/sm61/ is not in this
                                                 # release (src/device/CMakeLists.txt stops the configure)
    set(CMAKE_CUDA_ARCHITECTURES 61)
else()
    message(FATAL_ERROR "qml: QML_SM '${QML_SM}' is not a generation of the engine (61, 80, 86, 87, 89, 90, 100, 110)")
endif()
if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER ${CUDAToolkit_NVCC_EXECUTABLE})
endif()
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)   # one CUDA runtime for all engine libraries
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
# source line tables in the device code (Nsight Compute / Systems map samples to lines; no run-time cost, a larger binary)
option(QML_CUDA_LINEINFO "build CUDA sources with -lineinfo" ON)
if(QML_CUDA_LINEINFO)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
# the device folder of the build: one folder and one libqml_device_sm<QML_SM>.so per nvcc target (src/device/sm<QML_SM>/); a target
# without kernels of its own compiles its kind's sources (sm80, sm86, sm87 -> sm89; sm110 -> sm100)
set(QML_SM_DIR sm${QML_SM})
message(STATUS "qml: QML_SM ${QML_SM}: CUDA kernels for ${CMAKE_CUDA_ARCHITECTURES}, device folder ${QML_SM_DIR} (kind ${QML_SM_KIND})")
add_compile_definitions(QML_SM_STR="${QML_SM}")   # qml_engine_create: the generation a GPU must be of
# the kind's generation primitives (src/device/<kind>/qml_device_kind.cuh): only the build's kind folder on the include path, so
# the common code (src/tensor, src/engine) includes "qml_device_kind.cuh" with no __CUDA_ARCH__ branch
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/device/${QML_SM_DIR})

# run from the build tree without LD_LIBRARY_PATH: every external library found outside the system paths (micromamba
# environments on the B200 / H200 hosts)
set(QML_RPATH "")
foreach(lib ${LMDB_LIB} ${OPENSSL_CRYPTO_LIBRARY} ${OPENSSL_SSL_LIBRARY} ${SQLite3_LIBRARIES})
    get_filename_component(d ${lib} DIRECTORY)
    list(APPEND QML_RPATH ${d})
endforeach()
list(REMOVE_DUPLICATES QML_RPATH)
set(CMAKE_BUILD_RPATH ${QML_RPATH})
# the engine's own libraries: beside the program ($ORIGIN), so a copied set of programs and libqml_*.so files runs without the build
# folder (with its absolute path a copy did not start, or loaded the old build's libraries)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

# every binary and library in the build root (scripts and tests run them from there)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

# prefill attention on cuDNN SDPA (attention/qml_attention_sdpa): optional. cuDNN 9 (cudnn.h, libcudnn.so.9) and its C++
# frontend headers (cudnn_frontend.h) are looked for in QML_CUDNN_ROOT / QML_CUDNN_FRONTEND_INCLUDE when given, else in the
# environment's CUDNN_ROOT, the CUDA toolkit and the system folders. Without them the module refuses every shape and the
# prefill attention runs on the qml attention kernels.
set(QML_CUDNN_ROOT "" CACHE PATH "cuDNN 9 folder (include/, lib/) for the prefill attention (empty: look in standard places)")
set(QML_CUDNN_FRONTEND_INCLUDE "" CACHE PATH "cudnn-frontend include folder (empty: look in standard places)")
find_path(QML_CUDNN_INCLUDE_DIR cudnn.h
    HINTS ${QML_CUDNN_ROOT}/include $ENV{CUDNN_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS} /usr/include /usr/include/${CMAKE_LIBRARY_ARCHITECTURE} /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu
          /usr/local/cuda/include
    NO_DEFAULT_PATH)
find_library(QML_CUDNN_LIB NAMES libcudnn.so.9 cudnn
    HINTS ${QML_CUDNN_ROOT}/lib ${QML_CUDNN_ROOT}/lib64 $ENV{CUDNN_ROOT}/lib $ENV{CUDNN_ROOT}/lib64 ${CUDAToolkit_LIBRARY_DIR}
          /usr/lib/x86_64-linux-gnu /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} /usr/local/cuda/lib64
    NO_DEFAULT_PATH)
find_path(QML_CUDNN_FE_DIR cudnn_frontend.h
    HINTS ${QML_CUDNN_FRONTEND_INCLUDE} $ENV{CUDNN_FRONTEND_INCLUDE} ${QML_CUDNN_INCLUDE_DIR} /usr/include /usr/local/include /opt/cudnn-frontend/include /usr/local/cudnn-frontend/include
    NO_DEFAULT_PATH)
# model specs (src/model/spec/*.json) and chat format specs (src/model/chat/*.json) built into the binary as text:
# model/qml_model_spec.cpp includes qml_spec_builtin.inc, model/tokenizer/qml_chat_spec.cpp qml_chat_builtin.inc;
# editing a file re-runs CMake
function(qml_embed_json dir out)
    file(GLOB files ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/*.json)
    list(SORT files)
    set(text "")
    foreach(f ${files})
        file(READ ${f} body)
        get_filename_component(name ${f} NAME)
        string(APPEND text "{ \"${name}\", R\"QMLSPEC(${body})QMLSPEC\" },\n")
    endforeach()
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${out}.tmp "${text}")
    configure_file(${CMAKE_CURRENT_BINARY_DIR}/${out}.tmp ${CMAKE_CURRENT_BINARY_DIR}/${out} COPYONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${files} ${CMAKE_CURRENT_SOURCE_DIR}/${dir})
endfunction()
qml_embed_json(model/spec qml_spec_builtin.inc)
qml_embed_json(model/chat qml_chat_builtin.inc)
qml_embed_json(model/text qml_text_builtin.inc)
qml_embed_json(model/media qml_media_builtin.inc)

# Engine libraries, one folder each: one shared library per layer, each linking
# only the layers below it: common, security, store, kernel (qml_tensor, qml_attention, qml_device, qml_runner), model, rig,
# engine, server. Each library is compiled once as the objects qml_<library>_obj (hidden visibility) and linked from them
# into qml_<library>; --no-undefined makes a reference to a higher layer a link error, and only the functions marked
# QML_API leave a library. The store kinds are libraries of their own (qml_store_sqlite, qml_store_lmdb, qml_store_pg),
# loaded by the store when a store opens. The tests link the objects of every library (qml_core) and so also reach the
# functions inside a library.
# (the CPU extension tiers are in common/)
add_subdirectory(common)
add_subdirectory(security)
add_subdirectory(store)
add_subdirectory(tensor)
add_subdirectory(attention)
add_subdirectory(device)
add_subdirectory(runner)
add_subdirectory(model)
add_subdirectory(rig)
add_subdirectory(engine)
add_subdirectory(gen)
add_subdirectory(convert)
add_subdirectory(cli)

foreach(l qml_common_obj qml_security_obj qml_store_obj qml_model_obj qml_rig_obj qml_engine_obj)
    target_include_directories(${l} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})   # qml_*_builtin.inc
endforeach()

# everything below the server as objects, for the tests and tools: they also call functions inside a library
set(QML_CORE_OBJ qml_common_obj qml_security_obj qml_store_obj qml_store_sqlite_obj qml_store_lmdb_obj qml_tensor_obj
    qml_attention_obj qml_device_obj qml_runner_obj qml_model_obj qml_rig_obj qml_engine_obj)
if(PostgreSQL_FOUND)
    list(APPEND QML_CORE_OBJ qml_store_pg_obj)
endif()
add_library(qml_core INTERFACE)
target_link_libraries(qml_core INTERFACE ${QML_CORE_OBJ} ${QML_DEVICE_KIND_OBJECTS})
target_link_libraries(qml_core INTERFACE $<TARGET_OBJECTS:qml_deepseek41> ${LMDB_LIB} Threads::Threads)   # the DeepSeek-V4.1 executor (qml_exec)
foreach(o ${QML_CORE_OBJ})
    target_link_libraries(qml_core INTERFACE $<TARGET_OBJECTS:${o}>)
endforeach()

foreach(l ${QML_CORE_OBJ})
    target_compile_options(${l} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>)
    set_target_properties(${l} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endforeach()
foreach(l qml_common qml_security qml_store ${QML_STORE_KINDS} qml_tensor qml_attention qml_device qml_runner qml_model qml_rig qml_engine)
    target_link_options(${l} PRIVATE LINKER:--no-undefined)
endforeach()

enable_testing()   # ctest in the build root sees the tests of every folder
add_subdirectory(server)
# the ctest tests of the development tree (src/tests; the public export has no such folder)
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/CMakeLists.txt)
    add_subdirectory(tests)
endif()
# experiment and measurement tools of the development environment (test/CMakeLists.txt; the public export has no such file)
if(EXISTS ${PROJECT_SOURCE_DIR}/../test/CMakeLists.txt)
    add_subdirectory(${PROJECT_SOURCE_DIR}/../test ${PROJECT_BINARY_DIR}/test)
endif()
