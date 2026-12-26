# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/server/CMakeLists.txt — libqml_server, qml_serve (split from src/CMakeLists.txt; the layers: src/CMakeLists.txt)

# server (libevent evhttp): optional, qml_core does not depend on it
find_library(EVENT_CORE_LIB event_core)
find_library(EVENT_EXTRA_LIB event_extra)
find_library(EVENT_PTHREADS_LIB event_pthreads)
find_path(EVENT_INCLUDE event2/http.h)
if(EVENT_CORE_LIB AND EVENT_EXTRA_LIB AND EVENT_PTHREADS_LIB AND EVENT_INCLUDE)
    get_filename_component(d ${EVENT_CORE_LIB} DIRECTORY)
    list(APPEND CMAKE_BUILD_RPATH ${d})
    # the OpenAPI document served at /openapi.yaml: docs/qml-openapi.yaml as a C++ raw string
    set(QML_OPENAPI_SRC ${PROJECT_SOURCE_DIR}/../docs/qml-openapi.yaml)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${QML_OPENAPI_SRC})
    file(READ ${QML_OPENAPI_SRC} QML_OPENAPI_TEXT)
    file(WRITE ${PROJECT_BINARY_DIR}/gen/qml_openapi_doc.h
         "// generated from docs/qml-openapi.yaml by CMake; do not edit\n"
         "static const char k_openapi_yaml[] = R\"QMLSPEC(${QML_OPENAPI_TEXT})QMLSPEC\";\n")
    # the API reference page served at /docs (server/qml_docs.html: no external resource) as a C++ raw string
    set(QML_DOCS_SRC ${PROJECT_SOURCE_DIR}/server/qml_docs.html)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${QML_DOCS_SRC})
    file(READ ${QML_DOCS_SRC} QML_DOCS_TEXT)
    file(WRITE ${PROJECT_BINARY_DIR}/gen/qml_docs_page.h
         "// generated from qml_docs.html by CMake; do not edit\n"
         "static const char k_docs_html[] = R\"QMLDOCS(${QML_DOCS_TEXT})QMLDOCS\";\n")
    add_library(qml_server_obj OBJECT qml_server.cpp qml_db_server.cpp)
    set_target_properties(qml_server_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(qml_server_obj PUBLIC ${EVENT_INCLUDE})
    target_include_directories(qml_server_obj PRIVATE ${PROJECT_BINARY_DIR}/gen)
    target_link_libraries(qml_server_obj PUBLIC qml_engine_obj ${EVENT_EXTRA_LIB} ${EVENT_PTHREADS_LIB} ${EVENT_CORE_LIB})
    add_library(qml_server SHARED)
    target_link_options(qml_server PRIVATE LINKER:--no-undefined)
    target_link_libraries(qml_server PUBLIC qml_server_obj qml_engine)
    # video_url frames decoded in the server's process when the libav libraries are found (otherwise by the ffprobe / ffmpeg programs)
    find_path(AV_INCLUDE_DIR libavformat/avformat.h)
    find_library(AV_FORMAT_LIB avformat)
    find_library(AV_CODEC_LIB avcodec)
    find_library(AV_SCALE_LIB swscale)
    find_library(AV_UTIL_LIB avutil)
    if(AV_INCLUDE_DIR AND AV_FORMAT_LIB AND AV_CODEC_LIB AND AV_SCALE_LIB AND AV_UTIL_LIB)
        target_compile_definitions(qml_server_obj PRIVATE QML_VIDEO_AV)
        target_include_directories(qml_server_obj PRIVATE ${AV_INCLUDE_DIR})
        target_link_libraries(qml_server_obj PUBLIC ${AV_FORMAT_LIB} ${AV_CODEC_LIB} ${AV_SCALE_LIB} ${AV_UTIL_LIB})
    endif()
    add_executable(qml_serve qml_serve_main.cpp)
    target_link_libraries(qml_serve qml_server)
else()
    message(STATUS "libevent (core, extra, pthreads) not found: server and qml_serve not built")
endif()

# qml_udf.so: SQLite functions that ask the engine through its own database (qml_serve --interface db); a client of the
# engine, linked with none of its libraries
add_library(qml_udf MODULE udf/qml_udf.cpp)
set_target_properties(qml_udf PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden)
get_target_property(QML_SQLITE_INC ${QML_SQLITE_TARGET} INTERFACE_INCLUDE_DIRECTORIES)
target_include_directories(qml_udf PRIVATE ${QML_SQLITE_INC})
target_link_libraries(qml_udf PRIVATE ${CMAKE_DL_LIBS})
