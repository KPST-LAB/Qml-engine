# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/cli/CMakeLists.txt — qml_cli, a chat with a model on the console without the server

add_executable(qml_cli qml_cli_main.cpp)
target_link_libraries(qml_cli qml_engine)
target_compile_definitions(qml_cli PRIVATE QML_VERSION="${PROJECT_VERSION}")   # shown on the start screen
