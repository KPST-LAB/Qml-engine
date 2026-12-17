# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/security/CMakeLists.txt — libqml_security (split from src/CMakeLists.txt 2026-12-14; the layers: src/CMakeLists.txt)

add_library(qml_security_obj OBJECT
    qml_secret.cpp
    qml_keyring.cpp
    qml_keyring_pkcs11.cpp
    qml_auth.cpp
)
target_link_libraries(qml_security_obj PUBLIC qml_common_obj OpenSSL::Crypto ${CMAKE_DL_LIBS})
add_library(qml_security SHARED)
target_link_libraries(qml_security PUBLIC qml_security_obj qml_common)
