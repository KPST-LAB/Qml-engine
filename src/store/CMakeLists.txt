# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/store/CMakeLists.txt — libqml_store and its kinds (split from src/CMakeLists.txt 2026-12-14; the layers: src/CMakeLists.txt)

add_library(qml_store_obj OBJECT
    qml_qkvf.cpp
    qml_store.cpp
    qml_qtf.cpp
    qml_iskv.cpp
)
target_link_libraries(qml_store_obj PUBLIC qml_security_obj qml_common_obj ${CMAKE_DL_LIBS})
add_library(qml_store SHARED)
target_link_libraries(qml_store PUBLIC qml_store_obj qml_security qml_common)

# store kinds: meta in SQLite (profile LOCAL) or PostgreSQL (PG_IPC), payload in LMDB
add_library(qml_store_sqlite_obj OBJECT sqlite/qml_sqlite_store.cpp)
target_link_libraries(qml_store_sqlite_obj PUBLIC qml_common_obj ${QML_SQLITE_TARGET})
add_library(qml_store_sqlite SHARED)
target_link_libraries(qml_store_sqlite PUBLIC qml_store_sqlite_obj qml_common)
add_library(qml_store_lmdb_obj OBJECT lmdb/qml_lmdb_store.cpp)
target_link_libraries(qml_store_lmdb_obj PUBLIC qml_security_obj qml_common_obj ${LMDB_LIB})   # qml_alloc_nodump
add_library(qml_store_lmdb SHARED)
target_link_libraries(qml_store_lmdb PUBLIC qml_store_lmdb_obj qml_security qml_common)
set(QML_STORE_KINDS qml_store_sqlite qml_store_lmdb)
if(PostgreSQL_FOUND)
    add_library(qml_store_pg_obj OBJECT postgres/qml_pg_store.cpp)
    target_link_libraries(qml_store_pg_obj PUBLIC qml_common_obj PostgreSQL::PostgreSQL)
    add_library(qml_store_pg SHARED)
    target_link_libraries(qml_store_pg PUBLIC qml_store_pg_obj qml_common)
    list(APPEND QML_STORE_KINDS qml_store_pg)
endif()
add_dependencies(qml_store ${QML_STORE_KINDS})   # built with the store, loaded by it


set(QML_STORE_KINDS ${QML_STORE_KINDS} PARENT_SCOPE)   # src/CMakeLists.txt: --no-undefined for each kind
