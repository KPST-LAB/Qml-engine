// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/gguf/qml_gguf_file.h — the qml GGUF reader (no ggml): header, metadata (typed values, arrays,
// strings) and tensor infos of one GGUF file (version 2 or 3, little-endian), checked as the format requires before
// anything is used: sizes against the file, unique keys and tensor names, alignment, tensors in order on aligned
// offsets, row sizes by the type's block. The tensor data is not read (the model maps the file).

#ifndef QML_GGUF_FILE_H
#define QML_GGUF_FILE_H

#include "qml/qml_platform.h"

#include <cstddef>
#include <cstdint>

//------------------------------------------------------------
//Type : qml_gguf_vtype_t — GGUF metadata value types (the format's numbers)
//------------------------------------------------------------
enum qml_gguf_vtype_t
{
    QML_GGUF_TYPE_UINT8 = 0,
    QML_GGUF_TYPE_INT8 = 1,
    QML_GGUF_TYPE_UINT16 = 2,
    QML_GGUF_TYPE_INT16 = 3,
    QML_GGUF_TYPE_UINT32 = 4,
    QML_GGUF_TYPE_INT32 = 5,
    QML_GGUF_TYPE_FLOAT32 = 6,
    QML_GGUF_TYPE_BOOL = 7,
    QML_GGUF_TYPE_STRING = 8,
    QML_GGUF_TYPE_ARRAY = 9,
    QML_GGUF_TYPE_UINT64 = 10,
    QML_GGUF_TYPE_INT64 = 11,
    QML_GGUF_TYPE_FLOAT64 = 12,
};

//------------------------------------------------------------
//Type : qml_gguf_ttype_t — GGUF tensor types (the format's numbers, equal to ggml_type)
//------------------------------------------------------------
enum qml_gguf_ttype_t
{
    QML_GGUF_T_F32 = 0, QML_GGUF_T_F16 = 1, QML_GGUF_T_Q4_0 = 2, QML_GGUF_T_Q4_1 = 3, QML_GGUF_T_Q5_0 = 6, QML_GGUF_T_Q5_1 = 7,
    QML_GGUF_T_Q8_0 = 8, QML_GGUF_T_Q8_1 = 9, QML_GGUF_T_Q2_K = 10, QML_GGUF_T_Q3_K = 11, QML_GGUF_T_Q4_K = 12, QML_GGUF_T_Q5_K = 13,
    QML_GGUF_T_Q6_K = 14, QML_GGUF_T_Q8_K = 15, QML_GGUF_T_IQ2_XXS = 16, QML_GGUF_T_IQ2_XS = 17, QML_GGUF_T_IQ3_XXS = 18,
    QML_GGUF_T_IQ1_S = 19, QML_GGUF_T_IQ4_NL = 20, QML_GGUF_T_IQ3_S = 21, QML_GGUF_T_IQ2_S = 22, QML_GGUF_T_IQ4_XS = 23,
    QML_GGUF_T_I8 = 24, QML_GGUF_T_I16 = 25, QML_GGUF_T_I32 = 26, QML_GGUF_T_I64 = 27, QML_GGUF_T_F64 = 28, QML_GGUF_T_IQ1_M = 29,
    QML_GGUF_T_BF16 = 30, QML_GGUF_T_TQ1_0 = 34, QML_GGUF_T_TQ2_0 = 35, QML_GGUF_T_MXFP4 = 39, QML_GGUF_T_NVFP4 = 40,
    QML_GGUF_T_Q1_0 = 41, QML_GGUF_T_Q2_0 = 42,
    QML_GGUF_T_COUNT = 43
};

#define QML_GGUF_MAX_DIMS 4

struct qml_gguf_t;   // opaque

//------------------------------------------------------------
//Func : qml_gguf_read
//reads and checks a GGUF file's header, metadata and tensor infos
//  in: path; err, err_len (out) — why it was refused
// out: the parsed file, NULL when refused
//------------------------------------------------------------
QML_API qml_gguf_t * qml_gguf_read(const char * path, char * err, size_t err_len);

//------------------------------------------------------------
//Func : qml_gguf_free
//  in: g (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_gguf_free(qml_gguf_t * g);

//------------------------------------------------------------
//Func : qml_gguf_type_layout
//a tensor type's block: values per block and bytes per block (the GGUF type numbers)
//  in: type; blck, size (out)
// out: true for a type with a layout (false: unknown or removed type)
//------------------------------------------------------------
bool qml_gguf_type_layout(int type, int64_t * blck, size_t * size);

// header (v: 2 or 3), alignment (general.alignment, default 32), start of the tensor data, counts
uint32_t     qml_gguf_get_version(const qml_gguf_t * g);
size_t       qml_gguf_get_alignment(const qml_gguf_t * g);
QML_API size_t       qml_gguf_get_data_offset(const qml_gguf_t * g);
int64_t      qml_gguf_get_n_kv(const qml_gguf_t * g);
QML_API int64_t      qml_gguf_get_n_tensors(const qml_gguf_t * g);

// metadata by key id (qml_gguf_find_key: -1 when absent); a getter of another type than the key's returns 0 / NULL
QML_API int64_t      qml_gguf_find_key(const qml_gguf_t * g, const char * key);
const char * qml_gguf_get_key(const qml_gguf_t * g, int64_t id);
QML_API int          qml_gguf_get_kv_type(const qml_gguf_t * g, int64_t id);
uint8_t      qml_gguf_get_val_u8(const qml_gguf_t * g, int64_t id);
int8_t       qml_gguf_get_val_i8(const qml_gguf_t * g, int64_t id);
uint16_t     qml_gguf_get_val_u16(const qml_gguf_t * g, int64_t id);
int16_t      qml_gguf_get_val_i16(const qml_gguf_t * g, int64_t id);
QML_API uint32_t     qml_gguf_get_val_u32(const qml_gguf_t * g, int64_t id);
int32_t      qml_gguf_get_val_i32(const qml_gguf_t * g, int64_t id);
QML_API float        qml_gguf_get_val_f32(const qml_gguf_t * g, int64_t id);
uint64_t     qml_gguf_get_val_u64(const qml_gguf_t * g, int64_t id);
int64_t      qml_gguf_get_val_i64(const qml_gguf_t * g, int64_t id);
double       qml_gguf_get_val_f64(const qml_gguf_t * g, int64_t id);
QML_API bool         qml_gguf_get_val_bool(const qml_gguf_t * g, int64_t id);
QML_API const char * qml_gguf_get_val_str(const qml_gguf_t * g, int64_t id);
// arrays: element type, count, the values packed as the format stores them (numbers and bools; NULL for strings), a string
QML_API int          qml_gguf_get_arr_type(const qml_gguf_t * g, int64_t id);
QML_API size_t       qml_gguf_get_arr_n(const qml_gguf_t * g, int64_t id);
QML_API const void * qml_gguf_get_arr_data(const qml_gguf_t * g, int64_t id);
const char * qml_gguf_get_arr_str(const qml_gguf_t * g, int64_t id, size_t i);

// tensors by index: name, type, ne (QML_GGUF_MAX_DIMS values, 1 past n_dims), offset in the data section, bytes
QML_API const char *    qml_gguf_get_tensor_name(const qml_gguf_t * g, int64_t i);
QML_API int             qml_gguf_get_tensor_type(const qml_gguf_t * g, int64_t i);
QML_API const int64_t * qml_gguf_get_tensor_ne(const qml_gguf_t * g, int64_t i);
uint32_t        qml_gguf_get_tensor_n_dims(const qml_gguf_t * g, int64_t i);
QML_API size_t          qml_gguf_get_tensor_offset(const qml_gguf_t * g, int64_t i);
QML_API size_t          qml_gguf_get_tensor_size(const qml_gguf_t * g, int64_t i);

#endif // QML_GGUF_FILE_H
