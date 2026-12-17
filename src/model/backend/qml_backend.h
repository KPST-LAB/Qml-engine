// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/backend/qml_backend.h
//
// ⑦ Backend — CUDA / ROCm / NPU / CPU.
// Declares the PHYSICAL KV layout the backend's attention reads. Phase 1
// uses the span layout (token-major virtual spans, engine/kvsched/qml_kv_pool.h) on CUDA
// and host memory; import/export is a contiguous copy done by the pool.
// CUDA runs the runner and the kernel libraries; CPU is host memory only;
// NPU is a vendor backend behind the same ops table.

#ifndef QML_BACKEND_H
#define QML_BACKEND_H

#include "qml/qml_engine.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_phys_layout_t
//------------------------------------------------------------
typedef enum
{
    QML_PHYS_TOKEN_MAJOR_VMM   = 0, // span layout: [slot span][token][layer][K|V][head][dim] (CUDA VMM / host mmap)
    QML_PHYS_BLOCK_LAYER_MAJOR = 1, // [layer][K|V][block][token][head][dim] (fallback when VMM is missing)
    QML_PHYS_NPU_TILED         = 2, // vendor tile layout
} qml_phys_layout_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_phys_kv_desc_t
//------------------------------------------------------------
typedef struct
{
    uint64_t bytes_per_block;
    uint32_t block_tokens;     // tokens per physical block
    uint32_t alignment;        // byte alignment of a block
    uint16_t dtype_k;          // physical dtype (may differ from QKVF codec)
    uint16_t dtype_v;
    uint8_t  layout;           // qml_phys_layout_t
    uint8_t  reserved[3];
} qml_phys_kv_desc_t;

//------------------------------------------------------------
//Type : qml_device_info_t
//------------------------------------------------------------
typedef struct
{
    uint64_t mem_total;
    uint64_t mem_free;
    uint32_t compute_major;    // CUDA sm / gfx major
    uint32_t compute_minor;
    uint8_t  kind;             // qml_backend_kind_t
    uint8_t  index;
    uint8_t  reserved[6];
    char     name[64];
} qml_device_info_t;

QML_PACK_END

struct qml_backend;

//------------------------------------------------------------
//Type : qml_backend_ops_t
//------------------------------------------------------------
typedef struct
{
    qml_status_t (*init)(struct qml_backend * b, int device_index);
    void         (*release)(struct qml_backend * b);
    qml_status_t (*device_info)(struct qml_backend * b, qml_device_info_t * out);
    qml_status_t (*phys_desc)(struct qml_backend * b, const qml_qkvf_geometry_t * g,
                              uint32_t block_tokens, qml_phys_kv_desc_t * out);
    int          (*has_vmm)(struct qml_backend * b);   // 1 = span layout available
    qml_status_t (*sync)(struct qml_backend * b);
} qml_backend_ops_t;

//------------------------------------------------------------
//Type : qml_backend_t (base; per-backend structs embed it FIRST)
//------------------------------------------------------------
typedef struct qml_backend
{
    const qml_backend_ops_t * ops;
    uint8_t                   kind;          // qml_backend_kind_t
    uint8_t                   device_index;
} qml_backend_t;

//------------------------------------------------------------
//Func : qml_backend_create
// out: QML_OK, QML_ERR_UNSUPPORTED (backend not built in)
//------------------------------------------------------------
QML_API qml_status_t qml_backend_create(qml_backend_kind_t kind, int device_index, qml_backend_t ** out);

//------------------------------------------------------------
//Func : qml_backend_destroy
//frees the backend
//  in: b — backend (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void         qml_backend_destroy(qml_backend_t * b);

QML_EXTERN_C_END

//------------------------------------------------------------
//Func : qml_backend_file_pages_drop
//a part of a model file read into GPU memory: its page cache let go on a GPU that shares its memory with the CPU (Jetson),
//nothing on other GPUs. There the cached file took all free memory and a cudaMalloc waited up to 4.9 s for pages (Jetson AGX
//Thor, Qwen4-35B-A3B Q8_0: the first 3,685-token prompt 30 s, 2.6 s without the cached pages)
//  in: fd — file; off, n — the bytes read
// out: none
//------------------------------------------------------------
void qml_backend_file_pages_drop(int fd, uint64_t off, uint64_t n);

#endif // QML_BACKEND_H
