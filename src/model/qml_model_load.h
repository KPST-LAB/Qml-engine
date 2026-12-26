// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_model_load.h
//
// Parallel, layer-wise weight loading.
//
// Why it is possible: a GGUF header lists every tensor's absolute offset
// and size (data section aligned to general.alignment), and converted
// checkpoints store tensors grouped by layer (blk.N.*). So each layer is
// one or a few contiguous byte ranges that can be read independently.
// safetensors gives the same per tensor (data_offsets), across shards.
//
// Why it is needed: llama.cpp loads tensors in one loop on one thread;
// with mmap the GPU upload waits on 4 KiB page faults, without mmap it
// stages through 4 x 1 MiB pinned buffers (llama-model-loader.cpp).
// Neither keeps a fast NVMe queue full, and multi-GPU devices load one
// after another.
//
// Pipeline (per load unit = one layer on one device):
//
//   I/O threads (io_threads)       copy streams (per device)
//   pread / O_DIRECT / cuFile  -->  pinned staging ring  -->  H2D async
//                                   (+ xform on CPU or     (+ dtype / permute
//                                    GPU: permute Q/K,       kernels on GPU)
//                                    split fused QKV)
//
//   - units are ordered by file offset per device to keep reads sequential
//   - devices load concurrently (each GPU has its own PCIe link)
//   - read of unit i+1 overlaps the H2D copy of unit i
//   - lower bound of load time = total bytes / min(storage BW, PCIe BW
//     per device x devices); the loader reports how close it gets
//
// Other startup work runs in parallel with weight loading:
// tokenizer build, store open + schema check, KV pool allocation, backend
// init (CUDA context, cuBLAS handles), session PREWARM planning.
// Requests are accepted only when the model state is QML_LOAD_READY.
//
// Restart without reloading (weight holder):
// a separate small process keeps the weights in device memory and hands
// CUDA IPC memory handles to the engine; an engine restart re-attaches
// in milliseconds instead of reading the file again. Same idea as the
// session store: process lifetime and state lifetime are separated.

#ifndef QML_MODEL_LOAD_H
#define QML_MODEL_LOAD_H

#include "qml/qml_model.h"

QML_EXTERN_C_BEGIN

#define QML_WEIGHT_IMAGE_MAGIC   0x474D4951u // "QIMG"
// a weight image's record of an adapter merged at the conversion (qml_convert --adapter): a U8 tensor of this name holding the
// adapter file's name, a new line and the SHA-256 (hex) of its tensor table; readers that look for weights by name skip it
#define QML_WEIGHT_IMAGE_ADAPTER "qml.adapter"
#define QML_WEIGHT_IMAGE_ALIGN   (2u * 1024u * 1024u) // 2 MiB: huge pages, O_DIRECT, GDS

//------------------------------------------------------------
//Type : qml_load_state_t
//------------------------------------------------------------
typedef enum
{
    QML_LOAD_PENDING = 0,
    QML_LOAD_READING = 1,
    QML_LOAD_COPYING = 2,
    QML_LOAD_READY   = 3,
    QML_LOAD_FAILED  = 4,
} qml_load_state_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_load_range_t
//one contiguous byte range in one file
//------------------------------------------------------------
typedef struct
{
    uint64_t file_offset;
    uint64_t n_bytes;
    uint64_t dst_offset;       // offset inside the unit's device buffer
    uint32_t tensor_first;     // index into qml_load_plan_t.order
    uint16_t n_tensors;        // tensors covered by this range
    uint16_t shard;            // file index
} qml_load_range_t;

//------------------------------------------------------------
//Type : qml_load_unit_t
//one layer (or the model-level tensors, layer = -1) on one device
//------------------------------------------------------------
typedef struct
{
    uint64_t bytes;            // sum of ranges
    uint32_t range_first;      // index into qml_load_plan_t.ranges
    uint32_t n_ranges;
    int16_t  layer;            // -1 = token_embd / output / norms
    uint8_t  device;           // backend device index
    uint8_t  needs_xform;      // 1 = permute / split / dtype conversion on the way
    uint8_t  state;            // qml_load_state_t
    uint8_t  reserved[3];
} qml_load_unit_t;

//------------------------------------------------------------
//Type : qml_load_progress_t
//------------------------------------------------------------
typedef struct
{
    uint64_t bytes_total;
    uint64_t bytes_read;
    uint64_t bytes_uploaded;
    int64_t  t_start_us;
    int64_t  t_read_us;        // wall time with at least one read in flight
    int64_t  t_upload_us;
    uint32_t units_total;
    uint32_t units_ready;
    float    read_gbps;        // measured
    float    upload_gbps;
} qml_load_progress_t;

//------------------------------------------------------------
//Type : qml_weight_image_header_t
//prepared weight image: the model already in engine layout (Q/K
//permuted, fused tensors split, dtype converted, CPU repack done), one
//2 MiB aligned contiguous block per (device, layer), so loading is pure
//sequential reads + copies. built once per (model, device layout).
//------------------------------------------------------------
typedef struct
{
    uint32_t magic;            // QML_WEIGHT_IMAGE_MAGIC
    uint16_t abi_version;
    uint16_t n_devices;
    uint64_t data_offset;      // QML_WEIGHT_IMAGE_ALIGN aligned
    uint64_t data_bytes;
    uint32_t n_units;
    uint32_t n_tensors;
    uint8_t  model_fp[QML_FINGERPRINT_SIZE];  // source model fingerprint
    uint8_t  layout_fp[QML_FINGERPRINT_SIZE]; // device split + backend + xform settings
    uint8_t  source_stat[32];  // (dev, inode, size, mtime) of the source file(s)
} qml_weight_image_header_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_load_range_t)  == 32,  "qml_load_range_t layout");
QML_STATIC_ASSERT(sizeof(qml_load_unit_t)   == 24,  "qml_load_unit_t layout");
QML_STATIC_ASSERT(sizeof(qml_weight_image_header_t) == 128, "qml_weight_image_header_t layout");

//------------------------------------------------------------
//Type : qml_load_plan_t (not packed: owns arrays)
//------------------------------------------------------------
typedef struct
{
    qml_load_unit_t *  units;
    qml_load_range_t * ranges;
    uint32_t *         order;      // tensor indices sorted by (unit, file offset); ranges index into it
    uint32_t           n_units;
    uint32_t           n_ranges;
    uint8_t            n_devices;
} qml_load_plan_t;

//------------------------------------------------------------
//Func : qml_load_plan_build
//groups tensors into per-layer units, assigns devices by layer split,
//merges adjacent tensors into contiguous ranges
//  in: m — opened model (tensor table only, no data read yet)
//  in: layer_device — device index per layer (n_layer entries), NULL = all on 0
//  in: out (out) — plan; free with qml_load_plan_free
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_load_plan_build(const qml_model_base_t * m, const uint8_t * layer_device,
                                 qml_load_plan_t * out);

//------------------------------------------------------------
//Func : qml_load_plan_free
//frees the arrays of a plan
//  in: plan — plan from qml_load_plan_build
// out: none
//------------------------------------------------------------
QML_API void         qml_load_plan_free(qml_load_plan_t * plan);

typedef struct qml_loader qml_loader_t; // opaque

//------------------------------------------------------------
//Type : qml_load_dst_fn
//where tensor idx goes: the caller (engine/exec) returns the address of
//the tensor's storage — a device pointer on the given device, or a host
//pointer when device < 0. called once per tensor before loading starts.
//------------------------------------------------------------
typedef void * (*qml_load_dst_fn)(void * user, uint32_t tensor_idx, int * out_device);

//------------------------------------------------------------
//Func : qml_loader_start
//starts the I/O threads (one CUDA stream each); returns at once.
//each thread reads blocks of params->read_block bytes (O_DIRECT when
//params->io_mode == QML_LOAD_IO_DIRECT) into its pinned staging ring and
//copies the overlapping part of every tensor to its destination.
//  in: m — opened model
//  in: plan — from qml_load_plan_build
//  in: dst, user — destination resolver
//  in: params — io_threads, read_block, staging_bytes, io_mode (NULL = defaults)
//  in: out (out) — loader; wait with qml_loader_wait, free with qml_loader_destroy
// out: QML_OK, QML_ERR_NO_MEMORY (pinned staging), QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_loader_start(qml_model_base_t * m, const qml_load_plan_t * plan,
                              qml_load_dst_fn dst, void * user,
                              const qml_model_params_t * params, qml_loader_t ** out);

//------------------------------------------------------------
//Func : qml_loader_wait
//  in: timeout_ms — -1 = until done
// out: QML_OK (all units READY), QML_TIMEOUT, or the first unit error
//------------------------------------------------------------
QML_API qml_status_t qml_loader_wait(qml_loader_t * l, int32_t timeout_ms);

//------------------------------------------------------------
//Func : qml_loader_progress
//progress counters (bytes read and copied, elapsed time, bandwidth)
//  in: l — loader
//  in: out (out) — progress
// out: none
//------------------------------------------------------------
void         qml_loader_progress(const qml_loader_t * l, qml_load_progress_t * out);

//------------------------------------------------------------
//Func : qml_loader_destroy
//waits for completion and frees the loader
//  in: l — loader (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void         qml_loader_destroy(qml_loader_t * l);

//------------------------------------------------------------
//Func : qml_weight_image_build
//writes a prepared weight image for the given plan (offline tool)
//  in: m — opened model
//  in: plan — device layout
//  in: path — output file
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_weight_image_build(const qml_model_base_t * m, const qml_load_plan_t * plan,
                            const char * path);

//------------------------------------------------------------
//Func : qml_weight_image_is_valid
// out: 1 if the image at path matches the model and layout, else 0
//------------------------------------------------------------
int qml_weight_image_is_valid(const char * path, const qml_model_base_t * m, const qml_load_plan_t * plan);

//------------------------------------------------------------
//Type : qml_weight_image_source_t
//the bytes of tensor i of the table being written (qml_weight_image_write)
//  in: ctx; i — index into the table; dst (out); n_bytes — the tensor's n_bytes
// out: QML_OK, or an error that stops the write
//------------------------------------------------------------
typedef qml_status_t (*qml_weight_image_source_t)(void * ctx, uint32_t i, void * dst, uint64_t n_bytes);

//------------------------------------------------------------
//Type : qml_weight_image_t (not packed: owns its table) — an open weight image
//------------------------------------------------------------
typedef struct
{
    qml_weight_image_header_t header;
    qml_tensor_desc_t *       table;   // header.n_tensors entries; file_offset: absolute in the file
    int                       fd;
} qml_weight_image_t;

//------------------------------------------------------------
//Func : qml_image_tmp_lock
//opens path + ".tmp" for one writer: two servers that open the same model for the first time make the same file, and both
//wrote (and truncated) one temporary file before. The writer holds a file lock (flock) until it closes the file, so it must
//rename or unlink the file BEFORE the close. A second writer waits here; the lock of a process that ended is gone, and what
//it left is emptied
//  in: path — the file to be made
//  in: made (out) — true when another writer finished or gave up while this one waited: look at path again; nothing is open
// out: the file, empty and locked; -1 when made is true or on an error (errno)
//------------------------------------------------------------
int qml_image_tmp_lock(const char * path, bool * made);

//------------------------------------------------------------
//Func : qml_weight_image_write
//a weight image of any model kind: header, the tensor table, then the tensors in load order (model-level first, then layer by
//layer; each layer from a QML_WEIGHT_IMAGE_ALIGN boundary, tensors 256-byte aligned), written to path.tmp and renamed (one
//writer at a time; an equal image that another process finished meanwhile is taken as it is: qml_image_tmp_lock).
//The table's file offsets are the image's (the given ones are not used); the bytes come from source as the model kind lays
//them out (dtype, shape and layer of each descriptor)
//  in: path; tensors, n — the table; source, ctx; fingerprint — QML_FINGERPRINT_SIZE bytes for the header's model_fp, or NULL
// out: QML_OK, QML_ERR_IO, the source's error
//------------------------------------------------------------
QML_API qml_status_t qml_weight_image_write(const char * path, const qml_tensor_desc_t * tensors, uint32_t n, qml_weight_image_source_t source,
                                            void * ctx, const uint8_t * fingerprint);

//------------------------------------------------------------
//Func : qml_weight_image_open
//a weight image's header and tensor table, checked (magic, abi 1, the data inside the file)
//  in: path; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND (no file), QML_ERR_FORMAT, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_weight_image_open(const char * path, qml_weight_image_t ** out);

//------------------------------------------------------------
//Func : qml_weight_image_read
//  in: img; offset — absolute in the file (a descriptor's file_offset); dst (out); n_bytes
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_weight_image_read(const qml_weight_image_t * img, uint64_t offset, void * dst, uint64_t n_bytes);

//------------------------------------------------------------
//Func : qml_weight_image_close
//  in: img (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_weight_image_close(qml_weight_image_t * img);

//------------------------------------------------------------
//Func : qml_fingerprint_fast
//QML_FP_HEADER fingerprint: SHA-256 over format, arch, hyper-parameters, the tensor table and 64 sampled 1 MiB windows of tensor data
//  in: m — opened model
//  in: out (out) — 32 bytes
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_fingerprint_fast(const qml_model_base_t * m, uint8_t out[QML_FINGERPRINT_SIZE]);

QML_EXTERN_C_END

#endif // QML_MODEL_LOAD_H
