// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/backend/qml_backend.cpp — backends behind qml_backend_ops_t.
// CUDA: one device for the runner and the kernel libraries; CPU: host memory only (KV pool and store tests; models need
// CUDA, qml_exec_create refuses another backend).

#include "model/backend/qml_backend.h"
#include "common/qml_env.h"
#include "common/qml_common.h"


#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

namespace
{
//------------------------------------------------------------
//Type : backend_impl_t — a backend (base first)
//------------------------------------------------------------
struct backend_impl_t
{
    qml_backend_t base;
    int           n_threads;     // CPU: compute threads
};

//------------------------------------------------------------
//Func : cuda_init
//opens one CUDA device
//  in: b — backend
//  in: device_index — CUDA device
// out: QML_OK, QML_ERR_UNSUPPORTED (no such device), QML_ERR_IO
//------------------------------------------------------------
qml_status_t cuda_init(qml_backend_t * b, int device_index)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || device_index < 0 || device_index >= n)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_BACKEND, QML_E_UNSUPPORTED), "cuda device %d not present", device_index);
    }
    if (cudaSetDevice(device_index) != cudaSuccess || cudaFree(nullptr) != cudaSuccess)   // the device's context now
        return qml_error_set(QML_ERR_MAKE(QML_MOD_BACKEND, QML_E_IO), "cuda device %d: %s", device_index, cudaGetErrorString(cudaGetLastError()));
    b->device_index = QML_CAST(uint8_t, device_index);
    return QML_OK;
}

//------------------------------------------------------------
//Func : backend_release
//  in: b — backend
// out: none
//------------------------------------------------------------
void backend_release(qml_backend_t * b)
{
    (void) b;
}

//------------------------------------------------------------
//Func : host_available
//  in: none
// out: MemAvailable of /proc/meminfo in bytes (free memory and the page cache the kernel can drop), 0 when unknown
//------------------------------------------------------------
uint64_t host_available()
{
    unsigned long long kb = 0;
    if (FILE * f = fopen("/proc/meminfo", "r"))
    {
        char line[128];
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
                break;
        fclose(f);
    }
    return QML_CAST(uint64_t, kb) << 10;
}

//------------------------------------------------------------
//Func : cuda_device_info
//  in: b — backend
//  in: out (out) — memory, compute capability, name
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t cuda_device_info(qml_backend_t * b, qml_device_info_t * out)
{
    memset(out, 0, sizeof *out);
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, b->device_index) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_BACKEND, QML_E_IO), "cudaGetDeviceProperties failed");
    size_t free_b = 0, total_b = 0;
    cudaSetDevice(b->device_index);
    cudaMemGetInfo(&free_b, &total_b);
    out->mem_total = total_b;
    out->mem_free = free_b;
    if (prop.integrated)                                      // memory shared with the CPU (Jetson): the page cache of the model
        out->mem_free = std::min<uint64_t>(total_b, std::max<uint64_t>(free_b, host_available()));   // files is not "free" there
    out->compute_major = QML_CAST(uint32_t, prop.major);
    out->compute_minor = QML_CAST(uint32_t, prop.minor);
    out->kind = QML_BACKEND_CUDA;
    out->index = b->device_index;
    snprintf(out->name, sizeof out->name, "%.63s", prop.name);
    return QML_OK;
}

//------------------------------------------------------------
//Func : phys_desc
//physical KV layout: token-major span layout when the device has VMM
//  in: b — backend
//  in: g — KV geometry
//  in: block_tokens — tokens per physical block (the pool's chunk in tokens)
//  in: out (out) — descriptor
// out: QML_OK
//------------------------------------------------------------
qml_status_t phys_desc(qml_backend_t * b, const qml_qkvf_geometry_t * g, uint32_t block_tokens,
                            qml_phys_kv_desc_t * out)
{
    memset(out, 0, sizeof *out);
    out->bytes_per_block = g->bytes_per_token * block_tokens;
    out->block_tokens = block_tokens;
    out->alignment = 256;
    out->dtype_k = g->dtype_k;
    out->dtype_v = g->dtype_v;
    out->layout = b->ops->has_vmm(b) ? QML_PHYS_TOKEN_MAJOR_VMM : QML_PHYS_BLOCK_LAYER_MAJOR;
    return QML_OK;
}

//------------------------------------------------------------
//Func : cuda_has_vmm
//  in: b — backend
// out: 1 when the device supports virtual memory management (span layout)
//------------------------------------------------------------
int cuda_has_vmm(qml_backend_t * b)
{
    CUdevice dev;
    int v = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, b->device_index) != CUDA_SUCCESS)
        return 0;
    cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
    return v ? 1 : 0;
}

//------------------------------------------------------------
//Func : cuda_sync
//  in: b — backend
// out: QML_OK
//------------------------------------------------------------
qml_status_t cuda_sync(qml_backend_t * b)
{
    cudaSetDevice(b->device_index);
    cudaDeviceSynchronize();
    return QML_OK;
}

const qml_backend_ops_t k_cuda_ops = { cuda_init, backend_release, cuda_device_info, phys_desc, cuda_has_vmm,
                                       cuda_sync };

//------------------------------------------------------------
//Func : cpu_init
//the host as a backend (host memory; threads from QML_CPU_THREADS, else every hardware thread, reported by device_info)
//  in: b — backend
//  in: device_index — ignored (one host)
// out: QML_OK
//------------------------------------------------------------
qml_status_t cpu_init(qml_backend_t * b, int device_index)
{
    (void) device_index;
    backend_impl_t * c = QML_PTR_CAST(backend_impl_t *, b);
    const char * env = qml_env_get(QML_ENV_CPU_THREADS);
    c->n_threads = env && atoi(env) > 0 ? atoi(env) : QML_CAST(int, std::max(1u, std::thread::hardware_concurrency()));
    b->device_index = 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : cpu_device_info
//  in: b — backend
//  in: out (out) — host memory (total; free = MemAvailable, which counts the page cache the kernel can drop:
//      model files read through the page cache would otherwise leave almost nothing "free"), thread count as the name
// out: QML_OK
//------------------------------------------------------------
qml_status_t cpu_device_info(qml_backend_t * b, qml_device_info_t * out)
{
    memset(out, 0, sizeof *out);
    const uint64_t page = QML_CAST(uint64_t, sysconf(_SC_PAGESIZE));
    out->mem_total = QML_CAST(uint64_t, sysconf(_SC_PHYS_PAGES)) * page;
    out->mem_free = QML_CAST(uint64_t, sysconf(_SC_AVPHYS_PAGES)) * page;
    if (const uint64_t av = host_available())
        out->mem_free = av;
    out->kind = QML_BACKEND_CPU;
    snprintf(out->name, sizeof out->name, "cpu (%d threads)", (QML_PTR_CAST(backend_impl_t *, b))->n_threads);
    return QML_OK;
}

//------------------------------------------------------------
//Func : cpu_has_vmm
//  in: b — backend
// out: 1 (host spans: mmap reserve + mprotect on grow)
//------------------------------------------------------------
int cpu_has_vmm(qml_backend_t * b)
{
    (void) b;
    return 1;
}

//------------------------------------------------------------
//Func : cpu_sync
//  in: b — backend
// out: QML_OK (host work finishes before it returns)
//------------------------------------------------------------
qml_status_t cpu_sync(qml_backend_t * b)
{
    (void) b;
    return QML_OK;
}

const qml_backend_ops_t k_cpu_ops = { cpu_init, backend_release, cpu_device_info, phys_desc, cpu_has_vmm, cpu_sync };
} // namespace

//------------------------------------------------------------
//Func : qml_backend_create
//creates and initializes a backend
//  in: kind — qml_backend_kind_t (phase 1: QML_BACKEND_CUDA, QML_BACKEND_CPU)
//  in: device_index — device
//  in: out (out) — backend
// out: QML_OK, QML_ERR_UNSUPPORTED (backend not built in or device missing), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_backend_create(qml_backend_kind_t kind, int device_index, qml_backend_t ** out)
{
    *out = nullptr;
    if (kind != QML_BACKEND_CUDA && kind != QML_BACKEND_CPU)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_BACKEND, QML_E_UNSUPPORTED), "backend kind %d not built in", QML_CAST(int, kind));
    backend_impl_t * c = new backend_impl_t;
    memset(c, 0, sizeof *c);
    c->base.ops = kind == QML_BACKEND_CPU ? &k_cpu_ops : &k_cuda_ops;
    c->base.kind = QML_CAST(uint8_t, kind);
    qml_status_t st = c->base.ops->init(&c->base, device_index);
    if (st != QML_OK)
    {
        delete c;
        return st;
    }
    *out = &c->base;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_backend_destroy
//frees the backend
//  in: b — backend (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_backend_destroy(qml_backend_t * b)
{
    if (!b)
        return;
    b->ops->release(b);
    delete QML_PTR_CAST(backend_impl_t *, b);
}

//------------------------------------------------------------
//Func : qml_backend_file_pages_drop
//  in: fd — file; off, n — the bytes read
// out: none
//------------------------------------------------------------
void qml_backend_file_pages_drop(int fd, uint64_t off, uint64_t n)
{
    static const bool shared = [] {
        int dev = 0, v = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) == cudaSuccess && v != 0;
    }();
    if (shared)
        posix_fadvise(fd, QML_CAST(off_t, off), QML_CAST(off_t, n), POSIX_FADV_DONTNEED);
}
