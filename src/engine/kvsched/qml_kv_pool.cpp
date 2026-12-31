// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/kvsched/qml_kv_pool.cpp — span-layout KV pool (CUDA VMM / host mmap).

#include "engine/kvsched/qml_kv_pool.h"
#include "common/qml_common.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <numeric>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace
{
const uint64_t k_host_granularity = 2u << 20;   // host chunks follow the CUDA page size (huge-page friendly)
const uint64_t k_max_aligned_chunk = 64ull << 20; // TOKEN_ALIGNED: lcm(granularity, stride) limit (span experiment, quantized row padding)

//------------------------------------------------------------
//Func : kv_row_bytes
//bytes of n elements of a KV dtype
//  in: dtype — qml_dtype_t
//  in: n — elements (QML_DTYPE_I8: the values of all KV heads of a row's K or V); v — the V part (QML_DTYPE_I8: with the scales)
// out: bytes, 0 if not a KV type
//------------------------------------------------------------
uint64_t kv_row_bytes(uint16_t dtype, uint64_t n, bool v = false)
{
    switch (QML_CAST(qml_dtype_t, dtype))
    {
    case QML_DTYPE_F32:  return n * 4;
    case QML_DTYPE_F16:
    case QML_DTYPE_BF16: return n * 2;
    case QML_DTYPE_Q8_0: return n / 32 * 34;
    case QML_DTYPE_Q4_0: return n / 32 * 18;
    case QML_DTYPE_I8:   return n + (v ? 128 : 0);   // codes; the V part ends with a 128-byte block of the K and V scales
    case QML_DTYPE_UNKNOWN: case QML_DTYPE_F8_E4M3: case QML_DTYPE_F8_E5M2: case QML_DTYPE_I16:
    case QML_DTYPE_I32: case QML_DTYPE_I64: case QML_DTYPE_U8: case QML_DTYPE_BOOL: case QML_DTYPE_Q4_1: case QML_DTYPE_Q5_0:
    case QML_DTYPE_Q5_1: case QML_DTYPE_Q2_K: case QML_DTYPE_Q3_K: case QML_DTYPE_Q4_K: case QML_DTYPE_Q5_K:
    case QML_DTYPE_Q6_K: case QML_DTYPE_IQ4_NL: case QML_DTYPE_MXFP4: case QML_DTYPE_IQ2_XXS: case QML_DTYPE_IQ2_XS:
    case QML_DTYPE_IQ3_XXS: case QML_DTYPE_IQ1_S: case QML_DTYPE_IQ3_S: case QML_DTYPE_IQ2_S: case QML_DTYPE_IQ4_XS:
    case QML_DTYPE_IQ1_M: case QML_DTYPE_TQ1_0: case QML_DTYPE_TQ2_0: case QML_DTYPE_MXFP8: case QML_DTYPE_NVFP4:
    case QML_DTYPE_E8FP4: case QML_DTYPE_NVFP4_LR:
    default:             return 0;
    }
}

//------------------------------------------------------------
//Func : cu_err
//CUDA driver error text
//  in: r — CUresult
// out: static text
//------------------------------------------------------------
const char * cu_err(CUresult r)
{
    const char * s = "?";
    cuGetErrorString(r, &s);
    return s;
}

//------------------------------------------------------------
//Func : host_map
//maps one host chunk (a range of the pool's memfd) at a fixed address
//  in: addr — span address; fd — memfd; c — chunk id; chunk — bytes; prot — PROT_READ [| PROT_WRITE]
// out: true on success
//------------------------------------------------------------
bool host_map(uint64_t addr, int fd, uint32_t c, uint64_t chunk, int prot)
{
    if (mmap(QML_PTR_CAST(void *, addr), chunk, prot, MAP_SHARED | MAP_FIXED, fd, QML_CAST(off_t, QML_CAST(uint64_t, c) * chunk)) == MAP_FAILED)
        return false;
    madvise(QML_PTR_CAST(void *, addr), chunk, MADV_DONTDUMP);              // sessions' KV: never in a core dump
    return true;
}

//------------------------------------------------------------
//Func : host_unmap
//puts a span range back to the reservation (no access, no backing)
//  in: addr, bytes — range
// out: true on success
//------------------------------------------------------------
bool host_unmap(uint64_t addr, uint64_t bytes)
{
    return mmap(QML_PTR_CAST(void *, addr), bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) != MAP_FAILED;
}

//------------------------------------------------------------
//Func : host_zero
//zeroes a host chunk and returns its pages to the kernel (reads give zeros)
//  in: fd — memfd; c — chunk id; chunk — bytes
// out: true on success
//------------------------------------------------------------
bool host_zero(int fd, uint32_t c, uint64_t chunk)
{
    return fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, QML_CAST(off_t, QML_CAST(uint64_t, c) * chunk), QML_CAST(off_t, chunk)) == 0;
}

//------------------------------------------------------------
//Func : aligned_stride
//smallest token row stride (multiple of 256 B, >= bytes_per_token) whose
//lcm with the granularity stays within k_max_aligned_chunk
//  in: bpt — bytes per token of the geometry
//  in: gran — mapping granularity
//  in: out_chunk (out) — lcm(gran, stride)
// out: stride, 0 when none within 2 x bpt
//------------------------------------------------------------
uint64_t aligned_stride(uint64_t bpt, uint64_t gran, uint64_t * out_chunk)
{
    for (uint64_t b = (bpt + 255) / 256 * 256; b <= bpt * 2; b += 256)
    {
        uint64_t l = std::lcm(gran, b);
        if (l <= k_max_aligned_chunk)
        {
            *out_chunk = l;
            return b;
        }
    }
    return 0;
}

//------------------------------------------------------------
//Type : slot_t — one span
//------------------------------------------------------------
struct slot_t
{
    uint64_t              owner = 0;
    std::vector<uint32_t> chunks;     // chunk ids in mapping order
    uint32_t              ro_chunks = 0;   // leading chunks mapped read-only (shared prefix)
    uint32_t              used = 0;        // tokens the session needs mapped (reserve raises it, set_used lowers it);
                                           // chunks past it can be taken back when the pool runs out
};
//------------------------------------------------------------
//Type : prefix_t — a held shared prefix: whole chunks frozen read-only (taken from the
//       slot that computed them, one reference held here) and a private chunk with the rows past the last whole chunk;
//       all mapped read-only into the prefix's own address range so a new slot can copy the tail from it
//------------------------------------------------------------
struct prefix_t
{
    uint64_t              key = 0;
    std::vector<uint32_t> chunks;          // whole chunks, then the tail chunk (tail_rows > 0)
    uint32_t              n_tokens = 0, tail_rows = 0;
    uint64_t              va = 0, va_bytes = 0;
    uint64_t              last_use = 0;
};
} // namespace

struct qml_kv_pool
{
    qml_qkvf_geometry_t                       g;
    qml_kv_pool_params_t                      p;
    bool                                      cuda = false;
    uint64_t                                  gran = 0, chunk = 0, span = 0;
    uint64_t                                  stride = 0;    // bytes between token rows
    uint32_t                                  tpc = 0;       // TOKEN_ALIGNED: rows per chunk
    uint64_t                                  row_k = 0, row_v = 0;
    std::vector<uint64_t>                     k_off, v_off;   // per KV layer inside one token
    uint64_t                                  va = 0;
    uint64_t                                  va_bytes = 0;
    std::vector<CUmemGenericAllocationHandle> handles;   // CUDA: one per chunk
    int                                       fd = -1;   // host: memfd, chunk c = bytes [c * chunk, (c + 1) * chunk)
    std::vector<uint8_t>                      dirty;     // chunk may hold another slot's data
    std::vector<uint16_t>                     refs;      // slots mapping the chunk
    std::vector<uint32_t>                     free_chunks;
    std::vector<slot_t>                       slots;
    uint64_t                                  map_calls = 0, zeroed = 0, reclaimed = 0;
    std::vector<prefix_t>                     prefixes;      // held shared prefixes (CUDA)
    uint64_t                                  prefix_clock = 0, prefix_maps = 0, unshared = 0;
    uint64_t                                  scratch = 0;   // one chunk of address space: copy-on-write staging (CUDA)
    mutable std::mutex                        mu;
    // CUDA: the pool's own zero fills and copies run on this non-blocking stream and the pool waits for it alone. A
    // context-wide wait (cuCtxSynchronize) would also wait on a stream another thread is capturing (a CUDA graph), and that
    // capture then fails ("operation failed due to a previous error during capture", qml_serve aborted with RIG and imports
    // at once)
    CUstream                                  zs = nullptr;
    // qml_serve --gpus: pools of the same geometry on the other GPUs, kept in step (every slot operation runs on each, the
    // GPU of the layers [lo, hi) of a token row holds those rows' bytes); empty: one GPU
    std::vector<qml_kv_pool *>                mirrors;
    std::vector<int32_t>                      peers;   // the other GPUs of a split pool: its mappings readable there too
    std::vector<uint64_t>                     mirror_lo, mirror_hi;
    // qml_kv_pool_add_part: the group's pools have rows of different widths (each GPU its own layers' bytes); the row copies
    // between host and pool (copy_in, write_bytes, copy_out) are refused then
    bool                                      parts = false;

    uint64_t slot_base(uint32_t s) const { return va + QML_CAST(uint64_t, s) * span; }
    uint32_t mapped_tokens(uint32_t s) const { return QML_CAST(uint32_t, slots[s].chunks.size() * chunk / stride); }
};

//------------------------------------------------------------
//Func : chunks_commit
//device memory behind the pool's new chunks where cuMemCreate alone takes none (WSL2: it is taken when a chunk is first
//mapped; the --expert-host cache, sized after the pool, then took it, and a later slot's first rows had no memory): every
//chunk mapped once at the staging range. Nothing to do where the free memory already fell by the chunks (native Linux)
//  in: kp — pool (CUDA), its chunks just created; free0 — the device's free bytes before them
// out: none (a chunk without memory: pool_reserve reports it)
//------------------------------------------------------------
static void chunks_commit(const qml_kv_pool * kp, size_t free0)
{
    size_t free1 = 0, total = 0;
    const uint64_t bytes = kp->handles.size() * kp->chunk;
    if (!kp->scratch || !bytes || cuMemGetInfo(&free1, &total) != CUDA_SUCCESS || (free0 > free1 && free0 - free1 >= bytes / 2))
        return;
    CUmemAccessDesc rw;
    memset(&rw, 0, sizeof rw);
    rw.location.type = CU_MEM_LOCATION_TYPE_DEVICE, rw.location.id = kp->p.device, rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const CUdeviceptr a = QML_CAST(CUdeviceptr, kp->scratch);
    size_t n = 0;
    for (CUmemGenericAllocationHandle h : kp->handles)
    {
        if (cuMemMap(a, kp->chunk, 0, h, 0) != CUDA_SUCCESS)
            break;
        const CUresult r = cuMemSetAccess(a, kp->chunk, &rw, 1);
        cuMemUnmap(a, kp->chunk);
        if (r != CUDA_SUCCESS)
            break;
        n++;
    }
    qml_log(n < kp->handles.size() ? QML_LOG_WARN : QML_LOG_INFO, "kv_pool", "device memory taken for %zu of %zu chunks by mapping each once", n,
            kp->handles.size());
}

//------------------------------------------------------------
//Func : qml_kv_pool_create
//reserves the slot spans and creates the physical chunks
//  in: g — KV geometry
//  in: p — pool parameters
//  in: out (out) — pool
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_create(const qml_qkvf_geometry_t * g, const qml_kv_pool_params_t * p,
                                           qml_kv_pool_t ** out)
{
    *out = nullptr;
    if (!g || !p || !g->bytes_per_token || !p->n_slots || !p->max_tokens)
        return qml_error_set(QML_ERR_INVALID_ARG, "kv_pool: empty geometry or params");
    qml_kv_pool * kp = new qml_kv_pool;
    kp->g = *g;
    kp->p = *p;
    kp->cuda = p->device >= 0;
    kp->row_k = kv_row_bytes(g->dtype_k, QML_CAST(uint64_t, g->n_head_kv) * g->head_dim_k);
    kp->row_v = g->v_in_k ? 0 : kv_row_bytes(g->dtype_v, QML_CAST(uint64_t, g->n_head_kv) * g->head_dim_v, true);   // MLA: V inside K
    // per KV layer offsets: K row then V row, each layer at its kind's widths (Gemma 4 sliding-window layers)
    {
        const uint64_t hkv_swa = g->n_head_kv_swa ? g->n_head_kv_swa : g->n_head_kv;
        const uint64_t rks = g->head_dim_k_swa ? kv_row_bytes(g->dtype_k, hkv_swa * g->head_dim_k_swa) : kp->row_k;
        const uint64_t rvs = g->head_dim_k_swa ? kv_row_bytes(g->dtype_v, hkv_swa * g->head_dim_v_swa) : kp->row_v;
        // bytes past K and V in each layer's part of the row (Mistral 5's indexer key, qml_kv_layer_t.idx_bytes): layers of one width
        const uint64_t kv = kp->row_k + kp->row_v, lb = g->n_layer && !g->head_dim_k_swa ? g->bytes_per_token / g->n_layer : 0;
        const uint64_t more = lb > kv && lb * g->n_layer == g->bytes_per_token ? lb - kv : 0;
        uint64_t off = 0;
        for (uint32_t l = 0; l < g->n_layer; l++)
        {
            const bool swa = g->head_dim_k_swa && g->n_swa && g->swa_pattern && l % g->swa_pattern != QML_CAST(uint32_t, g->swa_pattern) - 1;
            kp->k_off.push_back(off);
            kp->v_off.push_back(g->v_in_k ? off : off + (swa ? rks : kp->row_k));
            off += swa ? rks + rvs : kv + more;
        }
        if (g->head_dim_k_swa && off != g->bytes_per_token)
        {
            delete kp;
            return qml_error_set(QML_ERR_INVALID_ARG, "kv_pool: layer rows %llu != bytes_per_token %llu", QML_CAST(unsigned long long, off),
                                 QML_CAST(unsigned long long, g->bytes_per_token));
        }
    }
    uint32_t cp = p->chunk_pages ? p->chunk_pages : 1;

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof prop);
    if (kp->cuda)
    {
        if (cudaSetDevice(p->device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess)   // primary context
        {
            delete kp;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "cuda device %d unavailable", p->device);
        }
        CUdevice dev;
        cuDeviceGet(&dev, p->device);
        int vmm = 0;
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
        if (!vmm)
        {
            delete kp;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_UNSUPPORTED), "device %d has no VMM", p->device);
        }
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = p->device;
        size_t gran = 0;
        cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        kp->gran = gran;
    }
    else
        kp->gran = k_host_granularity;
    if (p->chunk_mode == QML_KV_CHUNK_TOKEN_ALIGNED)
    {
        uint64_t base_chunk = 0;
        kp->stride = aligned_stride(g->bytes_per_token, kp->gran, &base_chunk);
        if (!kp->stride)
        {
            delete kp;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_UNSUPPORTED), "no token-aligned chunk for %llu B/token",
                                 QML_CAST(unsigned long long, g->bytes_per_token));
        }
        uint64_t want = QML_CAST(uint64_t, p->chunk_min_mib) << 20;
        kp->chunk = (want + base_chunk - 1) / base_chunk * base_chunk;
        if (kp->chunk < base_chunk)
            kp->chunk = base_chunk;
        // block_chunks: a physical chunk = one 256-row identity block when that is a whole number of mapping units:
        // shared prefixes are mapped block by block
        if (p->block_chunks && (256ull * kp->stride) % base_chunk == 0)
            kp->chunk = 256ull * kp->stride;
        kp->tpc = QML_CAST(uint32_t, kp->chunk / kp->stride);
    }
    else
    {
        kp->stride = g->bytes_per_token;
        kp->chunk = kp->gran * cp;
    }
    kp->span = (QML_CAST(uint64_t, p->max_tokens) * kp->stride + kp->chunk - 1) / kp->chunk * kp->chunk;
    if (p->chunk_mode == QML_KV_CHUNK_TOKEN_ALIGNED)
    {
        // a slot holds whole 256-row identity blocks and whole chunks: rows a multiple of
        // lcm(rows per chunk, 256); only address space grows, rows are backed as they are reserved
        const uint64_t unit = std::lcm<uint64_t>(kp->tpc, 256);
        kp->span = (QML_CAST(uint64_t, p->max_tokens) + unit - 1) / unit * unit * kp->stride;
    }
    kp->va_bytes = kp->span * p->n_slots;

    if (kp->cuda)
    {
        CUdeviceptr va = 0;
        CUresult r = cuMemAddressReserve(&va, kp->va_bytes, kp->gran, 0, 0);
        if (r != CUDA_SUCCESS)
        {
            unsigned long long want = QML_CAST(unsigned long long, kp->va_bytes);   // read before kp is freed
            delete kp;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "reserve %llu B VA: %s", want,
                                 cu_err(r));
        }
        kp->va = va;
        CUdeviceptr sc = 0;                                  // copy-on-write staging (one chunk of address space)
        if (cuMemAddressReserve(&sc, kp->chunk, kp->gran, 0, 0) == CUDA_SUCCESS)
            kp->scratch = sc;
    }
    else
    {
        void * a = mmap(nullptr, kp->va_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (a == MAP_FAILED)
        {
            delete kp;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "mmap reserve: %s", strerror(errno));
        }
        kp->va = QML_PTR_CAST(uint64_t, a);
    }

    // a budget that holds every slot's tokens holds their spans, which are whole chunks (a model with
    // little KV per token can have one chunk larger than all its tokens: hybrid recurrent models)
    uint64_t budget = p->budget_bytes;
    if (budget >= QML_CAST(uint64_t, p->n_slots) * p->max_tokens * g->bytes_per_token)
        budget = std::max(budget, kp->va_bytes);
    uint32_t n_chunks = QML_CAST(uint32_t, budget / kp->chunk);
    if (!kp->cuda)
    {
        // host chunks are ranges of one memfd (sparse until written), so a chunk can be mapped into two
        // spans like a CUDA allocation handle (shared prefix)
        kp->fd = memfd_create("qml_kv_pool", MFD_CLOEXEC);
        if (kp->fd < 0 || ftruncate(kp->fd, QML_CAST(off_t, QML_CAST(uint64_t, n_chunks) * kp->chunk)) != 0)
        {
            const int err = errno;
            if (kp->fd >= 0)
                close(kp->fd);
            munmap(QML_PTR_CAST(void *, kp->va), kp->va_bytes);
            delete kp;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "host chunks (memfd): %s", strerror(err));
        }
    }
    kp->dirty.assign(n_chunks, 1);                 // fresh physical memory: treat as foreign data
    size_t free0 = 0, total = 0;                   // the device's free memory before the chunks (chunks_commit)
    if (kp->cuda && cuMemGetInfo(&free0, &total) != CUDA_SUCCESS)
        free0 = 0;
    for (uint32_t i = 0; i < n_chunks; i++)
    {
        if (kp->cuda)
        {
            CUmemGenericAllocationHandle h;
            CUresult r = cuMemCreate(&h, kp->chunk, &prop, 0);
            if (r != CUDA_SUCCESS)
            {
                qml_log(QML_LOG_WARN, "kv_pool", "created %u of %u chunks: %s", i, n_chunks, cu_err(r));
                kp->dirty.resize(i);
                break;
            }
            kp->handles.push_back(h);
        }
        kp->free_chunks.push_back(i);
    }
    if (!kp->cuda)
        std::fill(kp->dirty.begin(), kp->dirty.end(), 0);   // a new memfd reads zeros
    else
        chunks_commit(kp, free0);
    kp->refs.assign(kp->dirty.size(), 0);
    // pop from the back: hand out low ids first
    std::reverse(kp->free_chunks.begin(), kp->free_chunks.end());
    kp->slots.resize(p->n_slots);
    qml_log(QML_LOG_INFO, "kv_pool", "%s: %u slots x %.2f GiB span, chunk %.1f MiB (%u tokens), %zu chunks (%.2f GiB), %llu B/token, stride %llu",
            kp->cuda ? "cuda" : "host", p->n_slots, QML_CAST(double, kp->span) / 1073741824.0, QML_CAST(double, kp->chunk) / 1048576.0, kp->tpc,
            kp->free_chunks.size(), QML_CAST(double, kp->free_chunks.size() * kp->chunk) / 1073741824.0,
            QML_CAST(unsigned long long, g->bytes_per_token), QML_CAST(unsigned long long, kp->stride));
    *out = kp;
    return QML_OK;
}

//------------------------------------------------------------
//Func : zstream
//the pool's stream (created on first use, caller holds kp->mu)
//  in: kp — pool (CUDA)
// out: stream, NULL when it could not be made (then the legacy stream and a context-wide wait, as before)
//------------------------------------------------------------
static CUstream zstream(qml_kv_pool * kp)
{
    if (!kp->zs && cuStreamCreate(&kp->zs, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
        kp->zs = nullptr;
    return kp->zs;
}

//------------------------------------------------------------
//Func : zwait
//waits for the pool's own work (its stream; without one, the whole context)
//  in: kp — pool (CUDA)
// out: CUresult
//------------------------------------------------------------
static CUresult zwait(qml_kv_pool * kp)
{
    return kp->zs ? cuStreamSynchronize(kp->zs) : cuCtxSynchronize();
}

//------------------------------------------------------------
//Func : rw_access / ro_access
//  in: kp — pool
// out: the device access descriptor (read-write / read-only)
//------------------------------------------------------------
static CUmemAccessDesc rw_access(const qml_kv_pool * kp, bool rw)
{
    CUmemAccessDesc a;
    memset(&a, 0, sizeof a);
    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    a.location.id = kp->p.device;
    a.flags = rw ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_READ;
    return a;
}

//------------------------------------------------------------
//Func : access_set
//cuMemSetAccess of a range for the pool's device with d's flags, and the same for each GPU of kp->peers (qml_serve --gpus:
//the other GPUs' streams copy these rows: session restore, copy_out of a mirror)
//  in: kp; a, n — range; d — the device's descriptor
// out: the driver's result
//------------------------------------------------------------
static CUresult access_set(const qml_kv_pool * kp, CUdeviceptr a, size_t n, const CUmemAccessDesc & d)
{
    CUmemAccessDesc v[17];
    size_t k = 0;
    v[k++] = d;
    for (int32_t g : kp->peers)
        if (k < 17)
        {
            v[k] = d;
            v[k++].location.id = g;
        }
    return cuMemSetAccess(a, n, v, k);
}

//------------------------------------------------------------
//Func : unshare_locked
//copy-on-write of a slot's read-only prefix: every read-only chunk another holder still
//maps is replaced by a private copy (copied through the scratch range), a chunk the slot alone holds is made writable;
//afterwards the slot has no read-only rows. Caller holds kp->mu
//  in: kp — pool; s — slot
// out: QML_OK, QML_ERR_UNSUPPORTED (host pool), QML_ERR_NO_MEMORY (no free chunk), QML_ERR_IO
//------------------------------------------------------------
static qml_status_t unshare_locked(qml_kv_pool * kp, uint32_t s)
{
    slot_t & sl = kp->slots[s];
    if (!sl.ro_chunks)
        return QML_OK;
    if (!kp->cuda || !kp->scratch)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_UNSUPPORTED), "slot %u: write into a shared prefix (host pool)", s);
    const CUmemAccessDesc rw = rw_access(kp, true);
    const uint64_t base = kp->slot_base(s);
    // the rows were written by passes that already returned and by the pool's own stream
    CUresult r = zwait(kp);
    for (uint32_t i = 0; i < sl.ro_chunks && r == CUDA_SUCCESS; i++)
    {
        const uint32_t c = sl.chunks[i];
        const CUdeviceptr a = QML_CAST(CUdeviceptr, base + QML_CAST(uint64_t, i) * kp->chunk);
        if (kp->refs[c] == 1)
        {
            r = access_set(kp, a, kp->chunk, rw);
            continue;
        }
        if (kp->free_chunks.empty())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "copy-on-write of slot %u: kv pool exhausted", s);
        const uint32_t t = kp->free_chunks.back();
        r = cuMemMap(QML_CAST(CUdeviceptr, kp->scratch), kp->chunk, 0, kp->handles[t], 0);
        if (r == CUDA_SUCCESS)
            r = access_set(kp, QML_CAST(CUdeviceptr, kp->scratch), kp->chunk, rw);
        if (r == CUDA_SUCCESS)
            r = cuMemcpyDtoDAsync(QML_CAST(CUdeviceptr, kp->scratch), a, kp->chunk, zstream(kp));
        if (r == CUDA_SUCCESS)
            r = zwait(kp);
        cuMemUnmap(QML_CAST(CUdeviceptr, kp->scratch), kp->chunk);
        if (r == CUDA_SUCCESS)
            r = cuMemUnmap(a, kp->chunk);
        if (r == CUDA_SUCCESS)
            r = cuMemMap(a, kp->chunk, 0, kp->handles[t], 0);
        if (r == CUDA_SUCCESS)
            r = access_set(kp, a, kp->chunk, rw);
        if (r != CUDA_SUCCESS)
            break;
        kp->free_chunks.pop_back();
        kp->dirty[t] = 0;
        kp->refs[t] = 1;
        if (--kp->refs[c] == 0)
        {
            kp->dirty[c] = 1;
            kp->free_chunks.push_back(c);
        }
        sl.chunks[i] = t;
        kp->map_calls += 2;
        kp->unshared++;
    }
    if (r != CUDA_SUCCESS)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "copy-on-write of slot %u: %s", s, cu_err(r));
    sl.ro_chunks = 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : prefix_drop_locked
//a held prefix let go: its address range unmapped, its references returned (a chunk nobody maps any more goes back to the
//pool marked dirty: zeroed before the next holder reads it); caller holds kp->mu
//  in: kp — pool; i — index in kp->prefixes
// out: none
//------------------------------------------------------------
static void prefix_drop_locked(qml_kv_pool * kp, size_t i)
{
    prefix_t & p = kp->prefixes[i];
    if (p.va)
    {
        for (size_t k = 0; k < p.chunks.size(); k++)
            cuMemUnmap(QML_CAST(CUdeviceptr, p.va + k * kp->chunk), kp->chunk);
        cuMemAddressFree(QML_CAST(CUdeviceptr, p.va), p.va_bytes);
    }
    for (uint32_t c : p.chunks)
        if (--kp->refs[c] == 0)
        {
            kp->dirty[c] = 1;
            kp->free_chunks.push_back(c);
        }
    kp->prefixes.erase(kp->prefixes.begin() + QML_CAST(long, i));
}

//------------------------------------------------------------
//Func : release_locked
//zeroes the slot's mapped range (zero on reuse), unmaps it, returns its chunks; caller holds kp->mu
//  in: kp — pool
//  in: s — slot
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t release_locked(qml_kv_pool * kp, uint32_t s)
{
    slot_t & sl = kp->slots[s];
    if (sl.chunks.empty())
    {
        sl.owner = 0;
        sl.ro_chunks = 0;
        return QML_OK;
    }
    uint64_t base = kp->slot_base(s), bytes = sl.chunks.size() * kp->chunk;
    if (kp->cuda)
    {
        // zero on reuse: zero what this slot alone holds read-write; a chunk still mapped
        // by another slot is only unmapped; the last read-only holder marks it
        // dirty so the next reserve zeroes it before anyone can read it
        CUresult r = CUDA_SUCCESS;
        for (size_t i = 0; i < sl.chunks.size() && r == CUDA_SUCCESS; i++)
        {
            uint32_t c = sl.chunks[i];
            if (kp->refs[c] == 1 && i >= sl.ro_chunks)
            {
                r = cuMemsetD8Async(QML_CAST(CUdeviceptr, base + i * kp->chunk), 0, kp->chunk, zstream(kp));
                kp->zeroed += kp->chunk;
            }
        }
        if (r == CUDA_SUCCESS)
            r = zwait(kp);
        if (r != CUDA_SUCCESS)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "zero on release: %s", cu_err(r));
        for (size_t i = 0; i < sl.chunks.size(); i++)
            cuMemUnmap(QML_CAST(CUdeviceptr, base + i * kp->chunk), kp->chunk);
        for (size_t i = 0; i < sl.chunks.size(); i++)
        {
            uint32_t c = sl.chunks[i];
            if (--kp->refs[c] == 0)
            {
                kp->dirty[c] = i < sl.ro_chunks ? 1 : 0;
                kp->free_chunks.push_back(c);
            }
        }
    }
    else
    {
        // the same rules on host chunks: zero what this slot alone holds read-write (pages returned to the
        // kernel), unmap, the last read-only holder marks the chunk dirty
        bool ok = true;
        for (size_t i = 0; i < sl.chunks.size() && ok; i++)
        {
            uint32_t c = sl.chunks[i];
            if (kp->refs[c] == 1 && i >= sl.ro_chunks)
            {
                ok = host_zero(kp->fd, c, kp->chunk);
                kp->zeroed += kp->chunk;
            }
        }
        if (!ok || !host_unmap(base, bytes))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "zero on release (host): %s", strerror(errno));
        for (size_t i = 0; i < sl.chunks.size(); i++)
        {
            uint32_t c = sl.chunks[i];
            if (--kp->refs[c] == 0)
            {
                kp->dirty[c] = i < sl.ro_chunks ? 1 : 0;
                kp->free_chunks.push_back(c);
            }
        }
    }
    sl.chunks.clear();
    sl.ro_chunks = 0;
    sl.used = 0;
    sl.owner = 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : trim_locked
//returns a slot's mapped chunks from index keep on (zeroed first when the slot alone holds them, as on release);
//caller holds kp->mu. Chunks below ro_chunks (shared prefix) are kept
//  in: kp — pool; s — slot; keep — chunks kept
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t trim_locked(qml_kv_pool * kp, uint32_t s, size_t keep)
{
    slot_t & sl = kp->slots[s];
    keep = std::max<size_t>(keep, sl.ro_chunks);
    if (keep >= sl.chunks.size())
        return QML_OK;
    const uint64_t base = kp->slot_base(s);
    const size_t n = sl.chunks.size();
    if (kp->cuda)
    {
        // the memset and the synchronize also wait for any kernel still reading the range
        CUresult r = CUDA_SUCCESS;
        for (size_t i = keep; i < n && r == CUDA_SUCCESS; i++)
            if (kp->refs[sl.chunks[i]] == 1)
            {
                r = cuMemsetD8Async(QML_CAST(CUdeviceptr, base + i * kp->chunk), 0, kp->chunk, zstream(kp));
                kp->zeroed += kp->chunk;
            }
        if (r == CUDA_SUCCESS)
            r = zwait(kp);
        if (r != CUDA_SUCCESS)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "zero on trim: %s", cu_err(r));
        for (size_t i = keep; i < n; i++)
            cuMemUnmap(QML_CAST(CUdeviceptr, base + i * kp->chunk), kp->chunk);
    }
    else
    {
        bool ok = true;
        for (size_t i = keep; i < n && ok; i++)
            if (kp->refs[sl.chunks[i]] == 1)
            {
                ok = host_zero(kp->fd, sl.chunks[i], kp->chunk);
                kp->zeroed += kp->chunk;
            }
        if (!ok || !host_unmap(base + keep * kp->chunk, (n - keep) * kp->chunk))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "zero on trim (host): %s", strerror(errno));
    }
    for (size_t i = keep; i < n; i++)
    {
        const uint32_t c = sl.chunks[i];
        if (--kp->refs[c] == 0)
        {
            kp->dirty[c] = 0;
            kp->free_chunks.push_back(c);
        }
    }
    kp->reclaimed += n - keep;
    sl.chunks.resize(keep);
    return QML_OK;
}

//------------------------------------------------------------
//Func : reclaim_locked
//pool out of chunks: takes back the mapped chunks other slots hold past the tokens they use (a TAWT cut or a rewind
//left them), the largest surplus first, until want chunks are free; caller holds kp->mu
//  in: kp — pool; except — the slot asking; want — free chunks needed
// out: QML_OK (possibly fewer than want), QML_ERR_IO
//------------------------------------------------------------
static qml_status_t reclaim_locked(qml_kv_pool * kp, uint32_t except, size_t want)
{
    while (kp->free_chunks.size() < want)
    {
        uint32_t best = UINT32_MAX;
        size_t surplus = 0, keep_best = 0;
        for (uint32_t s = 0; s < kp->slots.size(); s++)
        {
            const slot_t & sl = kp->slots[s];
            if (s == except || !sl.owner)
                continue;
            const size_t keep = std::max<size_t>((QML_CAST(uint64_t, sl.used) * kp->stride + kp->chunk - 1) / kp->chunk, sl.ro_chunks);
            if (sl.chunks.size() > keep && sl.chunks.size() - keep > surplus)
            {
                surplus = sl.chunks.size() - keep;
                best = s;
                keep_best = keep;
            }
        }
        if (best == UINT32_MAX)
            return QML_OK;
        const size_t lack = want - kp->free_chunks.size();
        qml_status_t r = trim_locked(kp, best, std::max(keep_best, kp->slots[best].chunks.size() - std::min(lack, surplus)));
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_destroy
//releases every slot, frees the chunks and the reservation
//  in: kp — pool (NULL is a no-op)
// out: none
//------------------------------------------------------------
extern "C" void qml_kv_pool_destroy(qml_kv_pool_t * kp)
{
    if (kp)
        for (qml_kv_pool * m : kp->mirrors)
            qml_kv_pool_destroy(m);
    if (!kp)
        return;
    {
        std::lock_guard<std::mutex> g(kp->mu);
        for (uint32_t s = 0; s < kp->slots.size(); s++)
            release_locked(kp, s);
        while (!kp->prefixes.empty())
            prefix_drop_locked(kp, kp->prefixes.size() - 1);
    }
    if (kp->cuda)
    {
        if (kp->scratch)
            cuMemAddressFree(QML_CAST(CUdeviceptr, kp->scratch), kp->chunk);
        if (kp->zs)
            cuStreamDestroy(kp->zs);
        for (auto h : kp->handles)
            cuMemRelease(h);
        cuMemAddressFree(QML_CAST(CUdeviceptr, kp->va), kp->va_bytes);
    }
    else
    {
        munmap(QML_PTR_CAST(void *, kp->va), kp->va_bytes);
        if (kp->fd >= 0)
            close(kp->fd);
    }
    delete kp;
}

//------------------------------------------------------------
//Func : qml_kv_pool_bind
//gives a slot to a session
//  in: kp, slot
//  in: owner_hash — session identity hash (non-zero)
// out: QML_OK, QML_ERR_BUSY, QML_ERR_INVALID_ARG
//------------------------------------------------------------
static qml_status_t pool_bind(qml_kv_pool_t * kp, uint32_t slot, uint64_t owner_hash)
{
    if (!kp)
        return qml_error_set(QML_ERR_INVALID_ARG, "bind: no pool");
    std::lock_guard<std::mutex> g(kp->mu);
    if (slot >= kp->slots.size() || !owner_hash)
        return QML_ERR_INVALID_ARG;
    slot_t & sl = kp->slots[slot];
    if (sl.owner && sl.owner != owner_hash)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_BUSY), "slot %u bound to another owner", slot);
    sl.owner = owner_hash;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_release
//unbinds a slot and returns its memory (zeroed)
//  in: kp, slot
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_release(qml_kv_pool_t * kp, uint32_t slot)
{
    std::lock_guard<std::mutex> g(kp->mu);
    if (slot >= kp->slots.size())
        return QML_ERR_INVALID_ARG;
    return release_locked(kp, slot);
}

//------------------------------------------------------------
//Func : qml_kv_pool_set_used
//the tokens a slot still needs after its KV got shorter (TAWT cut, rewind): mapped chunks past them stay mapped
//(the session grows again) but another slot's reserve takes them back when the pool runs out
//  in: kp, slot; n_tokens — tokens in use
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
static qml_status_t pool_set_used(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens)
{
    std::lock_guard<std::mutex> g(kp->mu);
    if (slot >= kp->slots.size())
        return QML_ERR_INVALID_ARG;
    kp->slots[slot].used = n_tokens;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_reserve
//maps chunks until tokens [0, n_tokens) are backed; new chunks get one access call, foreign chunks are zeroed
//  in: kp, slot
//  in: n_tokens — tokens needed
//  in: early — qml_kv_pool_reserve_early: free chunks only, the used tokens kept
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_INVALID_ARG, QML_ERR_IO; QML_EMPTY (early, no free chunks)
//------------------------------------------------------------
static qml_status_t pool_reserve(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens, bool early = false)
{
    std::lock_guard<std::mutex> g(kp->mu);
    if (slot >= kp->slots.size() || !kp->slots[slot].owner)
        return qml_error_set(QML_ERR_INVALID_ARG, "reserve: slot %u not bound", slot);
    if (n_tokens > kp->p.max_tokens)
        return qml_error_set(QML_ERR_INVALID_ARG, "reserve: %u tokens > max %u", n_tokens, kp->p.max_tokens);
    slot_t & sl = kp->slots[slot];
    const uint32_t used0 = sl.used;
    if (!early)
        sl.used = std::max(sl.used, n_tokens);
    uint64_t need = (QML_CAST(uint64_t, n_tokens) * kp->stride + kp->chunk - 1) / kp->chunk;
    if (need <= sl.chunks.size())
        return QML_OK;
    if (early && kp->free_chunks.size() < need - sl.chunks.size())
        return QML_EMPTY;
    if (kp->free_chunks.size() < need - sl.chunks.size())
    {
        qml_status_t rr = reclaim_locked(kp, slot, (need - sl.chunks.size()));
        if (rr != QML_OK)
            return rr;
    }
    uint64_t base = kp->slot_base(slot);
    size_t first = sl.chunks.size();
    qml_status_t st = QML_OK;
    while (sl.chunks.size() < need)
    {
        if (kp->free_chunks.empty())
        {
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "kv pool exhausted: slot %u needs %llu chunks for %u tokens and has "
                               "%zu, no chunk is free (the pool has %zu chunks, %.1f MiB each, in all)", slot, QML_CAST(unsigned long long, need), n_tokens,
                               sl.chunks.size(), kp->dirty.size(), QML_CAST(double, kp->chunk) / 1048576.0);
            break;
        }
        uint32_t c = kp->free_chunks.back();
        uint64_t addr = base + sl.chunks.size() * kp->chunk;
        if (kp->cuda)
        {
            CUresult r = cuMemMap(QML_CAST(CUdeviceptr, addr), kp->chunk, 0, kp->handles[c], 0);
            if (r != CUDA_SUCCESS)
            {
                st = qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "cuMemMap: %s", cu_err(r));
                break;
            }
        }
        else if ((kp->dirty[c] || kp->p.zero_on_alloc) && !host_zero(kp->fd, c, kp->chunk))
        {
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "host chunk zero: %s", strerror(errno));
            break;
        }
        else if (!host_map(addr, kp->fd, c, kp->chunk, PROT_READ | PROT_WRITE))
        {
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "host chunk map: %s", strerror(errno));
            break;
        }
        else if (kp->dirty[c])
        {
            kp->dirty[c] = 0;
            kp->zeroed += kp->chunk;
        }
        kp->free_chunks.pop_back();
        kp->refs[c] = 1;
        sl.chunks.push_back(c);
        kp->map_calls++;
    }
    size_t added = sl.chunks.size() - first;
    if (added)
    {
        uint64_t a0 = base + first * kp->chunk, nb = added * kp->chunk;
        if (kp->cuda)
        {
            CUmemAccessDesc acc;
            memset(&acc, 0, sizeof acc);
            acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            acc.location.id = kp->p.device;
            acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            CUresult ar = access_set(kp, QML_CAST(CUdeviceptr, a0), nb, acc);   // one call for the new run
            bool zeroing = false;
            for (size_t i = first; i < sl.chunks.size() && ar == CUDA_SUCCESS; i++)
                if (kp->dirty[sl.chunks[i]] || kp->p.zero_on_alloc)
                {
                    ar = cuMemsetD8Async(QML_CAST(CUdeviceptr, base + i * kp->chunk), 0, kp->chunk, zstream(kp));
                    if (ar != CUDA_SUCCESS)
                        break;
                    kp->dirty[sl.chunks[i]] = 0;
                    kp->zeroed += kp->chunk;
                    zeroing = true;
                }
            // the memset does not order against ggml's non-blocking stream: without the wait it could
            // land after the K / V rows the next forward writes into the new chunk (seen on H200: decode
            // rows zeroed)
            if (zeroing)
                zwait(kp);
            if (ar != CUDA_SUCCESS)
            {
                // no memory behind the new chunks: the slot as before the call, so the request fails and no kernel writes there
                for (size_t i = first; i < sl.chunks.size(); i++)
                {
                    cuMemUnmap(QML_CAST(CUdeviceptr, base + i * kp->chunk), kp->chunk);
                    kp->refs[sl.chunks[i]] = 0;
                    kp->free_chunks.push_back(sl.chunks[i]);
                }
                sl.chunks.resize(first);
                sl.used = used0;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "kv pool: slot %u, no device memory for %zu chunks of %.1f MiB: %s",
                                     slot, added, QML_CAST(double, kp->chunk) / 1048576.0, cu_err(ar));
            }
        }
    }
    return st;
}

//------------------------------------------------------------
//Func : qml_kv_pool_check
//bound check of a batch
//  in: kp — pool
//  in: slots, n_kv, n — batch
// out: QML_OK, QML_ERR_INVALID_ARG naming the first bad slot
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_check(const qml_kv_pool_t * kp, const uint32_t * slots, const uint32_t * n_kv,
                                          uint32_t n)
{
    std::lock_guard<std::mutex> g(kp->mu);
    for (uint32_t i = 0; i < n; i++)
    {
        uint32_t s = slots[i];
        if (s >= kp->slots.size() || !kp->slots[s].owner)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_INVALID_ARG), "batch: slot %u not bound", s);
        if (n_kv[i] > kp->mapped_tokens(s))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_INVALID_ARG),
                                 "batch: slot %u n_kv %u > mapped %u", s, n_kv[i], kp->mapped_tokens(s));
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_base
//address of slot 0's span
//  in: kp
// out: address
//------------------------------------------------------------
extern "C" uint64_t qml_kv_pool_base(const qml_kv_pool_t * kp) { return kp->va; }
//------------------------------------------------------------
//Func : qml_kv_pool_span
//bytes between slot spans (ggml nb3)
//  in: kp
// out: bytes
//------------------------------------------------------------
extern "C" uint64_t qml_kv_pool_span(const qml_kv_pool_t * kp) { return kp->span; }
//------------------------------------------------------------
//Func : qml_kv_pool_k_offset
//offset of a layer's K row inside one token
//  in: kp, layer
// out: bytes
//------------------------------------------------------------
extern "C" uint64_t qml_kv_pool_k_offset(const qml_kv_pool_t * kp, uint32_t layer)
{
    return layer < kp->k_off.size() ? kp->k_off[layer] : layer * (kp->row_k + kp->row_v);
}
//------------------------------------------------------------
//Func : qml_kv_pool_v_offset
//offset of a layer's V row inside one token (MLA, v_in_k: V is the start of the K row)
//  in: kp, layer
// out: bytes
//------------------------------------------------------------
extern "C" uint64_t qml_kv_pool_v_offset(const qml_kv_pool_t * kp, uint32_t layer)
{
    return layer < kp->v_off.size() ? kp->v_off[layer] : layer * (kp->row_k + kp->row_v) + (kp->g.v_in_k ? 0 : kp->row_k);
}

//------------------------------------------------------------
//Func : qml_kv_pool_slot_info
//owner, base address and mapped extent of a slot
//  in: kp, slot
//  in: out (out) — info (zeroed for an invalid slot)
// out: none
//------------------------------------------------------------
extern "C" void qml_kv_pool_slot_info(const qml_kv_pool_t * kp, uint32_t slot, qml_kv_slot_info_t * out)
{
    std::lock_guard<std::mutex> g(kp->mu);
    memset(out, 0, sizeof *out);
    if (slot >= kp->slots.size())
        return;
    out->owner_hash = kp->slots[slot].owner;
    out->base = kp->slot_base(slot);
    out->mapped_tokens = kp->mapped_tokens(slot);
    out->n_chunks = QML_CAST(uint32_t, kp->slots[slot].chunks.size());
    out->ro_tokens = QML_CAST(uint32_t, QML_CAST(uint64_t, kp->slots[slot].ro_chunks) * kp->chunk / kp->stride);
}

//------------------------------------------------------------
//Func : share_host
//qml_kv_pool_share_prefix on a host pool (caller holds kp->mu, arguments checked): the prefix chunks of src
//become read-only there and are mapped read-only into dst; the rows of a final partial chunk are copied
//into a private chunk of dst
//  in: kp — pool; src_slot, dst_slot; k — whole chunks; r — rows of the partial chunk
//  in: out_shared (out) — rows shared without copy, NULL allowed
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t share_host(qml_kv_pool * kp, uint32_t src_slot, uint32_t dst_slot, uint32_t k, uint32_t r, uint32_t * out_shared)
{
    slot_t & src = kp->slots[src_slot];
    slot_t & dst = kp->slots[dst_slot];
    const uint64_t sb = kp->slot_base(src_slot), db = kp->slot_base(dst_slot);
    if (k > src.ro_chunks)
    {
        if (mprotect(QML_PTR_CAST(void *, sb + QML_CAST(uint64_t, src.ro_chunks) * kp->chunk), QML_CAST(uint64_t, k - src.ro_chunks) * kp->chunk, PROT_READ) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: freeze src: %s", strerror(errno));
        src.ro_chunks = k;
    }
    for (uint32_t i = 0; i < k; i++)
    {
        uint32_t c = src.chunks[i];
        if (!host_map(db + QML_CAST(uint64_t, i) * kp->chunk, kp->fd, c, kp->chunk, PROT_READ))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: map: %s", strerror(errno));
        kp->refs[c]++;
        dst.chunks.push_back(c);
        kp->map_calls++;
    }
    dst.ro_chunks = k;
    if (r)
    {
        uint32_t c = kp->free_chunks.back();
        uint64_t addr = db + QML_CAST(uint64_t, k) * kp->chunk;
        if ((kp->dirty[c] && !host_zero(kp->fd, c, kp->chunk)) || !host_map(addr, kp->fd, c, kp->chunk, PROT_READ | PROT_WRITE))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: tail chunk: %s", strerror(errno));
        if (kp->dirty[c])
        {
            kp->dirty[c] = 0;
            kp->zeroed += kp->chunk;
        }
        kp->free_chunks.pop_back();
        kp->refs[c] = 1;
        dst.chunks.push_back(c);
        kp->map_calls++;
        memcpy(QML_PTR_CAST(void *, addr), QML_PTR_CAST(const void *, sb + QML_CAST(uint64_t, k) * kp->chunk), QML_CAST(size_t, r) * kp->stride);
    }
    if (out_shared)
        *out_shared = k * kp->tpc;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_share_prefix
//read-only shared prefix: maps the whole prefix chunks of src read-only into dst (reference
//counted, both sides read-only) and copies the rows of a final partial chunk
//  in: kp — pool (QML_KV_CHUNK_TOKEN_ALIGNED; CUDA or host)
//  in: src_slot, dst_slot — bound slots; dst has no chunks
//  in: n_tokens — prefix rows
//  in: out_shared (out) — rows shared without copy, NULL allowed
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_share_prefix(qml_kv_pool_t * kp, uint32_t src_slot, uint32_t dst_slot,
                                                 uint32_t n_tokens, uint32_t * out_shared)
{
    std::lock_guard<std::mutex> g(kp->mu);
    if (!kp->tpc)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_UNSUPPORTED), "share: token-aligned chunks only");
    if (src_slot >= kp->slots.size() || dst_slot >= kp->slots.size() || src_slot == dst_slot)
        return qml_error_set(QML_ERR_INVALID_ARG, "share: slots %u -> %u", src_slot, dst_slot);
    slot_t & src = kp->slots[src_slot];
    slot_t & dst = kp->slots[dst_slot];
    if (!src.owner || !dst.owner || !dst.chunks.empty() || !n_tokens || n_tokens > kp->mapped_tokens(src_slot))
        return qml_error_set(QML_ERR_INVALID_ARG, "share: src %u (%u rows mapped) -> dst %u (%zu chunks), %u rows", src_slot,
                             kp->mapped_tokens(src_slot), dst_slot, dst.chunks.size(), n_tokens);
    const uint32_t k = n_tokens / kp->tpc, r = n_tokens % kp->tpc;
    if (r && kp->free_chunks.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "kv pool exhausted");
    if (!kp->cuda)
        return share_host(kp, src_slot, dst_slot, k, r, out_shared);
    CUmemAccessDesc ro;
    memset(&ro, 0, sizeof ro);
    ro.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ro.location.id = kp->p.device;
    ro.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
    const uint64_t sb = kp->slot_base(src_slot), db = kp->slot_base(dst_slot);
    CUresult cr = CUDA_SUCCESS;
    if (k > src.ro_chunks)
    {
        // the rows being frozen were written by passes that already returned (a forward and a restore wait for their
        // work) and by the pool's own stream
        cr = zwait(kp);
        if (cr == CUDA_SUCCESS)
            cr = access_set(kp, QML_CAST(CUdeviceptr, sb + QML_CAST(uint64_t, src.ro_chunks) * kp->chunk),
                                QML_CAST(uint64_t, k - src.ro_chunks) * kp->chunk, ro);
        if (cr != CUDA_SUCCESS)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: freeze src: %s", cu_err(cr));
        src.ro_chunks = k;
    }
    for (uint32_t i = 0; i < k; i++)
    {
        uint32_t c = src.chunks[i];
        cr = cuMemMap(QML_CAST(CUdeviceptr, db + QML_CAST(uint64_t, i) * kp->chunk), kp->chunk, 0, kp->handles[c], 0);
        if (cr != CUDA_SUCCESS)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: map: %s", cu_err(cr));
        kp->refs[c]++;
        dst.chunks.push_back(c);
        kp->map_calls++;
    }
    if (k)
    {
        cr = access_set(kp, QML_CAST(CUdeviceptr, db), QML_CAST(uint64_t, k) * kp->chunk, ro);
        if (cr != CUDA_SUCCESS)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: access: %s", cu_err(cr));
    }
    dst.ro_chunks = k;
    if (r)
    {
        // the rows of the last partial chunk are copied into a private chunk of dst
        uint32_t c = kp->free_chunks.back();
        uint64_t addr = db + QML_CAST(uint64_t, k) * kp->chunk;
        cr = cuMemMap(QML_CAST(CUdeviceptr, addr), kp->chunk, 0, kp->handles[c], 0);
        if (cr == CUDA_SUCCESS)
        {
            CUmemAccessDesc rw = ro;
            rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            cr = access_set(kp, QML_CAST(CUdeviceptr, addr), kp->chunk, rw);
        }
        if (cr != CUDA_SUCCESS)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: tail chunk: %s", cu_err(cr));
        kp->free_chunks.pop_back();
        kp->refs[c] = 1;
        dst.chunks.push_back(c);
        kp->map_calls++;
        if (kp->dirty[c])
        {
            cuMemsetD8Async(QML_CAST(CUdeviceptr, addr), 0, kp->chunk, zstream(kp));
            kp->dirty[c] = 0;
            kp->zeroed += kp->chunk;
        }
        cr = cuMemcpyDtoDAsync(QML_CAST(CUdeviceptr, addr), QML_CAST(CUdeviceptr, sb + QML_CAST(uint64_t, k) * kp->chunk), QML_CAST(size_t, r) * kp->stride, zstream(kp));
        if (cr == CUDA_SUCCESS)
            cr = zwait(kp);
        if (cr != CUDA_SUCCESS)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "share: tail copy: %s", cu_err(cr));
    }
    if (out_shared)
        *out_shared = k * kp->tpc;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_hold
//  in: kp; key; src_slot; n_tokens
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_prefix_hold(qml_kv_pool_t * kp, uint64_t key, uint32_t src_slot, uint32_t n_tokens)
{
    std::lock_guard<std::mutex> g(kp->mu);
    if (!kp->cuda || !kp->tpc || !kp->scratch)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_UNSUPPORTED), "prefix hold: CUDA token-aligned pool only");
    for (prefix_t & p : kp->prefixes)
        if (p.key == key)
        {
            p.last_use = ++kp->prefix_clock;
            return QML_OK;
        }
    if (src_slot >= kp->slots.size() || !kp->slots[src_slot].owner || !n_tokens || n_tokens > kp->mapped_tokens(src_slot))
        return qml_error_set(QML_ERR_INVALID_ARG, "prefix hold: slot %u, %u rows", src_slot, n_tokens);
    slot_t & src = kp->slots[src_slot];
    const uint32_t k = n_tokens / kp->tpc, r = n_tokens % kp->tpc;
    if (r && kp->free_chunks.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "prefix hold: kv pool exhausted");
    const CUmemAccessDesc ro = rw_access(kp, false), rw = rw_access(kp, true);
    const uint64_t sb = kp->slot_base(src_slot);
    CUresult cr = zwait(kp);
    // the slot's whole chunks of the prefix become read-only (its later rows stay writable)
    if (cr == CUDA_SUCCESS && k > src.ro_chunks)
    {
        cr = access_set(kp, QML_CAST(CUdeviceptr, sb + QML_CAST(uint64_t, src.ro_chunks) * kp->chunk), QML_CAST(uint64_t, k - src.ro_chunks) * kp->chunk, ro);
        if (cr == CUDA_SUCCESS)
            src.ro_chunks = k;
    }
    prefix_t p;
    p.key = key, p.n_tokens = n_tokens, p.tail_rows = r, p.last_use = ++kp->prefix_clock;
    p.va_bytes = QML_CAST(uint64_t, k + (r ? 1 : 0)) * kp->chunk;
    if (cr == CUDA_SUCCESS)
    {
        CUdeviceptr va = 0;                                  // its own type: unsigned long long, p.va is a uint64_t
        cr = cuMemAddressReserve(&va, p.va_bytes, kp->gran, 0, 0);
        if (cr == CUDA_SUCCESS)
            p.va = va;
    }
    for (uint32_t i = 0; i < k && cr == CUDA_SUCCESS; i++)
    {
        const uint32_t c = src.chunks[i];
        cr = cuMemMap(QML_CAST(CUdeviceptr, p.va + QML_CAST(uint64_t, i) * kp->chunk), kp->chunk, 0, kp->handles[c], 0);
        if (cr == CUDA_SUCCESS)
        {
            kp->refs[c]++;
            p.chunks.push_back(c);
            kp->map_calls++;
        }
    }
    if (cr == CUDA_SUCCESS && k)
        cr = access_set(kp, QML_CAST(CUdeviceptr, p.va), QML_CAST(uint64_t, k) * kp->chunk, ro);
    if (cr == CUDA_SUCCESS && r)
    {
        // the rows past the last whole chunk: a private chunk of the prefix (the slot keeps writing its own)
        const uint32_t t = kp->free_chunks.back();
        const CUdeviceptr a = QML_CAST(CUdeviceptr, p.va + QML_CAST(uint64_t, k) * kp->chunk);
        cr = cuMemMap(a, kp->chunk, 0, kp->handles[t], 0);
        if (cr == CUDA_SUCCESS)
        {
            kp->free_chunks.pop_back();
            kp->refs[t] = 1;
            p.chunks.push_back(t);
            kp->map_calls++;
            cr = access_set(kp, a, kp->chunk, rw);
        }
        if (cr == CUDA_SUCCESS && kp->dirty[t])
        {
            cr = cuMemsetD8Async(a, 0, kp->chunk, zstream(kp));
            kp->dirty[t] = 0;
            kp->zeroed += kp->chunk;
        }
        if (cr == CUDA_SUCCESS)
            cr = cuMemcpyDtoDAsync(a, QML_CAST(CUdeviceptr, sb + QML_CAST(uint64_t, k) * kp->chunk), QML_CAST(size_t, r) * kp->stride, zstream(kp));
        if (cr == CUDA_SUCCESS)
            cr = zwait(kp);
    }
    if (cr != CUDA_SUCCESS)
    {
        if (p.va)
            kp->prefixes.push_back(p), prefix_drop_locked(kp, kp->prefixes.size() - 1);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "prefix hold: %s", cu_err(cr));
    }
    kp->prefixes.push_back(p);
    // a few prefixes held (each pins its chunks): the least recently used one goes
    while (kp->prefixes.size() > 8)
    {
        size_t lru = 0;
        for (size_t i = 1; i < kp->prefixes.size(); i++)
            if (kp->prefixes[i].last_use < kp->prefixes[lru].last_use)
                lru = i;
        prefix_drop_locked(kp, lru);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_map
//  in: kp; key; dst_slot; out_rows (out)
// out: QML_OK, QML_ERR_NOT_FOUND (not held), QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_prefix_map(qml_kv_pool_t * kp, uint64_t key, uint32_t dst_slot, uint32_t * out_rows)
{
    std::lock_guard<std::mutex> g(kp->mu);
    prefix_t * p = nullptr;
    for (prefix_t & q : kp->prefixes)
        if (q.key == key)
            p = &q;
    if (!p)
        return QML_ERR_NOT_FOUND;
    if (dst_slot >= kp->slots.size() || !kp->slots[dst_slot].owner || !kp->slots[dst_slot].chunks.empty())
        return qml_error_set(QML_ERR_INVALID_ARG, "prefix map: slot %u is not bound and empty", dst_slot);
    slot_t & dst = kp->slots[dst_slot];
    const uint32_t k = QML_CAST(uint32_t, p->chunks.size()) - (p->tail_rows ? 1 : 0);
    if (p->tail_rows && kp->free_chunks.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_NO_MEMORY), "prefix map: kv pool exhausted");
    const CUmemAccessDesc ro = rw_access(kp, false), rw = rw_access(kp, true);
    const uint64_t db = kp->slot_base(dst_slot);
    CUresult cr = CUDA_SUCCESS;
    for (uint32_t i = 0; i < k && cr == CUDA_SUCCESS; i++)
    {
        const uint32_t c = p->chunks[i];
        cr = cuMemMap(QML_CAST(CUdeviceptr, db + QML_CAST(uint64_t, i) * kp->chunk), kp->chunk, 0, kp->handles[c], 0);
        if (cr == CUDA_SUCCESS)
        {
            kp->refs[c]++;
            dst.chunks.push_back(c);
            kp->map_calls++;
        }
    }
    if (cr == CUDA_SUCCESS && k)
        cr = access_set(kp, QML_CAST(CUdeviceptr, db), QML_CAST(uint64_t, k) * kp->chunk, ro);
    if (cr == CUDA_SUCCESS)
        dst.ro_chunks = k;
    if (cr == CUDA_SUCCESS && p->tail_rows)
    {
        // the tail rows into a private chunk of the slot (it writes the rows after them)
        const uint32_t t = kp->free_chunks.back();
        const CUdeviceptr a = QML_CAST(CUdeviceptr, db + QML_CAST(uint64_t, k) * kp->chunk);
        cr = cuMemMap(a, kp->chunk, 0, kp->handles[t], 0);
        if (cr == CUDA_SUCCESS)
        {
            kp->free_chunks.pop_back();
            kp->refs[t] = 1;
            dst.chunks.push_back(t);
            kp->map_calls++;
            cr = access_set(kp, a, kp->chunk, rw);
        }
        if (cr == CUDA_SUCCESS && kp->dirty[t])
        {
            cr = cuMemsetD8Async(a, 0, kp->chunk, zstream(kp));
            kp->dirty[t] = 0;
            kp->zeroed += kp->chunk;
        }
        if (cr == CUDA_SUCCESS)
            cr = cuMemcpyDtoDAsync(a, QML_CAST(CUdeviceptr, p->va + QML_CAST(uint64_t, k) * kp->chunk), QML_CAST(size_t, p->tail_rows) * kp->stride, zstream(kp));
        if (cr == CUDA_SUCCESS)
            cr = zwait(kp);
    }
    if (cr != CUDA_SUCCESS)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "prefix map into slot %u: %s", dst_slot, cu_err(cr));
    dst.used = std::max(dst.used, p->n_tokens);
    p->last_use = ++kp->prefix_clock;
    kp->prefix_maps++;
    if (out_rows)
        *out_rows = p->n_tokens;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_drop
//  in: kp; key
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
static qml_status_t pool_prefix_drop(qml_kv_pool_t * kp, uint64_t key)
{
    std::lock_guard<std::mutex> g(kp->mu);
    for (size_t i = 0; i < kp->prefixes.size(); i++)
        if (kp->prefixes[i].key == key)
        {
            prefix_drop_locked(kp, i);
            return QML_OK;
        }
    return QML_ERR_NOT_FOUND;
}

//------------------------------------------------------------
//Func : qml_kv_pool_unshare
//  in: kp; slot
// out: see unshare_locked
//------------------------------------------------------------
static qml_status_t pool_unshare(qml_kv_pool_t * kp, uint32_t slot)
{
    std::lock_guard<std::mutex> g(kp->mu);
    if (slot >= kp->slots.size())
        return QML_ERR_INVALID_ARG;
    return unshare_locked(kp, slot);
}

//------------------------------------------------------------
//Func : copy_range
//one contiguous copy between a slot's token range and a host buffer
//  in: kp, slot, pos0, n
//  in: host — host buffer
//  in: stream — cudaStream_t or NULL (then synchronous)
//  in: out_dir — true: pool to host
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t copy_range(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n, void * host,
                               void * stream, bool out_dir)
{
    uint64_t dev = 0, bytes = 0;
    {
        std::lock_guard<std::mutex> g(kp->mu);
        if (slot >= kp->slots.size() || QML_CAST(uint64_t, pos0) + n > kp->mapped_tokens(slot))
            return qml_error_set(QML_ERR_INVALID_ARG, "copy: [%u, %u) outside mapped range of slot %u", pos0, pos0 + n, slot);
        uint64_t ro = QML_CAST(uint64_t, kp->slots[slot].ro_chunks) * kp->chunk / kp->stride;
        qml_status_t us = !out_dir && pos0 < ro ? unshare_locked(kp, slot) : QML_OK;   // copy-on-write of a shared prefix
        if (us != QML_OK)
            return us;
        dev = kp->slot_base(slot) + QML_CAST(uint64_t, pos0) * kp->stride;
        bytes = QML_CAST(uint64_t, n) * kp->stride;
    }
    if (!kp->cuda)
    {
        if (out_dir) memcpy(host, QML_PTR_CAST(void *, dev), bytes);
        else         memcpy(QML_PTR_CAST(void *, dev), host, bytes);
        return QML_OK;
    }
    cudaError_t e = out_dir
        ? cudaMemcpyAsync(host, QML_PTR_CAST(void *, dev), bytes, cudaMemcpyDeviceToHost, QML_PTR_CAST(cudaStream_t, stream))
        : cudaMemcpyAsync(QML_PTR_CAST(void *, dev), host, bytes, cudaMemcpyHostToDevice, QML_PTR_CAST(cudaStream_t, stream));
    if (e == cudaSuccess && !stream)
        e = cudaStreamSynchronize(nullptr);
    return e == cudaSuccess ? QML_OK
                            : qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "kv copy: %s", cudaGetErrorString(e));
}

//------------------------------------------------------------
//Func : qml_kv_pool_copy_slot
//  in: kp; src, dst; n
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_copy_slot(qml_kv_pool_t * kp, uint32_t src, uint32_t dst, uint32_t n)
{
    if (!n)
        return QML_OK;
    qml_status_t st = pool_reserve(kp, dst, n);
    if (st != QML_OK)
        return st;
    uint64_t from = 0, to = 0, bytes = 0;
    {
        std::lock_guard<std::mutex> g(kp->mu);
        if (src >= kp->slots.size() || dst >= kp->slots.size() || src == dst || n > kp->mapped_tokens(src))
            return qml_error_set(QML_ERR_INVALID_ARG, "copy_slot: %u rows of slot %u into slot %u", n, src, dst);
        qml_status_t us = kp->slots[dst].ro_chunks ? unshare_locked(kp, dst) : QML_OK;   // copy-on-write of a shared prefix
        if (us != QML_OK)
            return us;
        from = kp->slot_base(src);
        to = kp->slot_base(dst);
        bytes = QML_CAST(uint64_t, n) * kp->stride;
    }
    if (!kp->cuda)
    {
        memcpy(QML_PTR_CAST(void *, to), QML_PTR_CAST(const void *, from), bytes);
        return QML_OK;
    }
    const cudaError_t e = cudaMemcpy(QML_PTR_CAST(void *, to), QML_PTR_CAST(const void *, from), bytes, cudaMemcpyDeviceToDevice);
    return e == cudaSuccess ? QML_OK
                            : qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "kv copy_slot: %s", cudaGetErrorString(e));
}

//------------------------------------------------------------
//Func : qml_kv_pool_move_rows
//moves token rows down inside a slot on the device
//  in: kp — pool; slot — span; from, to, n — rows; stream — cudaStream_t or NULL
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_move_rows(qml_kv_pool_t * kp, uint32_t slot, uint32_t from, uint32_t to, uint32_t n, void * stream)
{
    if (!n || from == to)
        return QML_OK;
    uint64_t base = 0;
    {
        std::lock_guard<std::mutex> g(kp->mu);
        if (slot >= kp->slots.size() || to > from || QML_CAST(uint64_t, from) + n > kp->mapped_tokens(slot))
            return qml_error_set(QML_ERR_INVALID_ARG, "move_rows: [%u, %u) -> %u in slot %u (mapped %llu)", from, from + n, to,
                                 slot, QML_CAST(unsigned long long, kp->mapped_tokens(slot)));
        const uint64_t ro = QML_CAST(uint64_t, kp->slots[slot].ro_chunks) * kp->chunk / kp->stride;
        qml_status_t us = to < ro ? unshare_locked(kp, slot) : QML_OK;   // copy-on-write of a shared prefix
        if (us != QML_OK)
            return us;
        base = kp->slot_base(slot);
    }
    // pieces of at most (from - to) rows, front first: a piece never overwrites rows not yet read
    const uint32_t piece = from - to;
    for (uint32_t done = 0; done < n;)
    {
        const uint32_t k = std::min(piece, n - done);
        void * dst = QML_PTR_CAST(void *, base + QML_CAST(uint64_t, to + done) * kp->stride);
        const void * src = QML_PTR_CAST(const void *, base + QML_CAST(uint64_t, from + done) * kp->stride);
        const uint64_t bytes = QML_CAST(uint64_t, k) * kp->stride;
        if (!kp->cuda)
            memcpy(dst, src, bytes);
        else
        {
            cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, QML_PTR_CAST(cudaStream_t, stream));
            if (e != cudaSuccess)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "move_rows: %s", cudaGetErrorString(e));
        }
        done += k;
    }
    if (kp->cuda && !stream && cudaStreamSynchronize(nullptr) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "move_rows: synchronize");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_dev_rows
//  in: kp, slot, pos0, n, write; out (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_dev_rows(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n, int write, void ** out)
{
    if (kp && !kp->mirrors.empty())                              // a token's rows on more than one GPU: no one address
        return qml_error_set(QML_ERR_UNSUPPORTED, "kv_pool: device rows of a pool split over GPUs");
    std::lock_guard<std::mutex> g(kp->mu);
    if (slot >= kp->slots.size() || QML_CAST(uint64_t, pos0) + n > kp->mapped_tokens(slot))
        return qml_error_set(QML_ERR_INVALID_ARG, "rows: [%u, %u) outside mapped range of slot %u", pos0, pos0 + n, slot);
    const uint64_t ro = QML_CAST(uint64_t, kp->slots[slot].ro_chunks) * kp->chunk / kp->stride;
    qml_status_t us = write && pos0 < ro ? unshare_locked(kp, slot) : QML_OK;   // copy-on-write of a shared prefix
    if (us != QML_OK)
        return us;
    *out = QML_PTR_CAST(void *, kp->slot_base(slot) + QML_CAST(uint64_t, pos0) * kp->stride);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_write_bytes
//host bytes into a slot's span at a byte offset (streaming restore)
//  in: kp — pool; slot; byte_off; src, bytes — source; stream — cudaStream_t or NULL
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_write_bytes(qml_kv_pool_t * kp, uint32_t slot, uint64_t byte_off, const void * src,
                                                uint64_t bytes, void * stream)
{
    uint64_t dev = 0;
    {
        std::lock_guard<std::mutex> g(kp->mu);
        if (slot >= kp->slots.size() || byte_off + bytes > kp->slots[slot].chunks.size() * kp->chunk)
            return qml_error_set(QML_ERR_INVALID_ARG, "write: [%llu, +%llu) outside slot %u", QML_CAST(unsigned long long, byte_off),
                                 QML_CAST(unsigned long long, bytes), slot);
        qml_status_t us = byte_off < QML_CAST(uint64_t, kp->slots[slot].ro_chunks) * kp->chunk ? unshare_locked(kp, slot) : QML_OK;
        if (us != QML_OK)                                           // copy-on-write of a shared prefix
            return us;
        dev = kp->slot_base(slot) + byte_off;
    }
    if (!kp->cuda)
    {
        memcpy(QML_PTR_CAST(void *, dev), src, bytes);
        return QML_OK;
    }
    cudaError_t e = cudaMemcpyAsync(QML_PTR_CAST(void *, dev), src, bytes, cudaMemcpyHostToDevice, QML_PTR_CAST(cudaStream_t, stream));
    if (e == cudaSuccess && !stream)
        e = cudaStreamSynchronize(nullptr);
    return e == cudaSuccess ? QML_OK
                            : qml_error_set(QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_IO), "kv write: %s", cudaGetErrorString(e));
}

//------------------------------------------------------------
//Func : qml_kv_pool_copy_out
//tokens [pos0, pos0+n) of a slot to host
//  in: kp, slot, pos0, n
//  in: host_dst — destination
//  in: stream — cudaStream_t or NULL
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_copy_out(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n,
                                             void * host_dst, void * stream)
{
    return copy_range(kp, slot, pos0, n, host_dst, stream, true);
}

//------------------------------------------------------------
//Func : qml_kv_pool_copy_in
//host to tokens [pos0, pos0+n) of a slot
//  in: kp, slot, pos0, n
//  in: host_src — source
//  in: stream — cudaStream_t or NULL
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t pool_copy_in(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n,
                                            const void * host_src, void * stream)
{
    return copy_range(kp, slot, pos0, n, QML_CONST_CAST(void *, host_src), stream, false);
}

//------------------------------------------------------------
//Func : qml_kv_pool_stats
//pool counters
//  in: kp
//  in: out (out) — stats
// out: none
//------------------------------------------------------------
extern "C" void qml_kv_pool_stats(const qml_kv_pool_t * kp, qml_kv_pool_stats_t * out)
{
    std::lock_guard<std::mutex> g(kp->mu);
    memset(out, 0, sizeof *out);
    out->granularity = kp->gran;
    out->chunk_bytes = kp->chunk;
    out->span_bytes = kp->span;
    out->bytes_per_token = kp->g.bytes_per_token;
    out->chunks_total = QML_CAST(uint32_t, kp->dirty.size());
    out->chunks_free = QML_CAST(uint32_t, kp->free_chunks.size());
    for (auto & s : kp->slots)
        out->slots_bound += s.owner != 0;
    out->n_slots = QML_CAST(uint32_t, kp->slots.size());
    out->token_stride = kp->stride;
    out->tokens_per_chunk = kp->tpc;
    for (uint16_t r : kp->refs)
        out->chunks_shared += r > 1;
    out->map_calls = kp->map_calls;
    out->zeroed_bytes = kp->zeroed;
    out->chunks_reclaimed = kp->reclaimed;
    out->prefixes_held = QML_CAST(uint32_t, kp->prefixes.size());
    out->prefix_maps = kp->prefix_maps;
    out->chunks_unshared = kp->unshared;
}

//------------------------------------------------------------
//Func : mirrors_run
//runs fn on each mirror pool (qml_serve --gpus) with its device current, then the device before back
//  in: kp; fn — the operation on one pool
// out: QML_OK, or the first failure
//------------------------------------------------------------
template <typename F> qml_status_t mirrors_run(qml_kv_pool * kp, F fn)
{
    if (kp->mirrors.empty())
        return QML_OK;
    int cur = 0;
    cudaGetDevice(&cur);
    qml_status_t r = QML_OK;
    for (qml_kv_pool * m : kp->mirrors)
    {
        cudaSetDevice(m->p.device);
        if ((r = fn(m)) != QML_OK)
            break;
    }
    cudaSetDevice(cur);
    return r;
}

//------------------------------------------------------------
//Func : qml_kv_pool_bind
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_bind(qml_kv_pool_t * kp, uint32_t slot, uint64_t owner_hash)
{
    const qml_status_t r = pool_bind(kp, slot, owner_hash);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_bind(m, slot, owner_hash); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_release
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_release(qml_kv_pool_t * kp, uint32_t slot)
{
    const qml_status_t r = pool_release(kp, slot);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_release(m, slot); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_set_used
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_set_used(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens)
{
    const qml_status_t r = pool_set_used(kp, slot, n_tokens);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_set_used(m, slot, n_tokens); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_reserve
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_reserve(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens)
{
    const qml_status_t r = pool_reserve(kp, slot, n_tokens);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_reserve(m, slot, n_tokens); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_reserve_early
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_reserve_early(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens)
{
    const qml_status_t r = pool_reserve(kp, slot, n_tokens, true);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_reserve(m, slot, n_tokens, true); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_share_prefix
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_share_prefix(qml_kv_pool_t * kp, uint32_t src_slot, uint32_t dst_slot, uint32_t n_tokens, uint32_t * out_shared)
{
    const qml_status_t r = pool_share_prefix(kp, src_slot, dst_slot, n_tokens, out_shared);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_share_prefix(m, src_slot, dst_slot, n_tokens, out_shared); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_hold
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_prefix_hold(qml_kv_pool_t * kp, uint64_t key, uint32_t src_slot, uint32_t n_tokens)
{
    const qml_status_t r = pool_prefix_hold(kp, key, src_slot, n_tokens);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_prefix_hold(m, key, src_slot, n_tokens); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_map
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_prefix_map(qml_kv_pool_t * kp, uint64_t key, uint32_t dst_slot, uint32_t * out_rows)
{
    const qml_status_t r = pool_prefix_map(kp, key, dst_slot, out_rows);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_prefix_map(m, key, dst_slot, out_rows); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_drop
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_prefix_drop(qml_kv_pool_t * kp, uint64_t key)
{
    const qml_status_t r = pool_prefix_drop(kp, key);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_prefix_drop(m, key); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_unshare
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_unshare(qml_kv_pool_t * kp, uint32_t slot)
{
    const qml_status_t r = pool_unshare(kp, slot);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_unshare(m, slot); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_copy_slot
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_copy_slot(qml_kv_pool_t * kp, uint32_t src, uint32_t dst, uint32_t n)
{
    const qml_status_t r = pool_copy_slot(kp, src, dst, n);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_copy_slot(m, src, dst, n); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_move_rows
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_move_rows(qml_kv_pool_t * kp, uint32_t slot, uint32_t from, uint32_t to, uint32_t n, void * stream)
{
    const qml_status_t r = pool_move_rows(kp, slot, from, to, n, stream);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_move_rows(m, slot, from, to, n, nullptr); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_write_bytes
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_write_bytes(qml_kv_pool_t * kp, uint32_t slot, uint64_t byte_off, const void * src, uint64_t bytes, void * stream)
{
    if (kp && kp->parts)
        return qml_error_set(QML_ERR_INVALID_ARG, "kv_pool: row copies of a pool split by width (qml_kv_pool_add_part)");
    const qml_status_t r = pool_write_bytes(kp, slot, byte_off, src, bytes, stream);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_write_bytes(m, slot, byte_off, src, bytes, nullptr); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_copy_in
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_copy_in(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n, const void * host_src, void * stream)
{
    if (kp && kp->parts)
        return qml_error_set(QML_ERR_INVALID_ARG, "kv_pool: row copies of a pool split by width (qml_kv_pool_add_part)");
    const qml_status_t r = pool_copy_in(kp, slot, pos0, n, host_src, stream);
    return r != QML_OK || !kp ? r : mirrors_run(kp, [&](qml_kv_pool * m) { return pool_copy_in(m, slot, pos0, n, host_src, nullptr); });
}

//------------------------------------------------------------
//Func : qml_kv_pool_copy_out
//(the header's description) on the pool, then on each mirror pool (qml_serve --gpus; their copies synchronous)
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_copy_out(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n, void * host_dst, void * stream)
{
    if (kp && kp->parts)
        return qml_error_set(QML_ERR_INVALID_ARG, "kv_pool: row copies of a pool split by width (qml_kv_pool_add_part)");
    qml_status_t r = pool_copy_out(kp, slot, pos0, n, host_dst, stream);
    if (r != QML_OK || !kp || kp->mirrors.empty())
        return r;
    // each mirror's own bytes [lo, hi) of every token row over the main pool's copy
    if (stream && cudaStreamSynchronize(QML_PTR_CAST(cudaStream_t, stream)) != cudaSuccess)
        return QML_ERR_IO;
    for (size_t i = 0; i < kp->mirrors.size(); i++)
    {
        qml_kv_pool * m = kp->mirrors[i];
        const uint64_t lo = kp->mirror_lo[i], w = kp->mirror_hi[i] - lo;
        const void * src = QML_PTR_CAST(const void *, m->slot_base(slot) + QML_CAST(uint64_t, pos0) * m->stride + lo);
        if (w && cudaMemcpy2D(QML_PTR_CAST(uint8_t *, host_dst) + lo, m->stride, src, m->stride, w, n, cudaMemcpyDeviceToHost) != cudaSuccess)
            return QML_ERR_IO;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_add_device
//a mirror pool on another GPU (qml_serve --gpus): the same geometry and parameters, every later slot operation kept in step;
//that GPU's layers own bytes [byte_lo, byte_hi) of a token row (qml_kv_pool_copy_out takes them from there). Call before
//any slot is bound
//  in: kp; device; byte_lo, byte_hi
// out: QML_OK, or the creation's failure
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_add_device(qml_kv_pool_t * kp, int32_t device, uint64_t byte_lo, uint64_t byte_hi)
{
    if (!kp || device < 0 || !kp->cuda || byte_lo > byte_hi || byte_hi > kp->stride)
        return QML_ERR_INVALID_ARG;
    int cur = 0;
    cudaGetDevice(&cur);
    qml_kv_pool_params_t p = kp->p;
    p.device = device;
    qml_kv_pool_t * m = nullptr;
    const qml_status_t r = qml_kv_pool_create(&kp->g, &p, &m);
    cudaSetDevice(cur);
    if (r != QML_OK)
        return r;
    kp->mirrors.push_back(m), kp->mirror_lo.push_back(byte_lo), kp->mirror_hi.push_back(byte_hi);
    // every pool of the group readable from every GPU of it (its chunks are mapped later, as slots grow)
    for (qml_kv_pool * o : kp->mirrors)
        if (o != m)
            o->peers.push_back(device), m->peers.push_back(o->p.device);
    kp->peers.push_back(device), m->peers.push_back(kp->p.device);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_add_part
//a pool on another GPU with rows of its own width (qml_serve --gpus: that GPU's layers' bytes of a token alone), every later slot
//operation run on it too as on a mirror (qml_kv_pool_add_device); the budget scaled by the widths. Only for a geometry of plain
//rows (n_layer 0: the sliding-window ring); the row copies between host and pool are refused from then on. Call before any slot
//is bound
//  in: kp; device; bytes_per_token — the rows' width on that GPU
// out: QML_OK, QML_ERR_INVALID_ARG, or the creation's failure
//------------------------------------------------------------
extern "C" qml_status_t qml_kv_pool_add_part(qml_kv_pool_t * kp, int32_t device, uint64_t bytes_per_token)
{
    if (!kp || device < 0 || !kp->cuda || kp->g.n_layer || !bytes_per_token || !kp->g.bytes_per_token)
        return QML_ERR_INVALID_ARG;
    int cur = 0;
    cudaGetDevice(&cur);
    qml_qkvf_geometry_t g = kp->g;
    g.bytes_per_token = bytes_per_token;
    qml_kv_pool_params_t p = kp->p;
    p.device = device;
    p.budget_bytes = (p.budget_bytes * bytes_per_token + kp->g.bytes_per_token - 1) / kp->g.bytes_per_token;
    qml_kv_pool_t * m = nullptr;
    const qml_status_t r = qml_kv_pool_create(&g, &p, &m);
    cudaSetDevice(cur);
    if (r != QML_OK)
        return r;
    kp->mirrors.push_back(m), kp->mirror_lo.push_back(0), kp->mirror_hi.push_back(0);
    kp->parts = true;
    for (qml_kv_pool * o : kp->mirrors)
        if (o != m)
            o->peers.push_back(device), m->peers.push_back(o->p.device);
    kp->peers.push_back(device), m->peers.push_back(kp->p.device);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_pool_on_device
//the pool of a GPU: the pool itself on its own device, a mirror on another (qml_kv_pool_add_device)
//  in: kp; device
// out: the pool, or NULL (none on that device)
//------------------------------------------------------------
extern "C" qml_kv_pool_t * qml_kv_pool_on_device(const qml_kv_pool_t * kp, int32_t device)
{
    if (!kp)
        return nullptr;
    if (kp->p.device == device)
        return const_cast<qml_kv_pool_t *>(kp);
    for (qml_kv_pool * m : kp->mirrors)
        if (m->p.device == device)
            return m;
    return nullptr;
}
