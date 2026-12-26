// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_model_load.cpp — layer-wise load plan and the parallel
// weight loader (file -> pinned staging ring -> async copy to destination).

#include "model/qml_model_load.h"
#include "model/backend/qml_backend.h"
#include "common/qml_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
const uint64_t k_align = 4096;   // O_DIRECT offset / length / buffer alignment
const uint64_t k_merge_gap = 4096;

//------------------------------------------------------------
//Func : now_us
//monotonic clock
//  in: (none)
// out: microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

//------------------------------------------------------------
// plan
//------------------------------------------------------------
//------------------------------------------------------------
//Func : qml_load_plan_build
//groups tensors into (layer, device) units, sorts them by file offset, merges neighbours into ranges
//  in: m — opened model
//  in: layer_device — device per layer, NULL = all on device 0
//  in: out (out) — plan
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
extern "C" qml_status_t qml_load_plan_build(const qml_model_base_t * m, const uint8_t * layer_device,
                                            qml_load_plan_t * out)
{
    memset(out, 0, sizeof *out);
    // group tensors by (layer, device); model-level tensors (layer -1) go to device 0
    std::map<std::pair<int, int>, std::vector<uint32_t>> groups;
    int n_dev = 1;
    for (uint32_t i = 0; i < m->n_tensors; i++)
    {
        int layer = m->tensors[i].layer;
        int dev = (layer >= 0 && layer_device) ? layer_device[layer] : 0;
        n_dev = std::max(n_dev, dev + 1);
        groups[{ layer, dev }].push_back(i);
    }
    std::vector<qml_load_unit_t> units;
    std::vector<qml_load_range_t> ranges;
    std::vector<uint32_t> order;
    for (auto & g : groups)
    {
        auto & idx = g.second;
        std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            return m->tensors[a].file_offset < m->tensors[b].file_offset;
        });
        qml_load_unit_t u;
        memset(&u, 0, sizeof u);
        u.layer = QML_CAST(int16_t, g.first.first);
        u.device = QML_CAST(uint8_t, g.first.second);
        u.range_first = QML_CAST(uint32_t, ranges.size());
        u.state = QML_LOAD_PENDING;
        for (size_t k = 0; k < idx.size(); k++)
        {
            const qml_tensor_desc_t & t = m->tensors[idx[k]];
            bool extend = !ranges.empty() && ranges.size() > u.range_first
                          && ranges.back().shard == t.shard
                          && t.file_offset >= ranges.back().file_offset + ranges.back().n_bytes
                          && t.file_offset - (ranges.back().file_offset + ranges.back().n_bytes) <= k_merge_gap;
            if (!extend)
            {
                qml_load_range_t r;
                memset(&r, 0, sizeof r);
                r.file_offset = t.file_offset;
                r.tensor_first = QML_CAST(uint32_t, order.size());
                r.shard = t.shard;
                ranges.push_back(r);
            }
            qml_load_range_t & r = ranges.back();
            r.n_bytes = t.file_offset + t.n_bytes - r.file_offset;
            r.n_tensors++;
            order.push_back(idx[k]);
            u.bytes += t.n_bytes;
        }
        u.n_ranges = QML_CAST(uint32_t, ranges.size()) - u.range_first;
        units.push_back(u);
    }
    out->n_units = QML_CAST(uint32_t, units.size());
    out->n_ranges = QML_CAST(uint32_t, ranges.size());
    out->n_devices = QML_CAST(uint8_t, n_dev);
    out->units = QML_PTR_CAST(qml_load_unit_t *, malloc(units.size() * sizeof(qml_load_unit_t)));
    out->ranges = QML_PTR_CAST(qml_load_range_t *, malloc(ranges.size() * sizeof(qml_load_range_t)));
    out->order = QML_PTR_CAST(uint32_t *, malloc(order.size() * sizeof(uint32_t)));
    if (!out->units || !out->ranges || !out->order)
    {
        qml_load_plan_free(out);
        return QML_ERR_NO_MEMORY;
    }
    memcpy(out->units, units.data(), units.size() * sizeof(qml_load_unit_t));
    memcpy(out->ranges, ranges.data(), ranges.size() * sizeof(qml_load_range_t));
    memcpy(out->order, order.data(), order.size() * sizeof(uint32_t));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_load_plan_free
//frees the arrays of a plan
//  in: plan
// out: none
//------------------------------------------------------------
extern "C" void qml_load_plan_free(qml_load_plan_t * plan)
{
    free(plan->units);
    free(plan->ranges);
    free(plan->order);
    memset(plan, 0, sizeof *plan);
}

//------------------------------------------------------------
// loader
//------------------------------------------------------------
struct qml_loader
{
    qml_model_base_t *      m;
    const qml_load_plan_t * plan;
    std::vector<void *>     dst;          // per tensor
    std::vector<int>        dst_dev;      // per tensor, -1 = host
    struct block_t { uint64_t off, len; uint32_t range; };
    std::vector<block_t>    blocks;       // in file order
    std::atomic<size_t>     next{ 0 };
    std::atomic<uint64_t>   bytes_read{ 0 }, bytes_uploaded{ 0 };
    std::atomic<int64_t>    read_busy_us{ 0 };
    std::atomic<int>        running{ 0 };
    std::atomic<int32_t>    error{ QML_OK };
    std::vector<std::thread> threads;
    std::mutex              mu;
    std::condition_variable cv;
    int64_t                 t_start_us = 0, t_end_us = 0;
    uint64_t                total = 0;
    qml_model_params_t      params;
    std::string             path;
    std::vector<std::string> shard_paths;  // file of each shard (GGUF splits); [0] = path
};

namespace
{
//------------------------------------------------------------
//Func : set_error
//keeps the first error reported by any I/O thread
//  in: l — loader
//  in: st — error
// out: none
//------------------------------------------------------------
void set_error(qml_loader * l, qml_status_t st)
{
    int32_t expected = QML_OK;
    l->error.compare_exchange_strong(expected, st);
}

//------------------------------------------------------------
//Func : io_thread
//one I/O thread: claims blocks in file order, reads each into its pinned ring (O_DIRECT optional), copies the tensor parts inside the block to their destinations on its own stream
//  in: l — loader
// out: none (errors through set_error)
//------------------------------------------------------------
void io_thread(qml_loader * l)
{
    const qml_model_params_t & p = l->params;
    const uint64_t block = p.read_block;
    const int ring = QML_CAST(int, std::max<uint64_t>(2, p.staging_bytes / block));
    const bool direct = p.io_mode == QML_LOAD_IO_DIRECT;
    // one descriptor per shard file, opened when its first block comes
    std::vector<int> fds(l->shard_paths.size(), -1);
    auto fd_of = [&](uint32_t shard) -> int {
        if (shard >= fds.size())
            return -1;
        if (fds[shard] < 0)
        {
            fds[shard] = open(l->shard_paths[shard].c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
            if (fds[shard] < 0 && direct)
                fds[shard] = open(l->shard_paths[shard].c_str(), O_RDONLY);
            if (fds[shard] < 0)
                set_error(l, qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "open %s: %s", l->shard_paths[shard].c_str(),
                                           strerror(errno)));
        }
        return fds[shard];
    };
    std::vector<void *> buf(QML_CAST(size_t, ring), nullptr);
    std::vector<cudaEvent_t> ev(QML_CAST(size_t, ring), nullptr);
    cudaStream_t stream = nullptr;
    int cur_dev = -1;
    bool any_device = false;
    for (int d : l->dst_dev) any_device |= d >= 0;
    for (int i = 0; i < ring; i++)
    {
        size_t bytes = block + 2 * k_align;
        if (any_device ? cudaHostAlloc(&buf[QML_CAST(size_t, i)], bytes, cudaHostAllocDefault) != cudaSuccess
                       : posix_memalign(&buf[QML_CAST(size_t, i)], k_align, bytes) != 0)
        {
            set_error(l, qml_error_set(QML_ERR_NO_MEMORY, "staging buffer %zu bytes", bytes));
            for (int f : fds)
                if (f >= 0)
                    close(f);
            return;
        }
    }
    int bi = 0;
    for (;;)
    {
        if (l->error.load() != QML_OK)
            break;
        size_t b = l->next.fetch_add(1);
        if (b >= l->blocks.size())
            break;
        const qml_loader::block_t & blk = l->blocks[b];
        const int fd = fd_of(l->plan->ranges[blk.range].shard);
        if (fd < 0)
            break;
        if (ev[QML_CAST(size_t, bi)])
            cudaEventSynchronize(ev[QML_CAST(size_t, bi)]);                       // ring slot free again
        uint8_t * bp = QML_PTR_CAST(uint8_t *, buf[QML_CAST(size_t, bi)]);
        uint64_t a0 = blk.off & ~(k_align - 1);
        uint64_t a1 = (blk.off + blk.len + k_align - 1) & ~(k_align - 1);
        int64_t t0 = now_us();
        uint64_t done = 0;
        while (done < a1 - a0)
        {
            ssize_t r = pread(fd, bp + done, a1 - a0 - done, QML_CAST(off_t, a0 + done));
            if (r < 0)
            {
                set_error(l, qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "pread: %s", strerror(errno)));
                break;
            }
            if (r == 0)
                break;                                          // EOF inside the last alignment pad
            done += QML_CAST(uint64_t, r);
        }
        l->read_busy_us += now_us() - t0;
        qml_backend_file_pages_drop(fd, a0, a1 - a0);             // a GPU sharing the CPU's memory only
        if (done < blk.off + blk.len - a0)
        {
            set_error(l, qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "short read at %llu",
                                       QML_CAST(unsigned long long, blk.off)));
            break;
        }
        l->bytes_read += blk.len;
        // copy the part of every tensor of this range that lies inside the block
        const qml_load_range_t & r = l->plan->ranges[blk.range];
        for (uint32_t k = 0; k < r.n_tensors; k++)
        {
            uint32_t ti = l->plan->order[r.tensor_first + k];
            const qml_tensor_desc_t & t = l->m->tensors[ti];
            uint64_t s = std::max<uint64_t>(t.file_offset, blk.off);
            uint64_t e = std::min<uint64_t>(t.file_offset + t.n_bytes, blk.off + blk.len);
            if (s >= e || !l->dst[ti])
                continue;
            uint8_t * d = QML_PTR_CAST(uint8_t *, l->dst[ti]) + (s - t.file_offset);
            const uint8_t * src = bp + (s - a0);
            int dev = l->dst_dev[ti];
            if (dev < 0)
                memcpy(d, src, e - s);
            else
            {
                if (dev != cur_dev)
                {
                    if (stream)
                        cudaStreamSynchronize(stream);         // the ring's pinned slots are reused: the old device's copies done first
                    cudaSetDevice(dev);
                    if (stream) cudaStreamDestroy(stream);
                    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
                    for (auto & x : ev) { if (x) cudaEventDestroy(x); x = nullptr; }
                    cur_dev = dev;
                }
                if (cudaMemcpyAsync(d, src, e - s, cudaMemcpyHostToDevice, stream) != cudaSuccess)
                {
                    set_error(l, qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "cudaMemcpyAsync failed"));
                    break;
                }
            }
            l->bytes_uploaded += e - s;
        }
        if (stream)
        {
            if (!ev[QML_CAST(size_t, bi)])
                cudaEventCreateWithFlags(&ev[QML_CAST(size_t, bi)], cudaEventDisableTiming);
            cudaEventRecord(ev[QML_CAST(size_t, bi)], stream);
        }
        bi = (bi + 1) % ring;
    }
    if (stream)
        cudaStreamSynchronize(stream);
    for (int i = 0; i < ring; i++)
    {
        if (ev[QML_CAST(size_t, i)]) cudaEventDestroy(ev[QML_CAST(size_t, i)]);
        if (any_device) cudaFreeHost(buf[QML_CAST(size_t, i)]); else free(buf[QML_CAST(size_t, i)]);
    }
    if (stream)
        cudaStreamDestroy(stream);
    for (int f : fds)
        if (f >= 0)
            close(f);
}
} // namespace

//------------------------------------------------------------
//Func : qml_loader_start
//resolves destinations, splits ranges into blocks, starts the I/O threads
//  in: m, plan, dst, user, params — see qml_model_load.h
//  in: out (out) — loader
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
extern "C" qml_status_t qml_loader_start(qml_model_base_t * m, const qml_load_plan_t * plan, qml_load_dst_fn dst,
                                         void * user, const qml_model_params_t * params, qml_loader_t ** out)
{
    *out = nullptr;
    if (!m || !plan || !dst)
        return QML_ERR_INVALID_ARG;
    // one file holds every tensor: a GGUF, or the weight image a safetensors model opens through
    bool one_file = m->format == QML_FORMAT_GGUF;
    if (m->format == QML_FORMAT_SAFETENSORS)
    {
        one_file = true;
        for (uint32_t i = 0; i < m->n_tensors; i++)
            one_file = one_file && m->tensors[i].shard == 0 && m->tensors[i].xform == QML_XFORM_NONE;
    }
    if (!one_file)
        return qml_error_set(QML_ERR_UNSUPPORTED, "loader: one file (GGUF or weight image) required");
    qml_loader * l = new qml_loader;
    l->m = m;
    l->plan = plan;
    l->path = m->path;
    l->shard_paths.push_back(l->path);
    for (uint32_t i = 0; i < m->n_tensors; i++)
        while (m->tensors[i].shard >= l->shard_paths.size())
        {
            const uint32_t sh = QML_CAST(uint32_t, l->shard_paths.size());
            const char * p = m->ops->shard_path ? m->ops->shard_path(m, sh) : nullptr;
            l->shard_paths.push_back(p ? p : l->path);
        }
    memset(&l->params, 0, sizeof l->params);
    if (params)
        l->params = *params;
    if (!l->params.io_threads)    l->params.io_threads = 4;           // NVMe saturates at 4 (sim/iobench.out)
    if (!l->params.read_block)    l->params.read_block = 16u << 20;
    if (!l->params.staging_bytes) l->params.staging_bytes = 64ull << 20;
    l->params.read_block = QML_CAST(uint32_t, (l->params.read_block + k_align - 1) & ~(k_align - 1));
    l->dst.assign(m->n_tensors, nullptr);
    l->dst_dev.assign(m->n_tensors, -1);
    for (uint32_t i = 0; i < m->n_tensors; i++)
    {
        int dev = -1;
        l->dst[i] = dst(user, i, &dev);
        l->dst_dev[i] = dev;
    }
    for (uint32_t r = 0; r < plan->n_ranges; r++)
    {
        const qml_load_range_t & rg = plan->ranges[r];
        for (uint64_t o = 0; o < rg.n_bytes; o += l->params.read_block)
            l->blocks.push_back({ rg.file_offset + o, std::min<uint64_t>(l->params.read_block, rg.n_bytes - o), r });
        l->total += rg.n_bytes;
    }
    std::sort(l->blocks.begin(), l->blocks.end(), [&](const qml_loader::block_t & a, const qml_loader::block_t & b) {
        const uint32_t sa = l->plan->ranges[a.range].shard, sb = l->plan->ranges[b.range].shard;
        return sa != sb ? sa < sb : a.off < b.off;                // file order within each shard
    });
    l->t_start_us = now_us();
    l->running = QML_CAST(int, l->params.io_threads);
    for (uint32_t i = 0; i < l->params.io_threads; i++)
        l->threads.emplace_back([l] {
            io_thread(l);
            std::lock_guard<std::mutex> g(l->mu);
            if (--l->running == 0)
                l->t_end_us = now_us();
            l->cv.notify_all();
        });
    *out = l;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_loader_wait
//waits for all I/O threads
//  in: l — loader
//  in: timeout_ms — -1 = until done
// out: QML_OK, QML_TIMEOUT, or the first thread error
//------------------------------------------------------------
extern "C" qml_status_t qml_loader_wait(qml_loader_t * l, int32_t timeout_ms)
{
    std::unique_lock<std::mutex> g(l->mu);
    auto done = [l] { return l->running.load() == 0; };
    if (timeout_ms < 0)
        l->cv.wait(g, done);
    else if (!l->cv.wait_for(g, std::chrono::milliseconds(timeout_ms), done))
        return QML_TIMEOUT;
    g.unlock();
    for (auto & t : l->threads)
        if (t.joinable())
            t.join();
    return l->error.load();
}

//------------------------------------------------------------
//Func : qml_loader_progress
//progress counters
//  in: l — loader
//  in: out (out) — progress
// out: none
//------------------------------------------------------------
extern "C" void qml_loader_progress(const qml_loader_t * l, qml_load_progress_t * out)
{
    memset(out, 0, sizeof *out);
    out->bytes_total = l->total;
    out->bytes_read = l->bytes_read.load();
    out->bytes_uploaded = l->bytes_uploaded.load();
    out->t_start_us = l->t_start_us;
    int64_t end = l->t_end_us ? l->t_end_us : now_us();
    out->t_read_us = l->read_busy_us.load() / QML_CAST(int64_t, std::max<uint32_t>(1, l->params.io_threads));
    out->t_upload_us = end - l->t_start_us;
    out->units_total = l->plan->n_units;
    out->units_ready = l->running.load() == 0 && l->error.load() == QML_OK ? l->plan->n_units : 0;
    double sec = QML_CAST(double, end - l->t_start_us) / 1e6;
    out->read_gbps = sec > 0 ? QML_CAST(float, QML_CAST(double, out->bytes_read) / sec / 1e9) : 0.0f;
    out->upload_gbps = sec > 0 ? QML_CAST(float, QML_CAST(double, out->bytes_uploaded) / sec / 1e9) : 0.0f;
}

//------------------------------------------------------------
//Func : qml_loader_destroy
//waits for completion and frees the loader
//  in: l — loader (NULL is a no-op)
// out: none
//------------------------------------------------------------
extern "C" void qml_loader_destroy(qml_loader_t * l)
{
    if (!l)
        return;
    qml_loader_wait(l, -1);
    delete l;
}

//------------------------------------------------------------
//Func : qml_image_tmp_lock
//  in: path; made (out)
// out: the file, empty and locked; -1 when made is true or on an error (errno)
//------------------------------------------------------------
int qml_image_tmp_lock(const char * path, bool * made)
{
    *made = false;
    const std::string tmp = std::string(path) + ".tmp";
    const int fd = open(tmp.c_str(), O_RDWR | O_CREAT, 0644);       // not O_TRUNC: another writer may be at work in it
    if (fd < 0)
        return -1;
    int r = flock(fd, LOCK_EX | LOCK_NB);
    if (r != 0 && errno == EWOULDBLOCK)
    {
        qml_log(QML_LOG_INFO, "model", "%s: another process is writing it: waiting", path);
        while ((r = flock(fd, LOCK_EX)) != 0 && errno == EINTR)
            ;
    }
    if (r != 0)                                                     // a file system without locks: one writer is assumed
        qml_log(QML_LOG_WARN, "model", "%s: no file lock (%s): do not open this model for the first time in two servers at once", path,
                strerror(errno));
    struct stat a, b;
    if (fstat(fd, &a) == 0 && (stat(tmp.c_str(), &b) != 0 || a.st_ino != b.st_ino || a.st_dev != b.st_dev))
    {
        close(fd);                                                  // renamed (finished) or unlinked (gave up) by the other writer
        *made = true;
        return -1;
    }
    if (ftruncate(fd, 0) != 0)
    {
        const int e = errno;
        close(fd);
        errno = e;
        return -1;
    }
    return fd;
}

//------------------------------------------------------------
//Func : qml_weight_image_write
//  in: path; tensors, n; source, ctx; fingerprint
// out: QML_OK, QML_ERR_IO, the source's error
//------------------------------------------------------------
extern "C" qml_status_t qml_weight_image_write(const char * path, const qml_tensor_desc_t * tensors, uint32_t n, qml_weight_image_source_t source,
                                               void * ctx, const uint8_t * fingerprint)
{
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; i++)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tensors[a].layer < tensors[b].layer; });
    std::vector<qml_tensor_desc_t> table(tensors, tensors + n);
    const uint64_t table_end = sizeof(qml_weight_image_header_t) + sizeof(qml_tensor_desc_t) * n;
    const uint64_t data0 = (table_end + QML_WEIGHT_IMAGE_ALIGN - 1) / QML_WEIGHT_IMAGE_ALIGN * QML_WEIGHT_IMAGE_ALIGN;
    uint64_t off = data0;
    int prev_layer = INT32_MIN;
    uint32_t units = 0;
    for (uint32_t i : order)
    {
        if (tensors[i].layer != prev_layer)
        {
            off = (off + QML_WEIGHT_IMAGE_ALIGN - 1) / QML_WEIGHT_IMAGE_ALIGN * QML_WEIGHT_IMAGE_ALIGN;
            prev_layer = tensors[i].layer;
            units++;
        }
        off = (off + 255) / 256 * 256;
        table[i].file_offset = off;
        table[i].shard = 0;
        table[i].xform = QML_XFORM_NONE;                  // applied while writing
        off += tensors[i].n_bytes;
    }
    qml_weight_image_header_t h;
    memset(&h, 0, sizeof h);
    h.magic = QML_WEIGHT_IMAGE_MAGIC;
    h.abi_version = 1;
    h.n_devices = 1;
    h.data_offset = data0;
    h.data_bytes = off - data0;
    h.n_units = units;
    h.n_tensors = n;
    if (fingerprint)
        memcpy(h.model_fp, fingerprint, QML_FINGERPRINT_SIZE);
    const std::string tmp = std::string(path) + ".tmp";
    int fd = -1;
    for (bool made = true; made;)
    {
        fd = qml_image_tmp_lock(path, &made);
        if (!made)
            break;
        // another process finished while this one waited: the same header and table = the same image
        qml_weight_image_header_t h2;
        std::vector<qml_tensor_desc_t> t2(n);
        const int f2 = open(path, O_RDONLY);
        const bool same = f2 >= 0 && pread(f2, &h2, sizeof h2, 0) == QML_CAST(ssize_t, sizeof h2) && !memcmp(&h, &h2, sizeof h) &&
                          pread(f2, t2.data(), sizeof(qml_tensor_desc_t) * n, sizeof h2) == QML_CAST(ssize_t, sizeof(qml_tensor_desc_t) * n) &&
                          !memcmp(t2.data(), table.data(), sizeof(qml_tensor_desc_t) * n);
        if (f2 >= 0)
            close(f2);
        if (same)
            return QML_OK;
    }
    if (fd < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "image %s: %s", tmp.c_str(), strerror(errno));
    bool ok = pwrite(fd, &h, sizeof h, 0) == QML_CAST(ssize_t, sizeof h) &&
              pwrite(fd, table.data(), sizeof(qml_tensor_desc_t) * table.size(), sizeof h) ==
                  QML_CAST(ssize_t, sizeof(qml_tensor_desc_t) * table.size());
    qml_status_t sr = QML_OK;
    std::vector<uint8_t> buf;
    // tensors of 1 GiB and more are read straight into a mapping of the file (the page cache writes them back): no buffer of
    // their size in host memory (a Qwen4 n-gram table is 41 GB; the same bytes either way)
    const uint64_t k_map_min = 1ull << 30, pg = QML_CAST(uint64_t, sysconf(_SC_PAGESIZE));
    bool sized = false;
    for (uint32_t i : order)
    {
        if (!ok)
            break;
        const uint64_t nb = tensors[i].n_bytes;
        if (nb >= k_map_min)
        {
            if (!sized)
                ok = ftruncate(fd, QML_CAST(off_t, off)) == 0, sized = true;
            const uint64_t a0 = table[i].file_offset & ~(pg - 1), span = table[i].file_offset + nb - a0;
            void * mp = ok ? mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_SHARED, fd, QML_CAST(off_t, a0)) : MAP_FAILED;
            if (mp == MAP_FAILED)
            {
                ok = false;
                break;
            }
            sr = source(ctx, i, QML_PTR_CAST(uint8_t *, mp) + (table[i].file_offset - a0), nb);
            munmap(mp, span);
            if (sr != QML_OK)
            {
                ok = false;
                break;
            }
            continue;
        }
        buf.resize(nb);
        if ((sr = source(ctx, i, buf.data(), nb)) != QML_OK)
        {
            ok = false;
            break;
        }
        for (uint64_t done = 0; ok && done < nb;)
        {
            const ssize_t w = pwrite(fd, buf.data() + done, nb - done, QML_CAST(off_t, table[i].file_offset + done));
            ok = w > 0;
            done += w > 0 ? QML_CAST(uint64_t, w) : 0;
        }
    }
    ok = ok && ftruncate(fd, QML_CAST(off_t, off)) == 0 && fsync(fd) == 0;
    ok = ok && rename(tmp.c_str(), path) == 0;
    if (!ok)
        unlink(tmp.c_str());
    close(fd);                                                      // last: the lock of qml_image_tmp_lock goes with it
    if (!ok)
        return sr != QML_OK ? sr : qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "image %s: write failed", path);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_weight_image_build
//the model's weight image (qml_weight_image_write with its tensor table; the bytes from m->ops->read_tensor, so a loader that
//converts (safetensors: permute, dtype) writes converted data)
//  in: m — opened model (tensor descriptors are the image's); plan — unused (one device); path
// out: QML_OK, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
extern "C" qml_status_t qml_weight_image_build(const qml_model_base_t * m, const qml_load_plan_t * plan, const char * path)
{
    (void) plan;
    const qml_weight_image_source_t read = [](void * ctx, uint32_t i, void * dst, uint64_t n) -> qml_status_t {
        qml_model_base_t * mm = QML_PTR_CAST(qml_model_base_t *, ctx);
        return mm->ops->read_tensor(mm, i, dst, n);
    };
    return qml_weight_image_write(path, m->tensors, m->n_tensors, read, const_cast<qml_model_base_t *>(m), m->fingerprint);
}

//------------------------------------------------------------
//Func : qml_weight_image_is_valid
//  in: path; m — model; plan — unused
// out: 1 when the image was built from this model (fingerprint, tensor count), else 0
//------------------------------------------------------------
extern "C" int qml_weight_image_is_valid(const char * path, const qml_model_base_t * m, const qml_load_plan_t * plan)
{
    (void) plan;
    const int fd = open(path, O_RDONLY);
    if (fd < 0)
        return 0;
    qml_weight_image_header_t h;
    const bool ok = pread(fd, &h, sizeof h, 0) == QML_CAST(ssize_t, sizeof h) && h.magic == QML_WEIGHT_IMAGE_MAGIC && h.abi_version == 1 &&
                    h.n_tensors == m->n_tensors && !memcmp(h.model_fp, m->fingerprint, QML_FINGERPRINT_SIZE);
    close(fd);
    return ok ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_weight_image_open
//  in: path; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_FORMAT, QML_ERR_NO_MEMORY
//------------------------------------------------------------
extern "C" qml_status_t qml_weight_image_open(const char * path, qml_weight_image_t ** out)
{
    *out = nullptr;
    const int fd = open(path, O_RDONLY);
    if (fd < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_NOT_FOUND), "image %s: %s", path, strerror(errno));
    struct stat st;
    qml_weight_image_header_t h;
    if (fstat(fd, &st) != 0 || pread(fd, &h, sizeof h, 0) != QML_CAST(ssize_t, sizeof h) || h.magic != QML_WEIGHT_IMAGE_MAGIC || h.abi_version != 1 ||
        !h.n_tensors || h.data_offset + h.data_bytes > QML_CAST(uint64_t, st.st_size))
    {
        close(fd);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "image %s: not a weight image (abi 1)", path);
    }
    qml_tensor_desc_t * t = QML_PTR_CAST(qml_tensor_desc_t *, calloc(h.n_tensors, sizeof(qml_tensor_desc_t)));
    const size_t tb = sizeof(qml_tensor_desc_t) * h.n_tensors;
    if (!t || pread(fd, t, tb, sizeof h) != QML_CAST(ssize_t, tb))
    {
        free(t);
        close(fd);
        return t ? qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "image %s: tensor table", path) : QML_ERR_NO_MEMORY;
    }
    qml_weight_image_t * img = new (std::nothrow) qml_weight_image_t;
    if (!img)
    {
        free(t);
        close(fd);
        return QML_ERR_NO_MEMORY;
    }
    img->header = h, img->table = t, img->fd = fd;
    *out = img;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_weight_image_read
//  in: img; offset; dst (out); n_bytes
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
extern "C" qml_status_t qml_weight_image_read(const qml_weight_image_t * img, uint64_t offset, void * dst, uint64_t n_bytes)
{
    for (uint64_t got = 0; got < n_bytes;)
    {
        const ssize_t r = pread(img->fd, QML_PTR_CAST(uint8_t *, dst) + got, std::min<uint64_t>(n_bytes - got, 1ull << 30), QML_CAST(off_t, offset + got));
        if (r <= 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "image read at %llu", QML_CAST(unsigned long long, offset + got));
        got += QML_CAST(uint64_t, r);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_weight_image_close
//  in: img (NULL is a no-op)
// out: none
//------------------------------------------------------------
extern "C" void qml_weight_image_close(qml_weight_image_t * img)
{
    if (!img)
        return;
    close(img->fd);
    free(img->table);
    delete img;
}
