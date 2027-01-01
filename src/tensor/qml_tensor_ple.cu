// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_ple.cu — per-layer embedding steps of kind QML_TENSOR_PLE_NGRAM (Qwen4): the hashed n-gram tables'
// rows of each token with the slot's id history, and the gate of the value per residual stream (qml_tensor_ple_t in
// qml_tensor.h has the equations).

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include <cuda_fp16.h>
#include "tensor/qml_tensor_reduce.cuh"
#include "tensor/qml_tensor_decode.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstring>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include <map>
#include <cstdio>
#include <mutex>


namespace
{
constexpr uint32_t k_max_ngram = 8;
constexpr int MAXS = 128;          // sequences per launch (more are run in groups)
constexpr int NT = 256;
constexpr uint32_t k_rows = 64;    // rows per lookup block
constexpr int k_poll_us = 20;      // the gathering thread's check interval while decode steps come (RTX 4090 Qwen4: 20 us 9.73, 50 us
                                   // 9.77 ms/token; checking without sleeping 9.69 but a CPU core busy; the host function 9.84)

struct ptab_t
{
    uint32_t tok[MAXS], len[MAXS], slot[MAXS];
    uint32_t seq0;                 // the launch's first sequence times the device slot table's stride (slot_dev)
};

//------------------------------------------------------------
//Func : id_back
//the id k rows before row t of a sequence (k >= 1), the end-of-text id when an end-of-text id lies in t - k .. t - 1 or the row is
//before the history
//  in: ids — the sequence's rows; t; k; hs — the slot's history (H ids, oldest first); H; eos
// out: the id
//------------------------------------------------------------
__device__ inline int32_t id_back(const int32_t * ids, uint32_t t, uint32_t k, const int32_t * hs, uint32_t H, int32_t eos)
{
    int32_t v = eos;
    for (uint32_t q = 1; q <= k; q++)
    {
        const int64_t at = QML_CAST(int64_t, t) - q;   // row index, negative: history
        const int64_t hi = QML_CAST(int64_t, H) + at;
        if (at < 0 && hi < 0)
            return eos;
        v = at >= 0 ? ids[at] : hs[hi];
        if (v == eos)
            return eos;
    }
    return v;
}

__device__ __forceinline__ float row_value(const uint8_t * tr, int type, uint32_t k);

//------------------------------------------------------------
//Func : lookup_k
//block per (sequence, table, k_rows rows of it): the table's row for those rows
//  in: p; tab
// out: none
//------------------------------------------------------------
__global__ void lookup_k(const qml_tensor_ple_t p, const ptab_t tab, int64_t * hid)
{
    const uint32_t s = blockIdx.x, j = blockIdx.y, o = j / p.heads + 2, nj = gridDim.y, H = p.ngram - 1;
    const uint32_t slot = p.slot_dev ? p.slot_dev[p.chain ? QML_CAST(size_t, tab.tok[s]) * p.slot_dev_stride : QML_CAST(size_t, tab.seq0) + s * p.slot_dev_stride] : tab.slot[s];
    const int32_t * ids = p.ids + tab.tok[s];
    const int32_t * hs = p.hist + QML_CAST(size_t, slot) * H;
    const uint32_t t1 = min(tab.len[s], (blockIdx.z + 1) * k_rows);
    for (uint32_t t = blockIdx.z * k_rows; t < t1; t++)
    {
        unsigned long long z = QML_CAST(unsigned long long, QML_CAST(long long, ids[t])) * QML_CAST(unsigned long long, p.mult[0]);
        for (uint32_t q = 1; q < o; q++)
            z ^= QML_CAST(unsigned long long, QML_CAST(long long, id_back(ids, t, q, hs, H, p.eos))) * QML_CAST(unsigned long long, p.mult[q]);
        const long long sz = p.sizes[j];
        long long id = QML_CAST(long long, z) % sz;
        if (id < 0)
            id += sz;
        id += p.offs[j];
        if (hid)
        {
            // host gathering: the row's table row index (row_k turns the gathered row into the output)
            if (threadIdx.x == 0)
                hid[1 + QML_CAST(size_t, tab.tok[s] + t) * nj + j] = id;
            continue;
        }
        const uint8_t * tr = QML_PTR_CAST(const uint8_t *, p.table) + QML_CAST(uint64_t, id) * p.table_nb1;
        float * out = p.out + (QML_CAST(size_t, tab.tok[s] + t) * nj + j) * p.head_dim;
        for (uint32_t k = threadIdx.x; k < p.head_dim; k += blockDim.x)
            out[k] = row_value(tr, p.table_type, k);
    }
}

//------------------------------------------------------------
//Func : row_value
//value k of a table row
//  in: tr — the row; type; k
// out: the value
//------------------------------------------------------------
__device__ __forceinline__ float row_value(const uint8_t * tr, int type, uint32_t k)
{
    if (type == QML_TENSOR_T_Q8_0)
    {
        // blocks of 32: an f16 scale, then 32 int8 codes (value = scale x code, as ggml dequantizes it)
        const uint8_t * bk = tr + (k / 32) * 34;
        return __half2float(*QML_PTR_CAST(const __half *, bk)) * QML_CAST(float, QML_PTR_CAST(const int8_t *, bk + 2)[k % 32]);
    }
    if (type == QML_TENSOR_T_IQ4_NL)                                 // blocks of 32 in 18 bytes (unsloth Qwen4 UD-Q4_K_XL)
        return value_at<QML_TENSOR_T_IQ4_NL>(tr + (k / 32) * 18, k % 32);
    if (type == QML_TENSOR_T_Q4_0)                                   // blocks of 32 in 18 bytes
        return value_at<QML_TENSOR_T_Q4_0>(tr + (k / 32) * 18, k % 32);
    if (type == QML_TENSOR_T_F16)                                    // ModelOpt FP8 tables times their scale (exact in F16)
        return __half2float(QML_PTR_CAST(const __half *, tr)[k]);
    return type == QML_TENSOR_T_F32 ? QML_PTR_CAST(const float *, tr)[k] : __bfloat162float(QML_PTR_CAST(const __nv_bfloat16 *, tr)[k]);
}

//------------------------------------------------------------
//Func : count_k
//host gathering: the count of rows the host copies (one thread)
//  in: hid — the index buffer (device address); n — rows of the pass times tables
// out: none
//------------------------------------------------------------
__global__ void count_k(int64_t * hid, int64_t n)
{
    hid[0] = n;
}

//------------------------------------------------------------
//Type : prd_t — the row cache of a gathering whose rows are not kept in the mapping (qml_tensor_ple_host_t.fd): one per fd,
//shared by its gatherings: 4-way sets, stamp the gathering a row was used last
//------------------------------------------------------------
struct prd_t
{
    uint64_t                 nb1 = 0, sets = 0;
    std::vector<int64_t>     key;                  // [sets 4]: the row, -1 empty
    std::vector<uint32_t>    stamp;                // [sets 4]
    std::vector<uint8_t>     data;                 // [sets 4][nb1]
    uint32_t                 clock = 0;
    std::mutex               mu;                   // one gathering at a time
    std::vector<int64_t>     miss;                 // the gathering's rows the cache lacks (their places in it)
    uint64_t                 since = 0;            // missing rows since the mapping was last let go
    uintptr_t                map_lo = 0, map_hi = 0;   // the mapping that holds the table (/proc/self/maps), page aligned
};

constexpr int k_prd_ways = 4;
constexpr uintptr_t k_prd_fault_window = 64 * 1024;   // the kernel's fault-around (fault_around_bytes, 64 KB by default)
constexpr uint64_t  k_prd_drop_bytes = 256ull << 20;  // pages the misses may map before the mapping is let go

//------------------------------------------------------------
//Func : prd_of
//the row cache of h's fd: made at its first gathering (h->cache_rows rows)
//  in: h
// out: the cache (kept to the end of the process)
//------------------------------------------------------------
prd_t * prd_of(const qml_tensor_ple_host_t * h)
{
    static std::mutex reg_mu;
    static std::map<int, prd_t *> reg;
    std::lock_guard<std::mutex> lk(reg_mu);
    prd_t *& r = reg[h->fd];
    if (r)
        return r;
    r = new prd_t;
    r->nb1 = h->table_nb1;
    r->sets = h->cache_rows / k_prd_ways;
    r->key.assign(r->sets * k_prd_ways, -1);
    r->stamp.assign(r->sets * k_prd_ways, 0);
    r->data.resize(r->sets * k_prd_ways * r->nb1);
    if (FILE * fp = fopen("/proc/self/maps", "r"))
    {
        char line[4096];
        const uintptr_t a = QML_PTR_CAST(uintptr_t, h->table);
        while (fgets(line, sizeof line, fp))
        {
            unsigned long long lo = 0, hi = 0;
            if (sscanf(line, "%llx-%llx", &lo, &hi) == 2 && a >= lo && a < hi)
            {
                r->map_lo = QML_CAST(uintptr_t, lo), r->map_hi = QML_CAST(uintptr_t, hi);
                break;
            }
        }
        fclose(fp);
    }
    return r;
}

//------------------------------------------------------------
//Func : prd_gather
//gather_rows with a row cache and no pages kept: each row from the cache, else from the mapping as gather_rows takes it
//(the pages of all the missing rows asked for at once, MADV_WILLNEED, then the copies); the copied rows into the cache;
//the mapping's pages let go every k_prd_drop_bytes of possible faults (MADV_DONTNEED: out of this process's memory; the
//kernel's page cache keeps them only while it has room). Reading each row alone with O_DIRECT left the first answers of a new server slow on
//Jetson AGX Orin's NVMe (3,643-token prompt 20.3 s against 4.6 s through the mapping)
//  in: h; n — rows
// out: none
//------------------------------------------------------------
void prd_gather(const qml_tensor_ple_host_t * h, int64_t n)
{
    prd_t * r = prd_of(h);
    std::lock_guard<std::mutex> lk(r->mu);
    const volatile int64_t * ids = h->ids;
    const uint32_t now = ++r->clock;
    static const uintptr_t pg = QML_CAST(uintptr_t, sysconf(_SC_PAGESIZE));
    auto set_of = [&](int64_t row) { return (QML_CAST(uint64_t, row) * 0x9E3779B97F4A7C15ull >> 20) % r->sets * k_prd_ways; };
    r->miss.clear();
    for (int64_t i = 0; i < n; i++)
    {
        const int64_t row = ids[1 + i];
        uint8_t * dst = h->rows + QML_CAST(uint64_t, i) * r->nb1;
        bool hit = false;
        if (r->sets)
        {
            const uint64_t b = set_of(row);
            for (int w = 0; w < k_prd_ways && !hit; w++)
                if (r->key[b + QML_CAST(uint64_t, w)] == row)
                {
                    memcpy(dst, r->data.data() + (b + QML_CAST(uint64_t, w)) * r->nb1, r->nb1);
                    r->stamp[b + QML_CAST(uint64_t, w)] = now, hit = true;
                }
        }
        if (!hit)
            r->miss.push_back(i);
    }
    if (r->miss.empty())
        return;
    auto pages = [&](int64_t i, uintptr_t & a0, uintptr_t & a1) {
        const uintptr_t a = QML_PTR_CAST(uintptr_t, h->table + QML_CAST(uint64_t, ids[1 + i]) * r->nb1);
        a0 = a & ~(pg - 1), a1 = (a + r->nb1 + pg - 1) & ~(pg - 1);
    };
    for (const int64_t i : r->miss)
    {
        uintptr_t a0 = 0, a1 = 0;
        pages(i, a0, a1);
        madvise(QML_PTR_CAST(void *, a0), a1 - a0, MADV_WILLNEED);
    }
    for (const int64_t i : r->miss)
        memcpy(h->rows + QML_CAST(uint64_t, i) * r->nb1, h->table + QML_CAST(uint64_t, ids[1 + i]) * r->nb1, r->nb1);
    // the mapping's pages let go once the misses since the last time may have mapped k_prd_drop_bytes (each fault maps up to
    // k_prd_fault_window of pages already in the page cache, fault-around): one call over the whole mapping. Per row (the
    // window of each missing row) it cost 1.1 s of a 10,303-token prompt's 10.7 s (RTX 4090), with the same memory
    r->since += r->miss.size();
    if (r->map_hi > r->map_lo && r->since * k_prd_fault_window >= k_prd_drop_bytes)
    {
        madvise(QML_PTR_CAST(void *, r->map_lo), r->map_hi - r->map_lo, MADV_DONTNEED);
        r->since = 0;
    }
    for (size_t j = 0; j < r->miss.size() && r->sets; j++)
    {
        const int64_t i = r->miss[j], row = ids[1 + i];
        const uint64_t b = set_of(row);
        int pick = 0;
        for (int w = 0; w < k_prd_ways; w++)
        {
            if (r->key[b + QML_CAST(uint64_t, w)] == row)
            {
                pick = -1;
                break;
            }
            if (r->stamp[b + QML_CAST(uint64_t, w)] < r->stamp[b + QML_CAST(uint64_t, pick)])
                pick = w;
        }
        if (pick < 0)
            continue;
        r->key[b + QML_CAST(uint64_t, pick)] = row, r->stamp[b + QML_CAST(uint64_t, pick)] = now;
        memcpy(r->data.data() + (b + QML_CAST(uint64_t, pick)) * r->nb1, h->rows + QML_CAST(uint64_t, i) * r->nb1, r->nb1);
    }
}

//------------------------------------------------------------
//Func : gather_rows
//host function of the stream: the table rows of ids[1 ..] copied into rows (in order)
//  in: user — qml_tensor_ple_host_t
// out: none
//------------------------------------------------------------
void CUDART_CB gather_rows(void * user)
{
    const qml_tensor_ple_host_t * h = QML_PTR_CAST(const qml_tensor_ple_host_t *, user);
    const volatile int64_t * ids = h->ids;
    const int64_t n0 = ids[0], n = std::min(n0, QML_CAST(int64_t, h->max_rows));
    if (h->fd > 0)
    {
        prd_gather(h, n);
        return;
    }
    // the pages of every row asked for first (MADV_WILLNEED starts their reads together), then the copies: with the tables
    // past the page cache each row was a page fault waited for in turn (RTX 4070 Laptop, 31 GB RAM, Qwen4 UD-Q4_K_XL with 22 GB of
    // pinned experts: 32 ms of a 72 ms decode step)
    static const uintptr_t pg = QML_CAST(uintptr_t, sysconf(_SC_PAGESIZE));
    for (int64_t r = 0; r < n; r++)
    {
        const uintptr_t a = QML_PTR_CAST(uintptr_t, h->table + QML_CAST(uint64_t, ids[1 + r]) * h->table_nb1);
        const uintptr_t a0 = a & ~(pg - 1), a1 = (a + h->table_nb1 + pg - 1) & ~(pg - 1);
        madvise(QML_PTR_CAST(void *, a0), a1 - a0, MADV_WILLNEED);
    }
    for (int64_t r = 0; r < n; r++)
        memcpy(h->rows + QML_CAST(uint64_t, r) * h->table_nb1, h->table + QML_CAST(uint64_t, ids[1 + r]) * h->table_nb1, h->table_nb1);
}

//------------------------------------------------------------
//Func : raise_k
//a host thread's gathering (qml_tensor_ple_host_start): the count, then the next request number into seq and flags[0]
//(after the count and the lookup's indices: a system fence)
//  in: hid — the index buffer (device address); n — rows; seq — device counter; flags — the mapped flags (device address)
// out: none
//------------------------------------------------------------
__global__ void raise_k(int64_t * hid, int64_t n, uint32_t * seq, uint32_t * flags)
{
    hid[0] = n;
    const uint32_t s = *seq + 1;
    *seq = s;
    __threadfence_system();
    *QML_PTR_CAST(volatile uint32_t *, flags) = s;
}

//------------------------------------------------------------
//Func : wait_k
//one block: waits until the host thread's answer (flags[1]) is the request in seq, then copies the gathered rows from the
//mapped buffer to the device buffer (reads that skip the caches: the host wrote them)
//  in: seq; flags; rows — mapped rows (device address); buf; words — 4-byte words to copy
// out: none
//------------------------------------------------------------
__global__ void wait_k(const uint32_t * seq, const uint32_t * flags, const uint32_t * rows, uint32_t * buf, uint64_t words)
{
    if (threadIdx.x == 0)
    {
        const uint32_t want = *seq;
        while (__ldcv(flags + 1) != want)
            __nanosleep(256);
        __threadfence_system();
    }
    __syncthreads();
    for (uint64_t i = threadIdx.x; i < words; i += blockDim.x)
        buf[i] = __ldcv(rows + i);
}

//------------------------------------------------------------
//Type : pth_t — the host thread of a gathering (qml_tensor_ple_host_t.thread)
//------------------------------------------------------------
struct pth_t
{
    std::thread       t;
    std::atomic<bool> stop{ false };
};

//------------------------------------------------------------
//Func : pth_run
//the thread: a new request (flags[0]) gets the rows (gather_rows) and its number in flags[1]; it checks every k_poll_us for
//50 ms after a request (a decode step every few ms), else every 100 us
//  in: h; s
// out: none
//------------------------------------------------------------
void pth_run(qml_tensor_ple_host_t * h, pth_t * s)
{
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);                  // short sleeps as asked (the default slack is 50 us)
    volatile uint32_t * f = h->flags;
    uint32_t last = f[0];
    auto t_last = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    while (!s->stop.load(std::memory_order_relaxed))
    {
        const uint32_t r = f[0];
        if (r != last)
        {
            std::atomic_thread_fence(std::memory_order_acquire);
            gather_rows(h);
            std::atomic_thread_fence(std::memory_order_release);
            f[1] = r;
            last = r, t_last = std::chrono::steady_clock::now();
            continue;
        }
        std::this_thread::sleep_for(std::chrono::steady_clock::now() - t_last < std::chrono::milliseconds(50) ? std::chrono::microseconds(k_poll_us)
                                                                                                         : std::chrono::microseconds(100));
    }
}

//------------------------------------------------------------
//Func : row_k
//host gathering: block per row of the pass and table, the gathered table row into the output
//  in: p; rows — the gathered rows (device address)
// out: none
//------------------------------------------------------------
__global__ void row_k(const qml_tensor_ple_t p, const uint8_t * rows)
{
    const uint64_t r = blockIdx.x;
    const uint8_t * tr = rows + r * p.table_nb1;
    float * out = p.out + r * p.head_dim;
    for (uint32_t k = threadIdx.x; k < p.head_dim; k += blockDim.x)
        out[k] = row_value(tr, p.table_type, k);
}

//------------------------------------------------------------
//Func : hist_k
//thread per sequence: the slot's history becomes the last ngram - 1 ids of history and rows (read all, then write; at the
//slot of slot_out_dev when set)
//  in: p; tab; n — sequences
// out: none
//------------------------------------------------------------
__global__ void hist_k(const qml_tensor_ple_t p, const ptab_t tab, uint32_t n)
{
    const uint32_t s = threadIdx.x;
    if (s >= n)
        return;
    const uint32_t H = p.ngram - 1, len = tab.len[s];
    if (p.chain)
    {
        // the history after each token, at its row's slot (none of them the row read)
        const int32_t * hr = p.hist + QML_CAST(size_t, p.slot_dev[QML_CAST(size_t, tab.tok[s]) * p.slot_dev_stride]) * H;
        for (uint32_t t = 0; t < len; t++)
        {
            int32_t * hw = p.hist + QML_CAST(size_t, p.slot_out_dev[QML_CAST(size_t, tab.tok[s] + t) * p.slot_dev_stride]) * H;
            for (uint32_t m = 0; m < H; m++)
            {
                const uint32_t idx = t + 1 + m;
                hw[m] = idx < H ? hr[idx] : p.ids[tab.tok[s] + idx - H];
            }
        }
        return;
    }
    const uint32_t slot = p.slot_dev ? p.slot_dev[QML_CAST(size_t, tab.seq0) + s * p.slot_dev_stride] : tab.slot[s];
    const int32_t * hs = p.hist + QML_CAST(size_t, slot) * H;
    int32_t nv[k_max_ngram];
    for (uint32_t m = 0; m < H; m++)
    {
        const uint32_t idx = len + m;              // index into history | rows
        nv[m] = idx < H ? hs[idx] : p.ids[tab.tok[s] + idx - H];
    }
    // written at the slot of slot_out_dev (with slot_dev), else in place
    const uint32_t os = p.slot_dev && p.slot_out_dev ? p.slot_out_dev[QML_CAST(size_t, tab.seq0) + s * p.slot_dev_stride] : slot;
    int32_t * ho = p.hist + QML_CAST(size_t, os) * H;
    for (uint32_t m = 0; m < H; m++)
        ho[m] = nv[m];
}

//------------------------------------------------------------
//Func : gate_k
//block per (stream, row): c = key . query / sqrt(E), c = sign(c) sqrt(max(|c|, 1e-6)), u = sigmoid(c) value
//  in: p
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) gate_k(const qml_tensor_ple_t p)
{
    const uint32_t i = blockIdx.x, row = blockIdx.y, E = p.E;
    const size_t base = (QML_CAST(size_t, row) * p.n + i) * E;
    float s = 0.f;
    for (uint32_t e = threadIdx.x; e < E; e += NT)
        s = __fmaf_rn(p.key[base + e], p.query[base + e], s);
    __shared__ float red[NT];
    s = block_sum(s, red) / sqrtf(QML_CAST(float, E));
    const float c = copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s), g = 1.f / (1.f + expf(-c));
    const float * v = p.value + QML_CAST(size_t, row) * E;
    for (uint32_t e = threadIdx.x; e < E; e += NT)
        p.u[base + e] = g * v[e];
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_ple_lookup
//  in: p; seqs, n_seqs; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_ple_lookup(const qml_tensor_ple_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    const uint64_t n_rows = p ? QML_CAST(uint64_t, p->n_all) * (p->ngram - 1) * p->heads : 0;
    if (!p || p->kind != QML_TENSOR_PLE_NGRAM || !p->n_all || p->ngram < 2 || p->ngram > k_max_ngram || !p->heads || !p->head_dim ||
        !p->ids || !p->hist || !p->n_slots || !p->mult || !p->sizes || !p->offs || (!p->table && !p->host) || !p->out ||
        (p->host && (!p->host->table || !p->host->ids || !p->host->ids_dev || !p->host->rows || !p->host->rows_dev || n_rows > p->host->max_rows ||
                     (p->host->thread && p->host->table_nb1 % 4) ||
                     p->host->table_nb1 != p->table_nb1)) ||
        (p->table_type != QML_TENSOR_T_BF16 && p->table_type != QML_TENSOR_T_F16 && p->table_type != QML_TENSOR_T_F32 && p->table_type != QML_TENSOR_T_Q8_0 &&
         p->table_type != QML_TENSOR_T_IQ4_NL && p->table_type != QML_TENSOR_T_Q4_0) ||
        ((p->table_type == QML_TENSOR_T_Q8_0 || p->table_type == QML_TENSOR_T_IQ4_NL || p->table_type == QML_TENSOR_T_Q4_0) && p->head_dim % 32) ||
        p->table_nb1 < (p->table_type == QML_TENSOR_T_Q8_0 ? QML_CAST(uint64_t, p->head_dim) / 32 * 34 :
                        p->table_type == QML_TENSOR_T_IQ4_NL || p->table_type == QML_TENSOR_T_Q4_0 ? QML_CAST(uint64_t, p->head_dim) / 32 * 18 :
                        QML_CAST(uint64_t, p->head_dim) * (p->table_type == QML_TENSOR_T_F32 ? 4 : 2)) ||
        !seqs || !n_seqs || n_seqs > p->n_slots || (p->chain && (!p->slot_dev || !p->slot_out_dev)))
        return QML_TENSOR_E_ARG;
    for (uint32_t s = 0; s < n_seqs; s++)
        if (!seqs[s].n_tokens || QML_CAST(uint64_t, seqs[s].tok_offset) + seqs[s].n_tokens > p->n_all || seqs[s].slot >= p->n_slots)
            return QML_TENSOR_E_ARG;
    for (uint32_t s0 = 0; s0 < n_seqs; s0 += MAXS)
    {
        const uint32_t n = std::min<uint32_t>(MAXS, n_seqs - s0);
        ptab_t tab{};
        uint32_t maxn = 0;
        for (uint32_t s = 0; s < n; s++)
            tab.tok[s] = seqs[s0 + s].tok_offset, tab.len[s] = seqs[s0 + s].n_tokens, tab.slot[s] = seqs[s0 + s].slot,
            maxn = std::max(maxn, tab.len[s]);
        tab.seq0 = s0 * p->slot_dev_stride;
        // the rows first (they read the old history), then the history
        lookup_k<<<dim3(n, (p->ngram - 1) * p->heads, (maxn + k_rows - 1) / k_rows), 128, 0, st>>>(*p, tab, p->host ? p->host->ids_dev : nullptr);
        hist_k<<<1, MAXS, 0, st>>>(*p, tab, n);
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    // host gathering: the count, the host's copies of the rows (the stream waits for them), the rows into the output
    // (a host thread: the request, the wait and the copy of the rows, then the rows from the device buffer)
    const qml_tensor_ple_host_t * hp = p->host;
    if (hp && hp->thread)
    {
        const uint64_t bytes = n_rows * hp->table_nb1;
        raise_k<<<1, 1, 0, st>>>(hp->ids_dev, QML_CAST(int64_t, n_rows), hp->seq_dev, hp->flags_dev);
        wait_k<<<1, NT, 0, st>>>(hp->seq_dev, hp->flags_dev, QML_PTR_CAST(const uint32_t *, QML_PTR_CAST(const void *, hp->rows_dev)),
                                 QML_PTR_CAST(uint32_t *, QML_PTR_CAST(void *, hp->rows_buf)), bytes / 4);
        row_k<<<QML_CAST(unsigned, n_rows), 64, 0, st>>>(*p, hp->rows_buf);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if (hp && (QML_CAST(void, (count_k<<<1, 1, 0, st>>>(hp->ids_dev, QML_CAST(int64_t, n_rows)))), cudaGetLastError() != cudaSuccess ||
               cudaLaunchHostFunc(st, gather_rows, p->host) != cudaSuccess ||
               (QML_CAST(void, (row_k<<<QML_CAST(unsigned, n_rows), 64, 0, st>>>(*p, hp->rows_dev))), cudaGetLastError() != cudaSuccess)))
        return QML_TENSOR_E_CUDA;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_ple_gate
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_ple_gate(const qml_tensor_ple_t * p, cudaStream_t st)
{
    if (!p || p->kind != QML_TENSOR_PLE_NGRAM || !p->rows || !p->n || !p->E || !p->key || !p->query || !p->value || !p->u)
        return QML_TENSOR_E_ARG;
    gate_k<<<dim3(p->n, p->rows), NT, 0, st>>>(*p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_ple_host_start
//  in: h
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_ple_host_start(qml_tensor_ple_host_t * h)
{
    if (!h || h->thread || !h->ids || !h->rows || !h->max_rows || !h->table_nb1 || h->table_nb1 % 4)
        return QML_TENSOR_E_ARG;
    void * f = nullptr, * fd = nullptr, * sd = nullptr, * b = nullptr;
    if (cudaHostAlloc(&f, 8, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&fd, f, 0) != cudaSuccess ||
        cudaMalloc(&sd, 4) != cudaSuccess || cudaMemset(sd, 0, 4) != cudaSuccess || cudaMalloc(&b, h->max_rows * h->table_nb1) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
    {
        cudaGetLastError();
        cudaFreeHost(f), cudaFree(sd), cudaFree(b);
        return QML_TENSOR_E_CUDA;
    }
    std::memset(f, 0, 8);
    h->flags = QML_PTR_CAST(uint32_t *, f), h->flags_dev = QML_PTR_CAST(uint32_t *, fd), h->seq_dev = QML_PTR_CAST(uint32_t *, sd);
    h->rows_buf = QML_PTR_CAST(uint8_t *, b);
    pth_t * s = new pth_t;
    s->t = std::thread(pth_run, h, s);
    h->thread = s;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_ple_host_stop
//  in: h
// out: none
//------------------------------------------------------------
void qml_tensor_ple_host_stop(qml_tensor_ple_host_t * h)
{
    if (!h || !h->thread)
        return;
    pth_t * s = QML_PTR_CAST(pth_t *, h->thread);
    s->stop.store(true);
    s->t.join();
    delete s;
    cudaFreeHost(h->flags), cudaFree(h->seq_dev), cudaFree(h->rows_buf);
    h->thread = nullptr, h->flags = h->flags_dev = h->seq_dev = nullptr, h->rows_buf = nullptr;
}
