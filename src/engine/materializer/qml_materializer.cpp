// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_materializer.cpp — I-SKV / QTF -> slot span, and
// slot span -> QKVF for capture.
//
// Restore: every segment of the chosen chain prefix is read from the store
// (payload CRC checked), its header validated against the running engine
// (model, adapter, geometry, owner, token range) and copied into the slot's
// token rows (one contiguous copy per segment; padded rows when the pool's
// token stride is larger than the geometry's bytes per token). Whatever
// the chain does not cover is prefilled from the QTF in chunks. A segment
// that fails at run time ends the KV part there; the rest is prefilled, and
// qml_materialize_last reports what happened.
//
// At-rest codec (engine/materializer/qml_kv_codec.h): a capture under the INT8_ABSMAX codec stores each F16 token
// row as int8 values with an fp16 scale per head (about half the bytes); a restore reads each segment by the codec
// its header names (RAW and INT8 segments may follow each other in one chain), decodes INT8 rows on the copy
// workers into the pinned stages and uploads F16 rows. Compute stays F16. On a CUDA pool the codec runs on the GPU
// (qml_kv_codec_cuda.h): a capture encodes the slot rows in place and copies the encoded rows to the host, a restore
// copies encoded rows (CRC'd on the copy workers) to device stages and decodes them into the slot rows, so the
// PCIe bus also carries half the bytes; the CPU path stays for the host pool.

#include "engine/materializer/qml_materializer.h"
#include "common/qml_env.h"
#include "security/qml_secret.h"
#include "engine/kvsched/qml_kv_tier.h"
#include "engine/materializer/qml_kv_codec.h"
#include "engine/materializer/qml_kv_codec_cuda.h"
#include "engine/exec/qml_exec.h"
#include "security/qml_keyring.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : copy_pool_t — workers that copy one staging piece together: each copies its part and
//advances a CRC over it; the parts' CRCs are joined in order. Several threads also fault the store's map pages in
//parallel on a cold read.
//------------------------------------------------------------
struct copy_pool_t
{
    std::vector<std::thread>          th;                    // parts - 1 workers; the caller runs part 0
    int                               n_parts = 1;
    std::mutex                        run_mu;                // one job at a time: restores (engine thread) and captures (commit shards)
    std::mutex                        mu;
    std::condition_variable           cv, done_cv;
    const std::function<void(int)> *  job = nullptr;         // the running job (valid while run() runs)
    std::atomic<uint64_t>             round{ 0 };
    std::atomic<int>                  left{ 0 };
    std::atomic<bool>                 stop{ false };
    static constexpr int              k_spin_us = 300;      // a worker waits spinning this long before it sleeps

    //------------------------------------------------------------
    //Func : parts
    // out: parts of a job (workers + the caller)
    //------------------------------------------------------------
    int parts() const { return n_parts; }

    //------------------------------------------------------------
    //Func : start
    //workers that wait for the next job spinning for k_spin_us first (a restore hands a piece every 0.1 - 0.3 ms: the
    //condition variable's wake-up cost more than copying a 4 MiB chunk), then sleeping
    //  in: n — parts (n - 1 workers)
    // out: none
    //------------------------------------------------------------
    void start(int n)
    {
        n_parts = std::max(1, n);
        for (int i = 1; i < n_parts; i++)
            th.emplace_back([this, i] {
                uint64_t seen = 0;
                for (;;)
                {
                    const auto t0 = std::chrono::steady_clock::now();
                    while (round.load() == seen && !stop.load())
                    {
                        if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(k_spin_us))
                        {
                            std::unique_lock<std::mutex> g(mu);
                            cv.wait(g, [&] { return stop.load() || round.load() != seen; });
                            break;
                        }
                        std::this_thread::yield();
                    }
                    if (stop.load())
                        return;
                    seen = round.load();
                    (*job)(i);
                    if (left.fetch_sub(1) == 1)
                    {
                        std::lock_guard<std::mutex> g(mu);
                        done_cv.notify_one();
                    }
                }
            });
    }

    //------------------------------------------------------------
    //Func : run
    //  in: f — called once per part with its index (part 0 on the caller); returns when every call finished
    // out: none
    //------------------------------------------------------------
    void run(const std::function<void(int)> & f)
    {
        std::lock_guard<std::mutex> one(run_mu);
        job = &f;
        left.store(n_parts - 1);
        {
            std::lock_guard<std::mutex> g(mu);                 // a worker going to sleep sees the new round
            round.fetch_add(1);
        }
        cv.notify_all();
        f(0);
        const auto t0 = std::chrono::steady_clock::now();
        while (left.load() > 0 && std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(k_spin_us))
            std::this_thread::yield();
        if (left.load() > 0)
        {
            std::unique_lock<std::mutex> g(mu);
            done_cv.wait(g, [&] { return left.load() == 0; });
        }
        job = nullptr;
    }

    ~copy_pool_t()
    {
        {
            std::lock_guard<std::mutex> g(mu);
            stop.store(true);
        }
        cv.notify_all();
        for (std::thread & t : th)
            t.join();
    }
};
} // namespace

//------------------------------------------------------------
//Type : qml_materializer
//------------------------------------------------------------
static const int      k_stage_n = 8;
static const uint64_t k_stage_bytes = 4ull << 20;   // = LMDB chunk
static const uint64_t k_cap_bytes = 32ull << 20;    // capture on the GPU: rows per copy to the host
static const int      k_cap_n = 4;                  // captures at once (the commit topic's shard threads)

//------------------------------------------------------------
//Type : cap_set_t — the device and host buffers of captures: a capture takes one context for its whole run (the
//commit topic's shard threads capture several sessions at once), so no two captures share a buffer or a stream. The
//copies to the host go through the page-locked h, so they do not hold the driver's staging path that the engine
//thread's small copies of every pass need
//------------------------------------------------------------
struct cap_set_t
{
    struct ctx_t
    {
        cudaStream_t s = nullptr;
        void *       h = nullptr;   // page-locked, k_cap_bytes
        void *       d = nullptr;   // device, k_cap_bytes: encoded rows (INT8 on the GPU)
        bool         busy = false;
    };
    std::mutex              mu;
    std::condition_variable cv;
    ctx_t                   c[k_cap_n];
    int                     n = 0;  // contexts made

    //Func : take — waits for a free context
    //  in: none
    // out: its index
    int take()
    {
        std::unique_lock<std::mutex> g(mu);
        int i = -1;
        cv.wait(g, [&] {
            for (i = 0; i < n; i++)
                if (!c[i].busy)
                    return true;
            return false;
        });
        c[i].busy = true;
        return i;
    }

    //Func : give
    //  in: i — context from take
    // out: none
    void give(int i)
    {
        {
            std::lock_guard<std::mutex> g(mu);
            c[i].busy = false;
        }
        cv.notify_one();
    }
};

//------------------------------------------------------------
//Type : cap_hold_t — a context of cap_set_t for one capture, given back at scope end
//------------------------------------------------------------
struct cap_hold_t
{
    cap_set_t *        set;
    int                i;
    cap_set_t::ctx_t & c;

    explicit cap_hold_t(cap_set_t * s) : set(s), i(s->take()), c(s->c[i])
    {
    }

    ~cap_hold_t()
    {
        set->give(i);
    }
};

struct qml_materializer
{
    qml_store_t *     store;
    qml_backend_t *   be;
    qml_exec_t *      exec;
    qml_kv_pool_t *   pool;
    qml_kv_config_t   run;
    qml_mat_plan_t    last;
    uint32_t          prefill_chunk;
    bool              host;                   // CPU backend: KV pool in host memory, no stream or staging
    copy_pool_t *     cp;                     // copy workers (NULL: one thread)
    cudaStream_t      stream;                 // restore uploads
    void *            stage[k_stage_n];       // pinned staging ring
    cudaEvent_t       stage_ev[k_stage_n];    // upload of stage[i] finished
    struct qml_kv_l2 * l2;                    // L2 host tier, read before the store (zeroed at create)
    uint64_t          state_bytes;            // recurrent states per slot (0: no recurrent layer)
    std::vector<uint32_t> * groups;           // INT8_ABSMAX: heads of a token row (empty: KV not encodable)
    uint64_t          row_q;                  // INT8_ABSMAX: bytes of an encoded token row
    std::vector<uint8_t> * carry;             // INT8 restore: encoded bytes of rows not complete yet
    bool              gpu;                    // INT8 on the GPU (CUDA pool and the device buffers below)
    qml_kv_int8_cuda_t gt;                    // the groups on the device
    void *            d_stage[k_stage_n];     // device stages of encoded rows (restore), in step with stage[]
    cap_set_t *       caps;                   // capture contexts (NULL / none made: the pool's own copy, the CPU encodes)
    std::vector<uint8_t> * st_seg;            // states of the segment being read
    std::vector<uint8_t> * st_last;           // states at the end of the last segment that had them
    uint8_t           desc_fp[32];            // model description fingerprint (qml_materializer_set_desc)
    bool              has_desc;
};

namespace
{
//------------------------------------------------------------
//Func : stride_of
//  in: pool — span-layout KV pool
// out: bytes between token rows of the pool
//------------------------------------------------------------
uint64_t stride_of(const qml_kv_pool_t * pool)
{
    qml_kv_pool_stats_t s;
    qml_kv_pool_stats(pool, &s);
    return s.token_stride;
}

//------------------------------------------------------------
//Func : prefill
//forward of qtf tokens [from, to) in chunks, no logits
//  in: m — materializer; id — session; qtf — tokens; slot — span; from, to — index range
// out: QML_OK or the executor's error
//------------------------------------------------------------
qml_status_t prefill(qml_materializer * m, const qml_identity_t * id, const qml_qtf_view_t * qtf, uint32_t slot, uint32_t from,
                     uint32_t to)
{
    for (uint32_t p = from; p < to; p += m->prefill_chunk)
    {
        uint32_t n = std::min(m->prefill_chunk, to - p);
        qml_batch_seq_t sq;
        memset(&sq, 0, sizeof sq);
        sq.owner_hash = id->hash;
        sq.slot = QML_CAST(int32_t, slot);
        sq.pos0 = qtf->hdr->pos0 + QML_CAST(int32_t, p);
        sq.tok_offset = p;
        sq.n_tokens = n;
        sq.is_prefill = 1;
        qml_batch_t b = { qtf->token_id, &sq, n, 1, nullptr, 0, nullptr, 0, nullptr, nullptr };
        qml_status_t r = qml_exec_forward(m->exec, &b, nullptr);
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}
} // namespace

namespace
{
//------------------------------------------------------------
//Type : sink_t — state of one streamed segment
//------------------------------------------------------------
struct sink_t
{
    qml_materializer *         m = nullptr;
    const qml_identity_t *     id = nullptr;
    const qml_iskv_segment_t * row = nullptr;
    const qml_qtf_view_t *     qtf = nullptr;
    uint32_t                   slot = 0;
    std::vector<uint8_t>       hdr_bytes = std::vector<uint8_t>(sizeof(qml_qkvf_header_t));   // header + extensions (grown once the header
                                                                                            // gives their size; not memset)
    uint64_t                   hb = 0;          // header + extension bytes (0 until the header is in)
    uint32_t                   mm = 0;          // validation result of the header
    int                        cur = 0;
    uint64_t                   kv_bytes = 0;    // KV rows of the payload; the rest are recurrent states
    bool                       has_state = false;
    bool                       int8 = false;    // the payload's KV rows are INT8_ABSMAX
    uint64_t                   rows_done = 0;   // INT8: token rows decoded and uploaded
    uint64_t                   got = 0;         // bytes past the header received (must reach what the header gives)
};

//------------------------------------------------------------
//Func : par_copy
//copies n bytes, on the copy workers when the piece is large; with crc, the running CRC-32C advanced over the
//bytes in the same pass (the parts' states joined in order)
//  in: m — materializer; dst, src, n — copy; crc (in/out) — running state, NULL = no CRC
// out: none
//------------------------------------------------------------
void par_copy(qml_materializer * m, uint8_t * dst, const uint8_t * src, uint64_t n, uint32_t * crc)
{
    const qml_cpu_ops_t * ops = qml_cpu_ops();
    if (!m->cp || n < (1u << 20))
    {
        if (crc)
            *crc = ops->copy_crc32c(*crc, dst, src, n);
        else
            memcpy(dst, src, n);
        return;
    }
    const int T = m->cp->parts();
    const uint64_t per = (n / QML_CAST(uint64_t, T) + 4095) / 4096 * 4096;
    uint32_t part[64];
    m->cp->run([&](int i) {
        const uint64_t a = std::min(n, QML_CAST(uint64_t, i) * per), b = std::min(n, a + per);
        if (b <= a)
            part[i] = 0;
        else if (crc)
            part[i] = ops->copy_crc32c(0, dst + a, src + a, b - a);
        else
            memcpy(dst + a, src + a, b - a);
    });
    for (int i = 0; crc && i < T; i++)
    {
        const uint64_t a = std::min(n, QML_CAST(uint64_t, i) * per), b = std::min(n, a + per);
        *crc = qml_cpu_crc32c_combine(*crc, part[i], b - a);
    }
}

//------------------------------------------------------------
//Func : decode_rows
//INT8 rows to F16 rows on the copy workers (each takes a run of rows), with crc the payload CRC advanced over the
//encoded bytes in the same pass (the workers' CRCs joined in order)
//  in: m — materializer; src — encoded rows; n — rows; dst (out) — F16 rows, bytes_per_token apart
//  in: crc (in/out) — running state, NULL = none
// out: none
//------------------------------------------------------------
void decode_rows(qml_materializer * m, const uint8_t * src, uint32_t n, uint8_t * dst, uint32_t * crc)
{
    const qml_cpu_ops_t * ops = qml_cpu_ops();
    const uint64_t bpt = m->run.geom.bytes_per_token, rq = m->row_q;
    const uint32_t * w = m->groups->data(), ng = QML_CAST(uint32_t, m->groups->size());
    if (!m->cp || n < 2)
    {
        if (crc)
            *crc = ops->crc32c(*crc, src, QML_CAST(size_t, n) * rq);
        return qml_kv_int8_decode_rows(w, ng, src, n, dst, bpt);
    }
    const uint32_t T = QML_CAST(uint32_t, m->cp->parts()), per = (n + T - 1) / T;
    uint32_t part[64];
    m->cp->run([&](int i) {
        const uint32_t a = std::min(n, QML_CAST(uint32_t, i) * per), b = std::min(n, a + per);
        part[i] = b > a && crc ? ops->crc32c(0, src + QML_CAST(uint64_t, a) * rq, QML_CAST(size_t, b - a) * rq) : 0;
        if (b > a)
            qml_kv_int8_decode_rows(w, ng, src + QML_CAST(uint64_t, a) * rq, b - a, dst + QML_CAST(uint64_t, a) * bpt, bpt);
    });
    for (uint32_t i = 0; crc && i < T; i++)
    {
        const uint32_t a = std::min(n, i * per), b = std::min(n, a + per);
        *crc = qml_cpu_crc32c_combine(*crc, part[i], QML_CAST(uint64_t, b - a) * rq);
    }
}

//------------------------------------------------------------
//Func : put_rows
//decodes n encoded rows into the next pinned stage and uploads them to the slot after the rows done so far (host
//pool: decoded into the slot rows)
//  in: k — sink_t; src — encoded rows; n — rows (at most a stage); dst0 — slot offset of the segment's first row
//  in: crc (in/out) — running state, NULL = none (bytes already counted)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t put_rows(sink_t * k, const uint8_t * src, uint32_t n, uint64_t dst0, uint32_t * crc)
{
    qml_materializer * m = k->m;
    const uint64_t bpt = m->run.geom.bytes_per_token, at_slot = dst0 + k->rows_done * bpt;
    if (m->gpu)
    {
        // encoded rows: pinned stage (CRC on the copy workers) -> device stage -> decoded into the slot rows
        const int i = k->cur;
        if (cudaEventSynchronize(m->stage_ev[i]) != cudaSuccess)
            return QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO);
        const uint64_t nb = QML_CAST(uint64_t, n) * m->row_q;
        par_copy(m, QML_PTR_CAST(uint8_t *, m->stage[i]), src, nb, crc);
        void * dst = nullptr;
        qml_status_t r = qml_kv_pool_dev_rows(m->pool, k->slot, QML_CAST(uint32_t, QML_CAST(uint64_t, k->row->pos0) + k->rows_done), n, 1, &dst);
        if (r != QML_OK)
            return r;
        if (cudaMemcpyAsync(m->d_stage[i], m->stage[i], nb, cudaMemcpyHostToDevice, m->stream) != cudaSuccess ||
            qml_kv_int8_cuda_decode(&m->gt, m->d_stage[i], n, dst, bpt, m->stream) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO), "kv int8 decode: %s", cudaGetErrorString(cudaGetLastError()));
        cudaEventRecord(m->stage_ev[i], m->stream);
        k->cur = (i + 1) % k_stage_n;
        k->rows_done += n;
        return QML_OK;
    }
    if (m->host)
    {
        qml_kv_slot_info_t si;
        qml_kv_pool_slot_info(m->pool, k->slot, &si);
        decode_rows(m, src, n, QML_PTR_CAST(uint8_t *, si.base) + at_slot, crc);
    }
    else
    {
        const int i = k->cur;
        if (cudaEventSynchronize(m->stage_ev[i]) != cudaSuccess)
            return QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO);
        decode_rows(m, src, n, QML_PTR_CAST(uint8_t *, m->stage[i]), crc);
        qml_status_t r = qml_kv_pool_write_bytes(m->pool, k->slot, at_slot, m->stage[i], QML_CAST(uint64_t, n) * bpt, m->stream);
        if (r != QML_OK)
            return r;
        cudaEventRecord(m->stage_ev[i], m->stream);
        k->cur = (i + 1) % k_stage_n;
    }
    k->rows_done += n;
    return QML_OK;
}

//------------------------------------------------------------
//Func : sink_int8
//encoded KV bytes of an INT8 segment, in order: a row cut by the end of the previous piece is completed in the carry
//buffer; whole rows are decoded straight from the piece, a stage at a time; what is left of a row waits in the carry
//buffer. With crc, the payload CRC advances over the stored bytes in order.
//  in: k — sink_t; p, at — KV bytes of the piece; dst0 — slot offset of the segment's first row
//  in: crc (in/out) — running state, NULL = none
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t sink_int8(sink_t * k, const uint8_t * p, uint64_t at, uint64_t dst0, uint32_t * crc)
{
    qml_materializer * m = k->m;
    const qml_cpu_ops_t * ops = qml_cpu_ops();
    const uint64_t bpt = m->run.geom.bytes_per_token, rq = m->row_q;
    const uint64_t per_stage = std::max<uint64_t>(1, k_stage_bytes / (m->gpu ? rq : bpt));   // rows per upload
    std::vector<uint8_t> & c = *m->carry;
    auto keep = [&](const uint8_t * src, uint64_t n) {
        const size_t old = c.size();
        c.resize(old + n);
        if (crc)
            *crc = ops->copy_crc32c(*crc, c.data() + old, src, n);
        else
            memcpy(c.data() + old, src, n);
    };
    uint64_t off = 0;
    if (!c.empty())
    {
        const uint64_t take = std::min(at, rq - c.size());
        keep(p, take);
        off = take;
        if (c.size() < rq)
            return QML_OK;
        qml_status_t r = put_rows(k, c.data(), 1, dst0, nullptr);
        c.clear();
        if (r != QML_OK)
            return r;
    }
    while (at - off >= rq)
    {
        const uint32_t n = QML_CAST(uint32_t, std::min(per_stage, (at - off) / rq));
        qml_status_t r = put_rows(k, p + off, n, dst0, crc);
        if (r != QML_OK)
            return r;
        off += QML_CAST(uint64_t, n) * rq;
    }
    if (off < at)
        keep(p + off, at - off);
    return QML_OK;
}

//------------------------------------------------------------
//Func : sink_piece
//header: collected and validated (owner, model, adapter, geometry, token range);
//KV rows: copied into the next pinned stage (copy workers) and uploaded asynchronously to the slot rows of the
//segment (host pool: copied into the slot rows); recurrent states after the KV rows: to a host buffer, loaded
//once the chain is read. With crc, the payload CRC advances over every byte in order as it is copied.
//  in: k — sink_t; p, bytes — piece; offset — in the stored image; crc (in/out) — running state, NULL = none
// out: QML_OK, QML_ERR_MISMATCH (header refused: stop), QML_ERR_IO
//------------------------------------------------------------
qml_status_t sink_piece(sink_t * k, const uint8_t * p, uint64_t bytes, uint64_t offset, uint32_t * crc)
{
    qml_materializer * m = k->m;
    const qml_cpu_ops_t * ops = qml_cpu_ops();
    const uint64_t h1 = sizeof(qml_qkvf_header_t);
    // the header, then (QML_QKVF_FLAG_DESC) its extension: both kept in hdr_bytes, checked once whole
    while (bytes && offset < (k->hb ? k->hb : h1))
    {
        const uint64_t end = k->hb ? k->hb : h1;
        uint64_t take = std::min(bytes, end - offset);
        if (crc)
            *crc = ops->copy_crc32c(*crc, k->hdr_bytes.data() + offset, p, take);
        else
            memcpy(k->hdr_bytes.data() + offset, p, take);
        p += take;
        bytes -= take;
        offset += take;
        const qml_qkvf_header_t * h = QML_PTR_CAST(const qml_qkvf_header_t *, k->hdr_bytes.data());
        if (!k->hb && offset == h1)
        {
            k->hb = h1 + qml_qkvf_ext_bytes(h);
            if (k->hb > QML_ENC_PLAIN_CHUNK)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_FORMAT), "segment header extensions of %llu bytes",
                                     QML_CAST(unsigned long long, k->hb));
            k->hdr_bytes.resize(k->hb);
            h = QML_PTR_CAST(const qml_qkvf_header_t *, k->hdr_bytes.data());
        }
        if (k->hb && offset == k->hb)
        {
            const uint64_t ext = k->hb - h1;
            k->mm = qml_validate_segment(k->row, h, &m->run, k->id, INT64_MAX, k->qtf);
            if ((h->flags & QML_QKVF_FLAG_DESC) && m->has_desc && memcmp((QML_PTR_CAST(const qml_qkvf_desc_ext_t *, k->hdr_bytes.data() + h1))->desc_fp, m->desc_fp, 32) != 0)
                k->mm |= QML_MM_DESC;
            k->int8 = h->config.codec == QML_KV_CODEC_INT8_ABSMAX && m->row_q;
            k->kv_bytes = QML_CAST(uint64_t, h->n_tokens) * (k->int8 ? m->row_q : m->run.geom.bytes_per_token);
            k->has_state = (h->flags & QML_QKVF_FLAG_STATE) != 0;
            m->carry->clear();
            if (h->magic != QML_QKVF_MAGIC || (h->config.codec != QML_KV_CODEC_RAW && !k->int8) ||
                h->payload_bytes != ext + k->kv_bytes + (k->has_state ? m->state_bytes : 0) || (k->has_state && !m->state_bytes))
                k->mm |= QML_MM_GEOMETRY;
            if (k->mm)
                return QML_ERR_MISMATCH;
            if (k->has_state)
                m->st_seg->resize(m->state_bytes);
        }
    }
    if (!bytes)
        return QML_OK;
    // the piece: KV rows, then (past kv_bytes) recurrent states; nothing past what the header gives (qml_qkvf_route)
    uint64_t at = 0, so = 0, sn = 0;
    qml_status_t rr = qml_qkvf_route(offset - k->hb, bytes, k->kv_bytes, k->has_state ? m->state_bytes : 0, &at, &so, &sn);
    if (rr != QML_OK)
        return rr;
    k->got += bytes;
    const uint64_t dst0 = QML_CAST(uint64_t, k->row->pos0) * m->run.geom.bytes_per_token;   // stride == bytes per token here
    const uint8_t * st = p + at;                          // the piece's state bytes start after its KV bytes
    if (k->int8 && at)
    {
        qml_status_t ri = sink_int8(k, p, at, dst0, crc);
        if (ri != QML_OK)
            return ri;
        at = 0;                                           // the KV bytes are taken; states follow below
    }
    if (m->host && at)
    {
        // host pool: the KV bytes go straight into the slot rows
        qml_kv_slot_info_t si;
        qml_kv_pool_slot_info(m->pool, k->slot, &si);
        par_copy(m, QML_PTR_CAST(uint8_t *, si.base) + dst0 + (offset - k->hb), p, at, crc);
    }
    for (uint64_t done = 0; !m->host && done < at;)
    {
        uint64_t take = std::min(at - done, k_stage_bytes);
        int i = k->cur;
        if (cudaEventSynchronize(m->stage_ev[i]) != cudaSuccess)
            return QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO);
        par_copy(m, QML_PTR_CAST(uint8_t *, m->stage[i]), p + done, take, crc);
        qml_status_t r = qml_kv_pool_write_bytes(m->pool, k->slot, dst0 + (offset - k->hb) + done, m->stage[i], take, m->stream);
        if (r != QML_OK)
            return r;
        cudaEventRecord(m->stage_ev[i], m->stream);
        k->cur = (i + 1) % k_stage_n;
        done += take;
    }
    if (sn)
    {
        if (crc)
            *crc = ops->copy_crc32c(*crc, m->st_seg->data() + so, st, sn);
        else
            memcpy(m->st_seg->data() + so, st, sn);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : stream_sink
//  in: user — sink_t; data, bytes — piece; offset — in the stored image
// out: see sink_piece (no CRC: the L2 tier, the store checks its own)
//------------------------------------------------------------
qml_status_t stream_sink(void * user, const void * data, uint64_t bytes, uint64_t offset)
{
    return sink_piece(QML_PTR_CAST(sink_t *, user), QML_PTR_CAST(const uint8_t *, data), bytes, offset, nullptr);
}

//------------------------------------------------------------
//Func : stream_sink_crc
//  in: user — sink_t; data, bytes — piece; offset — in the stored image; crc (in/out) — running payload CRC
// out: see sink_piece
//------------------------------------------------------------
qml_status_t stream_sink_crc(void * user, const void * data, uint64_t bytes, uint64_t offset, uint32_t * crc)
{
    return sink_piece(QML_PTR_CAST(sink_t *, user), QML_PTR_CAST(const uint8_t *, data), bytes, offset, crc);
}
} // namespace

//------------------------------------------------------------
//Func : qml_kv_config_make
//KV configuration of a running engine (what stored KV must match)
//  in: m — model; dtype_k, dtype_v — KV types; codec — at-rest codec
//  in: out (out) — configuration
// out: QML_OK, QML_ERR_UNSUPPORTED (geometry)
//------------------------------------------------------------
qml_status_t qml_kv_config_make(const qml_model_base_t * m, qml_dtype_t dtype_k, qml_dtype_t dtype_v, qml_kv_codec_t codec,
                                qml_kv_config_t * out)
{
    memset(out, 0, sizeof *out);
    qml_status_t r = qml_qkvf_geometry_from(&m->hparams, dtype_k, dtype_v, &out->geom);
    // Mistral 5: each layer's indexer key after its V row (qml_kv_layer_t.idx_bytes): idx_head_dim e4m3 values and their scale
    // f32, padded to 16 bytes. By the architecture: Qwen4 and DeepSeek-V4.1 have an indexer too and keep their rows
    if (r == QML_OK && m->arch == QML_ARCH_MISTRAL5 && m->hparams.idx_n_head)
        out->geom.bytes_per_token += QML_CAST(uint64_t, out->geom.n_layer) * ((QML_CAST(uint64_t, m->hparams.idx_head_dim) + 4 + 15) / 16 * 16);
    memcpy(out->model_fp, m->fingerprint, sizeof out->model_fp);
    out->codec = QML_CAST(uint16_t, codec);
    return r;
}

//------------------------------------------------------------
//Func : qml_materializer_create
//creates the materializer
//  in: store — segment payloads; be — backend; exec — executor used to prefill
//  in: run — KV config of the running engine
//  in: out (out) — materializer
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_materializer_create(qml_store_t * store, qml_backend_t * be, struct qml_exec * exec,
                                     const qml_kv_config_t * run, qml_materializer_t ** out)
{
    qml_materializer * m = new qml_materializer;
    memset(m, 0, sizeof *m);
    m->store = store;
    m->be = be;
    m->exec = exec;
    m->pool = qml_exec_pool(exec);
    m->run = *run;
    m->prefill_chunk = 2048;
    m->state_bytes = qml_exec_state_bytes(exec);
    m->st_seg = new std::vector<uint8_t>();
    m->st_last = new std::vector<uint8_t>();
    m->host = be->kind == QML_BACKEND_CPU;
    // INT8_ABSMAX: the heads of a token row (F16 KV only, and a row that fits one stage); segments of that codec are
    // read whatever this engine stores. Captures fall back to RAW when the KV is not encodable
    m->groups = new std::vector<uint32_t>(qml_kv_int8_groups(&run->geom, nullptr, 0));
    m->carry = new std::vector<uint8_t>();
    if (!m->groups->empty() && run->geom.bytes_per_token <= k_stage_bytes &&
        qml_kv_int8_groups(&run->geom, m->groups->data(), QML_CAST(uint32_t, m->groups->size())) == m->groups->size())
        m->row_q = qml_kv_int8_row_bytes(m->groups->data(), QML_CAST(uint32_t, m->groups->size()));
    else
        m->groups->clear();
    if (m->run.codec == QML_KV_CODEC_INT8_ABSMAX && !m->row_q)
    {
        qml_log(QML_LOG_WARN, "materializer", "KV store codec int8: KV of this model is not F16 rows (dtype %u / %u): stored RAW",
                run->geom.dtype_k, run->geom.dtype_v);
        m->run.codec = QML_KV_CODEC_RAW;
    }
    // copy workers: QML_RESTORE_THREADS, default 2/3 of the hardware threads, 2 to 8 (8 reach the
    // 4090's upload rate, one thread does not)
    const char * rt = qml_env_get(QML_ENV_RESTORE_THREADS);
    const int nt = std::min(64, rt ? atoi(rt) : QML_CAST(int, std::min(8u, std::max(2u, std::thread::hardware_concurrency() * 2 / 3))));
    if (nt > 1)
    {
        m->cp = new copy_pool_t;
        m->cp->start(nt);
    }
    if (m->host)
    {
        *out = m;
        return QML_OK;
    }
    if (cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking) != cudaSuccess)
        return QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO);
    m->caps = new cap_set_t;
    for (int i = 0; i < k_cap_n; i++)
    {
        cap_set_t::ctx_t & c = m->caps->c[i];
        if (cudaStreamCreateWithFlags(&c.s, cudaStreamNonBlocking) != cudaSuccess)
        {
            c.s = nullptr;
            break;
        }
        if (cudaHostAlloc(&c.h, k_cap_bytes, cudaHostAllocDefault) != cudaSuccess)
        {
            c.h = nullptr;
            break;
        }
        qml_mem_nodump(c.h, k_cap_bytes);                            // captured KV passes here
        m->caps->n = i + 1;
    }
    for (int i = 0; i < k_stage_n; i++)
    {
        if (cudaHostAlloc(&m->stage[i], k_stage_bytes, cudaHostAllocDefault) == cudaSuccess)
            qml_mem_nodump(m->stage[i], k_stage_bytes);              // restored KV passes here
        else
            return QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_NO_MEMORY);
        cudaEventCreateWithFlags(&m->stage_ev[i], cudaEventDisableTiming);
    }
    // INT8 on the GPU: the group table and device buffers; without them the CPU path
    if (m->row_q)
    {
        const uint32_t ng = QML_CAST(uint32_t, m->groups->size());
        std::vector<uint32_t> off(ng);
        uint64_t v = 0;
        for (uint32_t i = 0; i < ng; i++)
        {
            off[i] = QML_CAST(uint32_t, v);
            v += (*m->groups)[i];
        }
        uint32_t * d_off = nullptr, * d_wid = nullptr;
        bool ok = cudaMalloc(&d_off, ng * 4) == cudaSuccess && cudaMalloc(&d_wid, ng * 4) == cudaSuccess &&
                  cudaMemcpy(d_off, off.data(), ng * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_wid, m->groups->data(), ng * 4, cudaMemcpyHostToDevice) == cudaSuccess && m->caps->n > 0;
        for (int i = 0; ok && i < m->caps->n; i++)
            ok = cudaMalloc(&m->caps->c[i].d, k_cap_bytes) == cudaSuccess;
        for (int i = 0; ok && i < k_stage_n; i++)
            ok = cudaMalloc(&m->d_stage[i], k_stage_bytes) == cudaSuccess;
        m->gt.off = d_off;
        m->gt.wid = d_wid;
        m->gt.n_groups = ng;
        m->gt.vals = v;
        m->gpu = ok && !qml_env_flag(QML_ENV_KV_INT8_CPU, 0);             // QML_KV_INT8_CPU=1: the CPU path (comparison)
        if (!ok)
            qml_log(QML_LOG_WARN, "materializer", "KV int8 on the GPU: device buffers not allocated, the CPU encodes / decodes");
    }
    *out = m;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_materializer_destroy
//frees the materializer
//  in: m (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_materializer_destroy(qml_materializer_t * m)
{
    if (!m)
        return;
    if (m->stream)
        cudaStreamSynchronize(m->stream);
    for (int i = 0; i < k_stage_n; i++)
    {
        if (m->stage[i]) cudaFreeHost(m->stage[i]);
        if (m->stage_ev[i]) cudaEventDestroy(m->stage_ev[i]);
    }
    if (m->stream)
        cudaStreamDestroy(m->stream);
    for (int i = 0; i < k_stage_n; i++)
        if (m->d_stage[i])
            cudaFree(m->d_stage[i]);
    for (int i = 0; m->caps && i < k_cap_n; i++)
    {
        cap_set_t::ctx_t & c = m->caps->c[i];
        if (c.s)
        {
            cudaStreamSynchronize(c.s);
            cudaStreamDestroy(c.s);
        }
        if (c.h)
            cudaFreeHost(c.h);
        if (c.d)
            cudaFree(c.d);
    }
    delete m->caps;
    if (m->gt.off)
        cudaFree(QML_CONST_CAST(uint32_t *, m->gt.off));
    if (m->gt.wid)
        cudaFree(QML_CONST_CAST(uint32_t *, m->gt.wid));
    delete m->cp;
    delete m->st_seg;
    delete m->st_last;
    delete m->groups;
    delete m->carry;
    delete m;
}

//------------------------------------------------------------
//Func : qml_materialize_plan
//chooses the path for a session without moving any KV: the longest chain
//prefix whose rows validate (owner, STALE, version, token digest)
//  in: m — materializer; id — session; session_version — current version
//  in: chain — READY chain; qtf — live token log
//  in: out (out) — plan
// out: QML_OK
//------------------------------------------------------------
qml_status_t qml_materialize_plan(qml_materializer_t * m, const qml_identity_t * id, int64_t session_version,
                                  const qml_iskv_chain_t * chain, const qml_qtf_view_t * qtf, qml_mat_plan_t * out)
{
    memset(out, 0, sizeof *out);
    uint32_t covered = 0;
    for (uint32_t i = 0; chain && i < chain->n_segs; i++)
    {
        const qml_iskv_segment_t & s = chain->segs[i];
        uint32_t start = s.kind == QML_SEG_CHECKPOINT ? 0 : covered;
        uint32_t mm = qml_validate_segment(&s, nullptr, &m->run, id, session_version, qtf);
        if (QML_CAST(uint32_t, s.pos0) != start)
            mm |= QML_MM_TOKENS;
        if (mm)
        {
            out->mismatch |= mm;
            break;
        }
        if (s.kind == QML_SEG_CHECKPOINT)
            out->n_segs = 0;                     // a checkpoint replaces everything before it
        covered = QML_CAST(uint32_t, s.pos0) + s.n_tokens;
        out->n_segs = i + 1;
        out->source_tier = QML_TIER_L3;
    }
    out->n_from_kv = covered;
    out->n_prefill = qtf->hdr->n_tokens - covered;
    out->path = covered == qtf->hdr->n_tokens && covered ? QML_RESTORE_USE : covered ? QML_RESTORE_PREFIX : QML_RESTORE_REBUILD;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_materialize_run
//executes a plan into the slot span, then prefills the tail and checks the
//engine truth (the slot covers exactly the QTF)
//  in: m — materializer; id — session; plan — from qml_materialize_plan
//  in: chain — the same chain; qtf — live token log; slot — bound span
// out: QML_OK, QML_ERR_MISMATCH (state discarded, caller rebuilds), executor / store errors
//------------------------------------------------------------
qml_status_t qml_materialize_run(qml_materializer_t * m, const qml_identity_t * id, const qml_mat_plan_t * plan,
                                 const qml_iskv_chain_t * chain, const qml_qtf_view_t * qtf, uint32_t slot)
{
    m->last = *plan;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t n_tok = qtf->hdr->n_tokens;
    const uint64_t bpt = m->run.geom.bytes_per_token, stride = stride_of(m->pool);
    uint32_t done = 0, state_end = 0;                      // state_end: end of the last segment with recurrent states
    std::vector<uint8_t> padded;
    // streaming: LMDB chunks -> pinned stages -> async uploads (rows are contiguous when the stride is the row size)
    for (uint32_t i = 0; stride == bpt && plan->path != QML_RESTORE_REBUILD && i < plan->n_segs; i++)
    {
        const qml_iskv_segment_t & want = chain->segs[i];
        qml_status_t r = qml_kv_pool_reserve(m->pool, slot, QML_CAST(uint32_t, want.pos0) + want.n_tokens);
        if (r != QML_OK)
            return r;
        qml_iskv_segment_t row;
        sink_t k;
        k.m = m;
        k.id = id;
        k.row = &want;
        k.qtf = qtf;
        k.slot = slot;
        r = qml_kv_l2_read(m->l2, &want.key, stream_sink, &k);          // L2 host tier first
        if (r == QML_EMPTY)
            r = m->store->ops->seg_read_crc(m->store, &want.key, &row, stream_sink_crc, &k);
        if (m->stream)
            cudaStreamSynchronize(m->stream);
        // the whole image arrived: its header, then exactly the rows and states it gives (a shorter stored image
        // would leave rows of the slot unwritten)
        if (r == QML_OK && ((QML_PTR_CAST(const qml_qkvf_header_t *, k.hdr_bytes.data()))->magic != QML_QKVF_MAGIC ||
                            k.got != k.kv_bytes + (k.has_state ? m->state_bytes : 0)))
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_INTEGRITY), "segment %u: %llu of %llu bytes",
                              want.key.seg_id, QML_CAST(unsigned long long, k.got),
                              QML_CAST(unsigned long long, k.kv_bytes + (k.has_state ? m->state_bytes : 0)));
        if (r != QML_OK)
        {
            m->last.mismatch |= k.mm ? k.mm : QML_MM_INTEGRITY;   // rows written so far are overwritten by the prefill
            break;
        }
        done = QML_CAST(uint32_t, want.pos0) + want.n_tokens;
        if (k.has_state)
        {
            m->st_last->swap(*m->st_seg);
            state_end = done;
        }
    }
    for (uint32_t i = 0; stride != bpt && plan->path != QML_RESTORE_REBUILD && i < plan->n_segs; i++)
    {
        qml_iskv_segment_t row;
        void * buf = nullptr;
        qml_status_t r = m->store->ops->seg_get(m->store, &chain->segs[i].key, &row, &buf);
        if (r != QML_OK)
        {
            m->last.mismatch |= QML_MM_INTEGRITY;
            free(buf);
            break;
        }
        const qml_qkvf_header_t * hdr = QML_PTR_CAST(const qml_qkvf_header_t *, buf);
        uint32_t mm = qml_validate_segment(&row, hdr, &m->run, id, INT64_MAX, qtf);
        if (mm)
        {
            m->last.mismatch |= mm;
            free(buf);
            break;
        }
        const uint64_t ext = qml_qkvf_ext_bytes(hdr);
        if ((hdr->flags & QML_QKVF_FLAG_DESC) && m->has_desc &&
            memcmp((QML_PTR_CAST(const qml_qkvf_desc_ext_t *, QML_PTR_CAST(const uint8_t *, buf) + sizeof *hdr))->desc_fp, m->desc_fp, 32) != 0)
        {
            m->last.mismatch |= QML_MM_DESC;
            free(buf);
            break;
        }
        const uint8_t * rows = QML_PTR_CAST(const uint8_t *, buf) + sizeof *hdr + ext;
        const bool has_state = (hdr->flags & QML_QKVF_FLAG_STATE) != 0;
        const bool int8 = hdr->config.codec == QML_KV_CODEC_INT8_ABSMAX && m->row_q;
        if ((hdr->config.codec != QML_KV_CODEC_RAW && !int8) ||
            hdr->payload_bytes != ext + QML_CAST(uint64_t, hdr->n_tokens) * (int8 ? m->row_q : bpt) + (has_state ? m->state_bytes : 0) ||
            (has_state && !m->state_bytes))
        {
            m->last.mismatch |= QML_MM_GEOMETRY;
            free(buf);
            break;
        }
        std::vector<uint8_t> raw;
        if (int8)
        {
            // INT8 rows decoded to F16 (states after them as they are)
            raw.resize(QML_CAST(size_t, hdr->n_tokens) * bpt + (has_state ? m->state_bytes : 0));
            if (qml_kv_codec_decode(hdr, rows, raw.data(), raw.size()) != QML_OK)
            {
                m->last.mismatch |= QML_MM_GEOMETRY;
                free(buf);
                break;
            }
            rows = raw.data();
        }
        if (has_state)
            m->st_last->assign(rows + QML_CAST(size_t, hdr->n_tokens) * bpt, rows + QML_CAST(size_t, hdr->n_tokens) * bpt + m->state_bytes);
        uint32_t end = QML_CAST(uint32_t, row.pos0) + row.n_tokens;
        r = qml_kv_pool_reserve(m->pool, slot, end);
        if (r == QML_OK && stride == bpt)
            r = qml_kv_pool_copy_in(m->pool, slot, QML_CAST(uint32_t, row.pos0), row.n_tokens, rows, nullptr);
        else if (r == QML_OK)
        {
            padded.assign(QML_CAST(size_t, row.n_tokens) * stride, 0);
            for (uint32_t t = 0; t < row.n_tokens; t++)
                memcpy(padded.data() + QML_CAST(size_t, t) * stride, rows + QML_CAST(size_t, t) * bpt, bpt);
            r = qml_kv_pool_copy_in(m->pool, slot, QML_CAST(uint32_t, row.pos0), row.n_tokens, padded.data(), nullptr);
        }
        free(buf);
        if (r != QML_OK)
            return r;
        done = end;
        if (has_state)
            state_end = end;
    }
    // recurrent layers: the KV rows are usable up to the last segment that carries the states at its
    // end (they continue from there); without such a segment everything is computed from position 0
    if (m->state_bytes && done)
    {
        done = state_end;
        if (done && qml_exec_state_load(m->exec, slot, m->st_last->data(), m->state_bytes, qtf->hdr->pos0 + QML_CAST(int32_t, done), id->hash) != QML_OK)
            done = 0;
    }
    const auto t1 = std::chrono::steady_clock::now();
    // the caller's pass computes rows done .. n_tok. With states and nothing restored, also from 0: the caller's prefill
    // stops at the system prefix end and keeps the states there (start_request: pfx_stop), which a prefill from here never
    // did, so a session that came back without stored states (an import, a capture without states) never had them and
    // TAWT could not archive it ahead (DeepSeek-V4.1 the memory test 20K: the cut came with a question, 16,432 rows computed
    // again within it and its fact neither in the context nor recalled)
    const bool tail = plan->leave_tail && (done || m->state_bytes) && done < n_tok;
    qml_status_t r = tail ? QML_OK : prefill(m, id, qtf, slot, done, n_tok);
    if (r != QML_OK)
        return r;
    m->last.us_kv = QML_CAST(uint32_t, std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    m->last.us_prefill = QML_CAST(uint32_t, std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t1).count());
    m->last.n_from_kv = done;
    m->last.n_prefill = tail ? 0 : n_tok - done;
    m->last.leave_tail = tail ? 1 : 0;
    m->last.path = done == n_tok && done ? QML_RESTORE_USE : done ? QML_RESTORE_PREFIX : QML_RESTORE_REBUILD;
    return tail ? QML_OK : qml_validate_engine_truth(n_tok, qtf);
}

//------------------------------------------------------------
//Func : capture_int8
//the slot rows [pos0, pos0 + n) as INT8_ABSMAX rows: on the GPU in pieces of 16 MiB moved out by the copy workers,
//otherwise read from the pool in pieces of about 64 MiB and encoded on the copy workers
//  in: m — materializer; slot; pos0, n — rows; stride — pool token stride; dst (out) — n encoded rows
// out: QML_OK, QML_ERR_NO_MEMORY, pool errors
//------------------------------------------------------------
static qml_status_t capture_int8(qml_materializer * m, uint32_t slot, uint32_t pos0, uint32_t n, uint64_t stride, uint8_t * dst)
{
    if (m->gpu)
    {
        // on the GPU: the slot rows encoded in place, the encoded rows copied to the host through the page-locked buffer in
        // two halves (the next piece is encoded and comes from the GPU while the copy workers move the last one out). One
        // thread moving the pieces one after the other ran at ~4 GB/s (B200 38K-token checkpoint 1.9 GB: 465 ms), most of
        // it the first touch of the image's pages
        cap_hold_t c(m->caps);
        const uint64_t half = k_cap_bytes / 2;
        const bool two = m->row_q <= half;
        const uint32_t per = QML_CAST(uint32_t, std::max<uint64_t>(1, (two ? half : k_cap_bytes) / m->row_q));
        auto issue = [&](uint32_t t, int b) -> qml_status_t {
            const uint32_t k = std::min(per, n - t);
            const uint64_t o = two ? QML_CAST(uint64_t, b) * half : 0;
            void * src = nullptr;
            qml_status_t r = qml_kv_pool_dev_rows(m->pool, slot, pos0 + t, k, 0, &src);
            if (r != QML_OK)
                return r;
            if (qml_kv_int8_cuda_encode(&m->gt, src, stride, k, QML_PTR_CAST(uint8_t *, c.c.d) + o, c.c.s) != 0 ||
                cudaMemcpyAsync(QML_PTR_CAST(uint8_t *, c.c.h) + o, QML_PTR_CAST(uint8_t *, c.c.d) + o, QML_CAST(uint64_t, k) * m->row_q, cudaMemcpyDeviceToHost, c.c.s) !=
                    cudaSuccess)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO), "kv int8 encode: %s", cudaGetErrorString(cudaGetLastError()));
            return QML_OK;
        };
        qml_status_t r = n ? issue(0, 0) : QML_OK;
        for (uint32_t t = 0, b = 0; r == QML_OK && t < n; t += per, b ^= 1)
        {
            if (cudaStreamSynchronize(c.c.s) != cudaSuccess)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO), "kv int8 encode: %s", cudaGetErrorString(cudaGetLastError()));
            const uint32_t k = std::min(per, n - t);
            if (two && t + per < n && (r = issue(t + per, QML_CAST(int, b ^ 1))) != QML_OK)
                return r;
            par_copy(m, dst + QML_CAST(uint64_t, t) * m->row_q, QML_PTR_CAST(const uint8_t *, c.c.h) + (two ? QML_CAST(uint64_t, b) * half : 0), QML_CAST(uint64_t, k) * m->row_q,
                     nullptr);
            if (!two && t + per < n)
                r = issue(t + per, 0);
        }
        return r;
    }
    const uint32_t per = QML_CAST(uint32_t, std::max<uint64_t>(1, (64ull << 20) / stride));
    uint8_t * tmp = QML_PTR_CAST(uint8_t *, qml_alloc_nodump(QML_CAST(size_t, std::min(n, per)) * stride));   // plaintext KV: not in core dumps
    if (!tmp)
        return QML_ERR_NO_MEMORY;
    const uint32_t * w = m->groups->data(), ng = QML_CAST(uint32_t, m->groups->size());
    qml_status_t r = QML_OK;
    for (uint32_t t = 0; r == QML_OK && t < n; t += per)
    {
        const uint32_t k = std::min(per, n - t);
        r = qml_kv_pool_copy_out(m->pool, slot, pos0 + t, k, tmp, nullptr);
        if (r != QML_OK)
            break;
        uint8_t * d = dst + QML_CAST(uint64_t, t) * m->row_q;
        if (!m->cp || k < 2)
            qml_kv_int8_encode_rows(w, ng, tmp, stride, k, d);
        else
        {
            const uint32_t T = QML_CAST(uint32_t, m->cp->parts()), each = (k + T - 1) / T;
            m->cp->run([&](int i) {
                const uint32_t a = std::min(k, QML_CAST(uint32_t, i) * each), b = std::min(k, a + each);
                if (b > a)
                    qml_kv_int8_encode_rows(w, ng, tmp + QML_CAST(uint64_t, a) * stride, stride, b - a, d + QML_CAST(uint64_t, a) * m->row_q);
            });
        }
    }
    free(tmp);
    return r;
}

//------------------------------------------------------------
//Func : capture_raw
//the slot rows [pos0, pos0 + n) as they are (bpt bytes each): on a CUDA pool through a capture context's page-locked
//buffer in pieces of about 32 MiB, otherwise the pool's own copy
//  in: m — materializer; slot; pos0, n — rows; stride — pool token stride; bpt — row bytes; dst (out) — n rows
// out: QML_OK, QML_ERR_NO_MEMORY, pool errors
//------------------------------------------------------------
static qml_status_t capture_raw(qml_materializer * m, uint32_t slot, uint32_t pos0, uint32_t n, uint64_t stride, uint64_t bpt, uint8_t * dst)
{
    // a pool split over GPUs (qml_serve --gpus) has no one device address for a token's rows (qml_kv_pool_dev_rows refuses):
    // its rows come by qml_kv_pool_copy_out, which takes each GPU's bytes from its own pool. Before, every capture of such a
    // pool failed and no session's KV was stored (Ergo on 2 x B200: every restore a REBUILD)
    void * one = nullptr;
    if (!m->host && m->caps && m->caps->n > 0 && stride <= k_cap_bytes && qml_kv_pool_dev_rows(m->pool, slot, pos0, 0, 0, &one) == QML_OK)
    {
        cap_hold_t c(m->caps);
        // the page-locked buffer in two halves: the next piece comes from the GPU while the last one is copied out
        const uint64_t half = k_cap_bytes / 2;
        const uint32_t per = QML_CAST(uint32_t, std::max<uint64_t>(1, (stride <= half ? half : k_cap_bytes) / stride));
        const bool two = stride <= half;
        auto issue = [&](uint32_t t, int b) -> qml_status_t {
            const uint32_t k = std::min(per, n - t);
            void * src = nullptr;
            qml_status_t r = qml_kv_pool_dev_rows(m->pool, slot, pos0 + t, k, 0, &src);
            if (r != QML_OK)
                return r;
            if (cudaMemcpyAsync(QML_PTR_CAST(uint8_t *, c.c.h) + (two ? QML_CAST(uint64_t, b) * half : 0), src, QML_CAST(uint64_t, k) * stride, cudaMemcpyDeviceToHost, c.c.s) !=
                cudaSuccess)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO), "kv capture: %s", cudaGetErrorString(cudaGetLastError()));
            return QML_OK;
        };
        qml_status_t r = n ? issue(0, 0) : QML_OK;
        for (uint32_t t = 0, b = 0; r == QML_OK && t < n; t += per, b ^= 1)
        {
            if (cudaStreamSynchronize(c.c.s) != cudaSuccess)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO), "kv capture: %s", cudaGetErrorString(cudaGetLastError()));
            const uint32_t k = std::min(per, n - t);
            if (two && t + per < n && (r = issue(t + per, QML_CAST(int, b ^ 1))) != QML_OK)
                return r;
            const uint8_t * h = QML_PTR_CAST(const uint8_t *, c.c.h) + (two ? QML_CAST(uint64_t, b) * half : 0);
            uint8_t * d = dst + QML_CAST(uint64_t, t) * bpt;
            if (stride == bpt)
                par_copy(m, d, h, QML_CAST(uint64_t, k) * bpt, nullptr);
            else
                for (uint32_t i = 0; i < k; i++)
                    memcpy(d + QML_CAST(uint64_t, i) * bpt, h + QML_CAST(uint64_t, i) * stride, bpt);
            if (!two && t + per < n)
                r = issue(t + per, 0);                              // one piece at a time (a row larger than half the buffer)
        }
        return r;
    }
    if (!m->host && m->caps && m->caps->n > 0 && stride <= k_cap_bytes)
    {
        // a pool split over GPUs: the same pieces through the page-locked buffer (a copy straight to pageable memory took 197 ms
        // for 9,750 tokens of Qwen4 on 2 x RTX A6000, 24 ms on one GPU, and the next request waited for it)
        cap_hold_t c(m->caps);
        const uint32_t per = QML_CAST(uint32_t, std::max<uint64_t>(1, k_cap_bytes / stride));
        for (uint32_t t = 0; t < n; t += per)
        {
            const uint32_t k = std::min(per, n - t);
            const qml_status_t r = qml_kv_pool_copy_out(m->pool, slot, pos0 + t, k, c.c.h, c.c.s);
            if (r != QML_OK)
                return r;
            const uint8_t * h = QML_PTR_CAST(const uint8_t *, c.c.h);
            uint8_t * d = dst + QML_CAST(uint64_t, t) * bpt;
            if (cudaStreamSynchronize(c.c.s) != cudaSuccess)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MATERIALIZER, QML_E_IO), "kv capture: %s", cudaGetErrorString(cudaGetLastError()));
            if (stride == bpt)
                par_copy(m, d, h, QML_CAST(uint64_t, k) * bpt, nullptr);
            else
                for (uint32_t i = 0; i < k; i++)
                    memcpy(d + QML_CAST(uint64_t, i) * bpt, h + QML_CAST(uint64_t, i) * stride, bpt);
        }
        return QML_OK;
    }
    if (stride == bpt)
        return qml_kv_pool_copy_out(m->pool, slot, pos0, n, dst, nullptr);
    std::vector<uint8_t> tmp(QML_CAST(size_t, n) * stride);
    qml_status_t r = qml_kv_pool_copy_out(m->pool, slot, pos0, n, tmp.data(), nullptr);
    for (uint32_t t = 0; r == QML_OK && t < n; t++)
        memcpy(dst + QML_CAST(size_t, t) * bpt, tmp.data() + QML_CAST(size_t, t) * stride, bpt);
    return r;
}

//------------------------------------------------------------
//Func : qml_materialize_capture
//Physical -> QKVF host buffer for [pos0, pos0 + n_tokens), for persist/
//  in: m — materializer; id — session; slot — span; pos0, n_tokens — range
//  in: qtf — live token log (digest of the range)
//  in: out_buf (out) — malloc'd header + payload; out_bytes (out) — size
// out: QML_OK, QML_ERR_INVALID_ARG (range not in the slot or the QTF), QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_materialize_capture(qml_materializer_t * m, const qml_identity_t * id, uint32_t slot, int32_t pos0,
                                     uint32_t n_tokens, const qml_qtf_view_t * qtf, void ** out_buf, uint64_t * out_bytes)
{
    return qml_materialize_capture_states(m, id, slot, pos0, n_tokens, qtf, nullptr, out_buf, out_bytes);
}

//------------------------------------------------------------
//Func : qml_materialize_capture_states
//  in: m; id; slot; pos0, n_tokens; qtf
//  in: states — recurrent states at pos0 + n_tokens (NULL: the slot's own when they stand there)
//  in: out_buf (out), out_bytes (out)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_materialize_capture_states(qml_materializer_t * m, const qml_identity_t * id, uint32_t slot, int32_t pos0,
                                            uint32_t n_tokens, const qml_qtf_view_t * qtf, const void * states, void ** out_buf,
                                            uint64_t * out_bytes)
{
    *out_buf = nullptr;
    const uint64_t bpt = m->run.geom.bytes_per_token, stride = stride_of(m->pool);
    int64_t from = QML_CAST(int64_t, pos0) - qtf->hdr->pos0;
    if (from < 0 || from + n_tokens > qtf->hdr->n_tokens)
        return qml_error_set(QML_ERR_INVALID_ARG, "capture: [%d, +%u) outside the QTF", pos0, n_tokens);
    // recurrent layers: the states go with the rows when they stand at the end of the range; a sliding-window ring also
    // when the range ends earlier and the ring still holds the window before its end (the last answer left out: without
    // them no segment of gpt-oss had its window, and every restore computed the whole session again)
    const uint64_t sb = m->state_bytes && (states || qml_exec_state_can(m->exec, slot, pos0 + QML_CAST(int32_t, n_tokens), id->hash)) ? m->state_bytes : 0;
    // INT8_ABSMAX: the rows as int8 values and a scale per head (about half the bytes)
    const bool int8 = m->run.codec == QML_KV_CODEC_INT8_ABSMAX && m->row_q;
    const uint64_t row_out = int8 ? m->row_q : bpt;
    const uint64_t dext = m->has_desc ? sizeof(qml_qkvf_desc_ext_t) : 0;  // the model description fingerprint first
    // storage format 2: the layout of the store's identity-block pieces next; rows wider
    // than an encrypted chunk's plaintext keep format 1
    uint16_t piece = 0;
    for (uint32_t p = 256; p >= 1 && !piece; p /= 2)
        if (QML_CAST(uint64_t, p) * row_out <= QML_ENC_PLAIN_CHUNK)
            piece = QML_CAST(uint16_t, p);
    const uint64_t bext = piece ? sizeof(qml_qkvf_blocks_ext_t) : 0;
    const uint32_t n_pieces = piece && n_tokens ? QML_CAST(uint32_t, (QML_CAST(uint64_t, pos0) + n_tokens - 1) / piece - QML_CAST(uint64_t, pos0) / piece + 1) : 0;
    const uint64_t gext = piece ? 32ull * n_pieces : 0;                  // the pieces' chained token digests
    const uint64_t ext = dext + bext + gext;
    const uint64_t payload = ext + QML_CAST(uint64_t, n_tokens) * row_out + sb;
    // the image (plaintext KV) is left out of core dumps; free() releases it like malloc's
    uint8_t * out = QML_PTR_CAST(uint8_t *, qml_alloc_nodump(sizeof(qml_qkvf_header_t) + payload));
    if (!out)
        return QML_ERR_NO_MEMORY;
    qml_qkvf_header_t h;
    memset(&h, 0, sizeof h);
    h.magic = QML_QKVF_MAGIC;
    h.abi_version = QML_ABI_VERSION;
    h.owner_hash = id->hash;
    h.payload_bytes = payload;
    h.pos0 = pos0;
    h.n_tokens = n_tokens;
    h.flags = QML_CAST(uint16_t, (sb ? QML_QKVF_FLAG_STATE : 0) | (dext ? QML_QKVF_FLAG_DESC : 0) | (bext ? QML_QKVF_FLAG_BLOCKS | QML_QKVF_FLAG_DIGESTS : 0));
    h.config = m->run;
    h.config.codec = QML_CAST(uint16_t, int8 ? QML_KV_CODEC_INT8_ABSMAX : QML_KV_CODEC_RAW);
    h.config.reserved[0] = piece;                                        // QML_QKVF_FLAG_DIGESTS: rows per stored piece
    qml_qtf_digest(qtf, QML_CAST(uint32_t, from), n_tokens, h.qtf_digest);
    memcpy(out, &h, sizeof h);
    if (dext)
        memcpy(out + sizeof h, m->desc_fp, dext);
    if (bext)
    {
        qml_qkvf_blocks_ext_t b;
        memset(&b, 0, sizeof b);
        b.row_bytes = row_out, b.state_bytes = sb, b.piece_rows = piece;
        memcpy(out + sizeof h + dext, &b, sizeof b);
        // piece k: SHA-256(piece k-1's digest | its token ids); before the first, the digest of the tokens before the range
        uint8_t prev[32];
        qml_qtf_digest(qtf, 0, QML_CAST(uint32_t, from), prev);
        uint8_t * dg = out + sizeof h + dext + bext;
        for (uint32_t r = 0, k = 0; r < n_tokens; k++)
        {
            const uint32_t pos = QML_CAST(uint32_t, pos0) + r, next = std::min<uint32_t>(n_tokens, (pos / piece + 1) * piece - QML_CAST(uint32_t, pos0));
            qml_sha256_t * sh = qml_sha256_new();
            qml_sha256_update(sh, prev, 32);
            qml_sha256_update(sh, qtf->token_id + from + r, QML_CAST(size_t, next - r) * 4);
            qml_sha256_final(sh, dg + 32ull * k);
            memcpy(prev, dg + 32ull * k, 32);
            r = next;
        }
    }
    uint8_t * body = out + sizeof h + ext;
    qml_status_t r = QML_OK;
    if (int8)
        r = capture_int8(m, slot, QML_CAST(uint32_t, pos0), n_tokens, stride, body);
    else
        r = capture_raw(m, slot, QML_CAST(uint32_t, pos0), n_tokens, stride, bpt, body);
    if (r == QML_OK && sb && states)
        memcpy(body + QML_CAST(size_t, n_tokens) * row_out, states, sb);
    else if (r == QML_OK && sb)
    {
        r = qml_exec_state_save_at(m->exec, slot, pos0 + QML_CAST(int32_t, n_tokens), id->hash, body + QML_CAST(size_t, n_tokens) * row_out, sb);
    }
    if (r != QML_OK)
    {
        free(out);
        return r;
    }
    *out_buf = out;
    *out_bytes = sizeof h + payload;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_materialize_last
//what the last qml_materialize_run actually did
//  in: m — materializer; out (out) — effective plan
// out: none
//------------------------------------------------------------
void qml_materialize_last(const qml_materializer_t * m, qml_mat_plan_t * out)
{
    *out = m->last;
}

//------------------------------------------------------------
//Func : qml_materializer_set_l2
//  in: m; l2
// out: none
//------------------------------------------------------------
//Func : qml_materializer_set_prefill_chunk
//  in: m; n
// out: none
//------------------------------------------------------------
void qml_materializer_set_prefill_chunk(qml_materializer_t * m, uint32_t n)
{
    if (m)
        m->prefill_chunk = std::max<uint32_t>(64, n / 64 * 64);
}

//------------------------------------------------------------
//Func : qml_materializer_set_desc
//  in: m; fp
// out: none
//------------------------------------------------------------
void qml_materializer_set_desc(qml_materializer_t * m, const uint8_t * fp)
{
    if (!m)
        return;
    m->has_desc = fp != nullptr;
    if (fp)
        memcpy(m->desc_fp, fp, sizeof m->desc_fp);
}

//------------------------------------------------------------
void qml_materializer_set_l2(qml_materializer_t * m, struct qml_kv_l2 * l2)
{
    m->l2 = l2;
}
