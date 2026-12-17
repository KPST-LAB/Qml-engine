// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/persist/qml_persist.cpp — captures (topic qml/seg/put, one writer) and reads
// (topic qml/seg/fetch, one reader) between the model loop and the store.

#include "engine/persist/qml_persist.h"
#include "security/qml_secret.h"
#include "engine/kvsched/qml_kv_tier.h"
#include "common/qml_common.h"
#include "engine/bus/qml_topic.h"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : cap_t — one queued segment write
//------------------------------------------------------------
struct cap_t
{
    qml_iskv_segment_t seg;
    int64_t            epoch;
    void *             buf;
    uint64_t           bytes;
};

//------------------------------------------------------------
//Type : fetch_t — one queued read request
//------------------------------------------------------------
struct fetch_t
{
    std::vector<qml_seg_key_t> keys;
    qml_fetch_cb               cb;
    void *                     user;
};

//------------------------------------------------------------
//Type : tail_t — a session's queued captures (qml_persist_queued) and the one written last
//------------------------------------------------------------
struct tail_t
{
    std::deque<std::pair<uint8_t, uint32_t>> q;       // kind, end position; in write order
    qml_seg_key_t                           last {};  // written last (seg_id 0 = none since the queue was empty)
    uint32_t                                last_end = 0;
};
} // namespace

//------------------------------------------------------------
//Type : qml_persister
//------------------------------------------------------------
struct qml_persister
{
    qml_store_t *                    store;
    qml_bus_t *                      bus = nullptr;
    bool                             own_bus = false;
    qml_topic_t *                    t_put = nullptr;     // qml/seg/put: cap_t inline, key owner_hash
    qml_topic_t *                    t_fetch = nullptr;   // qml/seg/fetch: fetch_t handed over
    uint64_t                         max_bytes;
    std::mutex                       mu;
    std::condition_variable          cv_done;
    std::map<uint64_t, uint32_t>     pending;     // owner -> queued or in-flight captures
    std::map<uint64_t, qml_status_t> first_err;   // owner -> first write error since the last flush
    std::map<uint64_t, tail_t>       tails;       // owner -> queued captures (same owners as pending)
    uint64_t                         queued_bytes = 0;
    qml_persist_stats_t              st;
    struct qml_kv_l2 *               l2 = nullptr;       // written images kept here (L2 host tier)
};

namespace
{
//------------------------------------------------------------
//Func : put_fn
//qml/seg/put subscriber: writes one capture (store seg_put: WRITING -> payload -> READY)
//  in: user — persister; m — message (cap_t inline)
// out: none
//------------------------------------------------------------
void put_fn(void * user, const qml_msg_t * m)
{
    qml_persister * p = QML_PTR_CAST(qml_persister *, user);
    cap_t c;
    memcpy(&c, m->data, sizeof c);
    const uint64_t owner = c.seg.key.owner_hash;
    qml_status_t r = QML_OK;
    if (c.seg.parent.seg_id == QML_SEG_ID_QUEUED)
    {
        // planned after the captures queued before it: its parent is the one written last, and it is written only when
        // that one ends where it starts (a failed write before it left a gap a restore cannot cross)
        qml_seg_key_t last;
        uint32_t last_end;
        {
            std::lock_guard<std::mutex> g(p->mu);
            const tail_t & t = p->tails[owner];
            last = t.last;
            last_end = t.last_end;
        }
        if (!last.seg_id)
        {
            // the queue ran empty between the plan and this write: the stored chain holds the one before
            qml_iskv_chain_t ch;
            memset(&ch, 0, sizeof ch);
            if (p->store->ops->seg_chain(p->store, owner, &ch) == QML_OK && ch.n_segs)
            {
                last = ch.segs[ch.n_segs - 1].key;
                last_end = QML_CAST(uint32_t, ch.segs[ch.n_segs - 1].pos0) + ch.segs[ch.n_segs - 1].n_tokens;
            }
            free(ch.segs);
        }
        c.seg.parent = last;
        if (!last.seg_id || last_end != QML_CAST(uint32_t, c.seg.pos0))
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_PERSIST, QML_E_STATE), "capture at %d: the one before it was not written",
                              c.seg.pos0);
    }
    if (r == QML_OK)
        r = p->store->ops->seg_put(p->store, c.epoch, &c.seg, c.buf);
    // the image stays in host RAM (L2), except for sessions with the encryption option: L2 would keep their KV in the
    // clear for as long as it lives; they restore from the store, decrypted on the way
    if (r == QML_OK && p->l2 && !c.seg.encrypted)
        qml_kv_l2_put(p->l2, &c.seg.key, c.buf, c.bytes);
    else
    {
        if (c.seg.encrypted)
            qml_secret_cleanse(c.buf, QML_CAST(size_t, c.bytes));
        qml_free_nodump(c.buf);                 // kept for the next capture of its size (pages already in RAM)
    }
    {
        std::lock_guard<std::mutex> g(p->mu);
        p->queued_bytes -= c.bytes;
        p->st.n_capture++;
        if (r == QML_OK)
            p->st.bytes_written += c.bytes;
        else if (!p->first_err.count(c.seg.key.owner_hash))
            p->first_err[c.seg.key.owner_hash] = r;
        tail_t & t = p->tails[owner];
        if (!t.q.empty())
            t.q.pop_front();
        if (r == QML_OK)
        {
            t.last = c.seg.key;
            t.last_end = QML_CAST(uint32_t, c.seg.pos0) + c.seg.n_tokens;
        }
        if (--p->pending[owner] == 0)
        {
            p->pending.erase(owner);
            p->tails.erase(owner);
        }
    }
    p->cv_done.notify_all();
}

//------------------------------------------------------------
//Func : fetch_fn
//qml/seg/fetch subscriber: serves one read request; a session's pending
//captures land first (read-your-writes)
//  in: user — persister; m — message (fetch_t handed over)
// out: none
//------------------------------------------------------------
void fetch_fn(void * user, const qml_msg_t * m)
{
    qml_persister * p = QML_PTR_CAST(qml_persister *, user);
    const fetch_t & f = *QML_PTR_CAST(const fetch_t *, m->data);
    for (const qml_seg_key_t & k : f.keys)
    {
        {
            std::unique_lock<std::mutex> g(p->mu);
            if (p->pending.count(k.owner_hash))
                p->st.n_fetch_from_queue++;
            p->cv_done.wait(g, [&] { return !p->pending.count(k.owner_hash); });
        }
        qml_iskv_segment_t row;
        void * buf = nullptr;
        qml_status_t r = p->store->ops->seg_get(p->store, &k, &row, &buf);
        const qml_qkvf_header_t * hdr = r == QML_OK ? QML_PTR_CAST(const qml_qkvf_header_t *, buf) : nullptr;
        f.cb(f.user, r, &k, hdr, hdr ? QML_PTR_CAST(const uint8_t *, buf) + sizeof *hdr : nullptr);
        free(buf);
        std::lock_guard<std::mutex> g(p->mu);
        p->st.n_fetch++;
    }
}

//------------------------------------------------------------
//Func : free_fetch
//  in: q — fetch_t handed over to qml/seg/fetch
// out: none
//------------------------------------------------------------
void free_fetch(void * q)
{
    delete QML_PTR_CAST(fetch_t *, q);
}
} // namespace

//------------------------------------------------------------
//Func : qml_persist_create
//  in: store — open store; bus — topic registry (NULL = private); max_queue_bytes — RAM bound (0 = 4 GiB)
//  in: out (out) — persister
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_persist_create(qml_store_t * store, qml_bus_t * bus, uint64_t max_queue_bytes, qml_persister_t ** out)
{
    *out = nullptr;
    qml_persister * p = new qml_persister;
    p->store = store;
    p->max_bytes = max_queue_bytes ? max_queue_bytes : (4ull << 30);
    memset(&p->st, 0, sizeof p->st);
    p->bus = bus;
    if (!bus)
    {
        qml_bus_create(&p->bus);
        p->own_bus = true;
    }
    qml_topic_params_t tp;
    memset(&tp, 0, sizeof tp);
    tp.capacity = 1024;                                    // the byte bound (max_bytes) normally binds first
    tp.slot_bytes = sizeof(cap_t);
    tp.n_shards = 1;                                       // one writer: segment order of a session kept
    snprintf(tp.name, sizeof tp.name, "qml/seg/put");
    qml_status_t r = qml_bus_topic(p->bus, &tp, put_fn, p, &p->t_put);
    if (r == QML_OK)
    {
        tp.slot_bytes = 0;
        tp.capacity = 256;
        snprintf(tp.name, sizeof tp.name, "qml/seg/fetch");
        r = qml_bus_topic(p->bus, &tp, fetch_fn, p, &p->t_fetch);
    }
    if (r != QML_OK)
    {
        qml_persist_destroy(p);
        return r;
    }
    *out = p;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_persist_destroy
//drains the capture and fetch topics, then frees
//  in: p — persister (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_persist_destroy(qml_persister_t * p)
{
    if (!p)
        return;
    qml_bus_remove(p->bus, p->t_put);
    qml_bus_remove(p->bus, p->t_fetch);
    if (p->own_bus)
        qml_bus_destroy(p->bus);
    delete p;
}

//------------------------------------------------------------
//Func : qml_persist_capture
//queues one segment write on qml/seg/put; takes ownership of buf
//  in: p — persister; seg — segment; epoch — owner's lock epoch; buf, bytes — QKVF image
// out: QML_OK, QML_ERR_NO_MEMORY (queue over its RAM bound: buf not taken; never when the queue is empty),
//      QML_ERR_STATE (stopping)
//------------------------------------------------------------
qml_status_t qml_persist_capture(qml_persister_t * p, const qml_iskv_segment_t * seg, int64_t epoch, void * buf, uint64_t bytes)
{
    {
        std::lock_guard<std::mutex> g(p->mu);
        // the bound limits what piles up; one segment larger than the bound is taken when nothing is queued
        // or being written (a 16K-token segment of a 32B model is 4 GiB, the default bound)
        if (p->queued_bytes && p->queued_bytes + bytes > p->max_bytes)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_PERSIST, QML_E_NO_MEMORY), "capture queue over %llu bytes",
                                 QML_CAST(unsigned long long, p->max_bytes));
        p->queued_bytes += bytes;
        p->pending[seg->key.owner_hash]++;
        p->tails[seg->key.owner_hash].q.emplace_back(seg->kind, QML_CAST(uint32_t, seg->pos0) + seg->n_tokens);
    }
    cap_t c = { *seg, epoch, buf, bytes };
    qml_status_t r = qml_topic_publish(p->t_put, seg->key.owner_hash, &c, sizeof c, -1);
    if (r != QML_OK)
    {
        std::lock_guard<std::mutex> g(p->mu);
        p->queued_bytes -= bytes;
        p->tails[seg->key.owner_hash].q.pop_back();
        if (--p->pending[seg->key.owner_hash] == 0)
        {
            p->pending.erase(seg->key.owner_hash);
            p->tails.erase(seg->key.owner_hash);
        }
    }
    return r;
}

//------------------------------------------------------------
//Func : qml_persist_fetch
//queues reads; cb runs once per segment, in order, on the fetch thread
//  in: p — persister; keys, n — segments; cb, user — callback
// out: QML_OK
//------------------------------------------------------------
qml_status_t qml_persist_fetch(qml_persister_t * p, const qml_seg_key_t * keys, uint32_t n, qml_fetch_cb cb, void * user)
{
    fetch_t * f = new fetch_t { std::vector<qml_seg_key_t>(keys, keys + n), cb, user };
    qml_status_t r = qml_topic_publish_ptr(p->t_fetch, n ? keys[0].owner_hash : 0, f, QML_CAST(uint32_t, sizeof *f), free_fetch, -1);
    if (r != QML_OK)
        delete f;
    return r;
}

//------------------------------------------------------------
//Func : qml_persist_flush
//blocks until every capture of owner_hash (all when 0) is written
//  in: p — persister; owner_hash — session, 0 = all
// out: QML_OK, or the first write error of that session since the last flush
//------------------------------------------------------------
qml_status_t qml_persist_flush(qml_persister_t * p, uint64_t owner_hash)
{
    std::unique_lock<std::mutex> g(p->mu);
    p->cv_done.wait(g, [&] { return owner_hash ? !p->pending.count(owner_hash) : p->pending.empty(); });
    qml_status_t r = QML_OK;
    if (owner_hash)
    {
        auto it = p->first_err.find(owner_hash);
        if (it != p->first_err.end())
        {
            r = it->second;
            p->first_err.erase(it);
        }
    }
    else if (!p->first_err.empty())
    {
        r = p->first_err.begin()->second;
        p->first_err.clear();
    }
    return r;
}

//------------------------------------------------------------
//Func : qml_persist_pending
//  in: p — persister; owner_hash — session
// out: captures of the session queued or in flight
//------------------------------------------------------------
uint32_t qml_persist_pending(qml_persister_t * p, uint64_t owner_hash)
{
    std::lock_guard<std::mutex> g(p->mu);
    auto it = p->pending.find(owner_hash);
    return it == p->pending.end() ? 0 : it->second;
}

//------------------------------------------------------------
//Func : qml_persist_queued
//  in: p — persister; owner_hash — session; end, n_from_cp (out) — as qml_persist.h
// out: captures of the session queued or in flight
//------------------------------------------------------------
uint32_t qml_persist_queued(qml_persister_t * p, uint64_t owner_hash, uint32_t * end, uint32_t * n_from_cp)
{
    std::lock_guard<std::mutex> g(p->mu);
    auto it = p->tails.find(owner_hash);
    if (it == p->tails.end() || it->second.q.empty())
        return 0;
    const auto & q = it->second.q;
    uint32_t k = 0;
    for (size_t i = q.size(); i-- > 0;)
        if (q[i].first == QML_SEG_CHECKPOINT)
        {
            k = QML_CAST(uint32_t, q.size() - i);
            break;
        }
    *end = q.back().second;
    *n_from_cp = k;
    return QML_CAST(uint32_t, q.size());
}

//------------------------------------------------------------
//Func : qml_persist_stats
//persister counters
//  in: p — persister; out (out) — stats
// out: none
//------------------------------------------------------------
void qml_persist_stats(const qml_persister_t * p, qml_persist_stats_t * out)
{
    std::lock_guard<std::mutex> g(const_cast<qml_persister *>(p)->mu);
    *out = p->st;
    qml_topic_stats_t ts;
    qml_topic_stats(p->t_put, &ts);
    out->queue_depth = ts.depth;
}

//------------------------------------------------------------
//Func : qml_persist_set_l2
//  in: p; l2
// out: none
//------------------------------------------------------------
void qml_persist_set_l2(qml_persister_t * p, struct qml_kv_l2 * l2)
{
    p->l2 = l2;
}
