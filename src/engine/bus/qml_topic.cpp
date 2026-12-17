// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/bus/qml_topic.cpp — in-process topic layer (see qml_topic.h)
//
// Shard queue: bounded multi-producer / single-consumer ring of sequence
// cells (D. Vyukov's bounded queue). A producer claims position pos when
// cell[pos].seq == pos, writes the cell, then publishes seq = pos + 1; the
// consumer takes cell[deq] when seq == deq + 1 and frees it with
// seq = deq + capacity after the handler returned (inline payloads are read in
// place). Wake-up: the worker spins briefly, then sleeps on a condition
// variable after announcing it (sleeping = 1, full fence, re-check); a
// producer fences after publishing and notifies under the mutex only when the
// worker announced sleep, so no wake-up is lost and the fast path takes no lock.

#include "engine/bus/qml_topic.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : cell_t — head of one ring cell (inline payload follows)
//------------------------------------------------------------
struct cell_t
{
    std::atomic<uint64_t> seq;
    qml_msg_t             msg;
    void                (*free_fn)(void *);
    void *                ptr;
};

//------------------------------------------------------------
//Type : sub_t — one subscriber
//------------------------------------------------------------
struct sub_t
{
    qml_topic_fn fn;
    void *       user;
};

//------------------------------------------------------------
//Type : shard_t — one ordering shard. Cache lines by writer (engine queue on B200 and the 4090
//host: a line written per message by one side and read per message by the other made 8 producers slower than
//a mutex queue): producers' line (enq, published), the consumer's line (deq, handled, subscriber copy), the
//consumer's sleep flag (read per message by producers, written when it sleeps), the waiter counts (read per
//message by the consumer, written when a ring is full or a drain waits)
//------------------------------------------------------------
struct alignas(64) shard_t
{
    uint8_t *               cells = nullptr;
    alignas(64) std::atomic<uint64_t> enq { 0 };       // next position to claim (producers)
    std::atomic<uint64_t>   published { 0 };           // messages published to the shard
    alignas(64) uint64_t    deq = 0;                   // next position to take (the consumer)
    std::atomic<uint64_t>   handled { 0 };             // messages handled (deq after the handler)
    std::shared_ptr<const std::vector<sub_t>> subs;    // the consumer's copy of the subscriber list
    uint64_t                subs_ver = ~0ull;          // its version
    alignas(64) std::atomic<int> sleeping { 0 };
    alignas(64) std::atomic<int> space_waiters { 0 };
    std::atomic<int>        drain_waiters { 0 };
    std::mutex              mu;
    std::condition_variable cv_work, cv_space, cv_done;
    std::thread             th;
};

//------------------------------------------------------------
//Func : now_us
// out: monotonic microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : mix
//  in: key — ordering key
// out: well-spread 64-bit hash (shard choice)
//------------------------------------------------------------
inline uint64_t mix(uint64_t key)
{
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdull;
    key ^= key >> 33;
    return key;
}
} // namespace

//------------------------------------------------------------
//Type : qml_topic — topic state
//------------------------------------------------------------
struct qml_topic
{
    qml_topic_params_t     p;
    std::shared_ptr<const std::vector<sub_t>> subs;   // read with std::atomic_load when subs_ver moves (fan-out list)
    std::atomic<uint64_t>  subs_ver { 0 };            // bumped by every change of subs
    std::mutex             sub_mu;                    // writers of subs
    size_t                 stride = 0;               // bytes per cell
    uint32_t               mask = 0;
    std::vector<shard_t *> shards;
    std::atomic<bool>      stop { false };
    std::atomic<uint64_t>  refused { 0 }, waits { 0 };
};

namespace
{
//------------------------------------------------------------
//Func : cell_at
//  in: t — topic; s — shard; pos — ring position
// out: the cell of pos
//------------------------------------------------------------
inline cell_t * cell_at(const qml_topic * t, shard_t * s, uint64_t pos)
{
    return QML_CAST(cell_t *, QML_CAST(void *, s->cells + (pos & t->mask) * t->stride));
}

//------------------------------------------------------------
//Func : try_claim
//claims the next free cell of a shard (lock-free)
//  in: t — topic; s — shard; out_pos (out) — claimed position
// out: true when claimed, false when the ring is full
//------------------------------------------------------------
bool try_claim(qml_topic * t, shard_t * s, uint64_t * out_pos)
{
    uint64_t pos = s->enq.load(std::memory_order_relaxed);
    for (;;)
    {
        cell_t * c = cell_at(t, s, pos);
        const uint64_t seq = c->seq.load(std::memory_order_acquire);
        const int64_t diff = QML_CAST(int64_t, seq - pos);
        if (diff == 0)
        {
            if (s->enq.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed))
            {
                *out_pos = pos;
                return true;
            }
        }
        else if (diff < 0)
            return false;                                  // the consumer has not freed this cell yet
        else
            pos = s->enq.load(std::memory_order_relaxed);
    }
}

//------------------------------------------------------------
//Func : claim
//claims a cell, waiting up to timeout_us when the shard is full
//  in: t — topic; s — shard; timeout_us — 0 refuse, < 0 forever; out_pos (out)
// out: QML_OK, QML_ERR_QUOTA, QML_ERR_STATE
//------------------------------------------------------------
qml_status_t claim(qml_topic * t, shard_t * s, int64_t timeout_us, uint64_t * out_pos)
{
    if (t->stop.load(std::memory_order_relaxed))
        return QML_ERR_STATE;
    if (try_claim(t, s, out_pos))
        return QML_OK;
    if (timeout_us == 0)
    {
        t->refused.fetch_add(1, std::memory_order_relaxed);
        return QML_ERR_QUOTA;
    }
    t->waits.fetch_add(1, std::memory_order_relaxed);
    const int64_t until = timeout_us < 0 ? INT64_MAX : now_us() + timeout_us;
    std::unique_lock<std::mutex> g(s->mu);
    s->space_waiters.fetch_add(1);
    qml_status_t r = QML_ERR_QUOTA;
    for (;;)
    {
        if (try_claim(t, s, out_pos))
        {
            r = QML_OK;
            break;
        }
        const int64_t now = now_us();
        if (now >= until || t->stop.load())
            break;
        s->cv_space.wait_for(g, std::chrono::microseconds(std::min<int64_t>(until - now, 1000)));
    }
    s->space_waiters.fetch_sub(1);
    if (r != QML_OK)
        t->refused.fetch_add(1, std::memory_order_relaxed);
    return r;
}

//------------------------------------------------------------
//Func : commit
//publishes a written cell and wakes the worker if it announced sleep
//  in: t — topic; s — shard; c — cell; pos — its position
// out: none
//------------------------------------------------------------
void commit(qml_topic * t, shard_t * s, cell_t * c, uint64_t pos)
{
    (void) t;
    c->seq.store(pos + 1, std::memory_order_release);
    s->published.fetch_add(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (s->sleeping.load(std::memory_order_relaxed))
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->cv_work.notify_one();
    }
}

//------------------------------------------------------------
//Func : take_one
//handles the next message of a shard if there is one (single consumer)
//  in: t — topic; s — shard
// out: true when a message was handled
//------------------------------------------------------------
bool take_one(qml_topic * t, shard_t * s)
{
    cell_t * c = cell_at(t, s, s->deq);
    if (c->seq.load(std::memory_order_acquire) != s->deq + 1)
        return false;
    // the subscriber list is read again only when it changed (an atomic shared_ptr load per message is a shared
    // lock and a shared reference count for every worker)
    const uint64_t v = t->subs_ver.load(std::memory_order_acquire);
    if (v != s->subs_ver)
    {
        s->subs = std::atomic_load(&t->subs);
        s->subs_ver = v;
    }
    for (const sub_t & sb : *s->subs)
        sb.fn(sb.user, &c->msg);
    if (c->free_fn)
        c->free_fn(c->ptr);
    c->seq.store(s->deq + t->mask + 1, std::memory_order_release);
    s->deq++;
    s->handled.store(s->deq, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (s->space_waiters.load(std::memory_order_relaxed) || s->drain_waiters.load(std::memory_order_relaxed))
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->cv_space.notify_one();
        s->cv_done.notify_all();
    }
    return true;
}

//------------------------------------------------------------
//Func : worker_main
//worker of one shard: handle, spin briefly when empty, then sleep
//  in: t — topic; s — shard
// out: none
//------------------------------------------------------------
void worker_main(qml_topic * t, shard_t * s)
{
    for (;;)
    {
        if (take_one(t, s))
            continue;
        bool got = false;
        for (int i = 0; i < 256 && !got; i++)
        {
            qml_cpu_pause();
            got = cell_at(t, s, s->deq)->seq.load(std::memory_order_acquire) == s->deq + 1;
        }
        if (got)
            continue;
        std::unique_lock<std::mutex> g(s->mu);
        s->sleeping.store(1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        while (cell_at(t, s, s->deq)->seq.load(std::memory_order_acquire) != s->deq + 1)
        {
            if (t->stop.load())
            {
                s->sleeping.store(0);
                return;                                    // stopping and drained
            }
            s->cv_work.wait_for(g, std::chrono::milliseconds(100));
        }
        s->sleeping.store(0, std::memory_order_relaxed);
    }
}

//------------------------------------------------------------
//Func : shard_of
//  in: t — topic; key — ordering key
// out: the key's shard
//------------------------------------------------------------
inline shard_t * shard_of(qml_topic * t, uint64_t key)
{
    return t->shards[(mix(key) % t->shards.size())];
}
} // namespace

//------------------------------------------------------------
//Func : qml_topic_create
//  in: p — parameters; fn, user — handler; out (out) — topic
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_topic_create(const qml_topic_params_t * p, qml_topic_fn fn, void * user, qml_topic_t ** out)
{
    *out = nullptr;
    if (!p || !p->n_shards || p->capacity < 2 || (p->capacity & (p->capacity - 1)))
        return QML_ERR_INVALID_ARG;
    qml_topic * t = new (std::nothrow) qml_topic;
    if (!t)
        return QML_ERR_NO_MEMORY;
    t->p = *p;
    auto subs = std::make_shared<std::vector<sub_t>>();
    if (fn)
        subs->push_back({ fn, user });
    t->subs = subs;
    t->mask = p->capacity - 1;
    t->stride = (sizeof(cell_t) + p->slot_bytes + 63) / 64 * 64;
    for (uint16_t i = 0; i < p->n_shards; i++)
    {
        shard_t * s = new shard_t;
        s->cells = QML_PTR_CAST(uint8_t *, aligned_alloc(64, t->stride * p->capacity));
        for (uint32_t k = 0; k < p->capacity; k++)
        {
            cell_t * c = new (s->cells + QML_CAST(size_t, k) * t->stride) cell_t;
            c->seq.store(k, std::memory_order_relaxed);
        }
        t->shards.push_back(s);
    }
    if (!p->poll_only)
        for (shard_t * s : t->shards)
            s->th = std::thread(worker_main, t, s);
    *out = t;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_topic_destroy
//  in: t — topic (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_topic_destroy(qml_topic_t * t)
{
    if (!t)
        return;
    t->stop.store(true);
    for (shard_t * s : t->shards)
    {
        if (s->th.joinable())
        {
            {
                std::lock_guard<std::mutex> g(s->mu);
                s->cv_work.notify_all();
                s->cv_space.notify_all();
            }
            s->th.join();
        }
        else
            while (take_one(t, s))
                ;                                          // poll-only: drain on the destroying thread
        free(s->cells);
        delete s;
    }
    delete t;
}

//------------------------------------------------------------
//Func : qml_topic_publish
//  in: t — topic; key; data, len — payload; timeout_us — wait for space
// out: QML_OK, QML_ERR_QUOTA, QML_ERR_INVALID_ARG, QML_ERR_STATE
//------------------------------------------------------------
qml_status_t qml_topic_publish(qml_topic_t * t, uint64_t key, const void * data, uint32_t len, int64_t timeout_us)
{
    if (len > t->p.slot_bytes)
        return QML_ERR_INVALID_ARG;
    shard_t * s = shard_of(t, key);
    uint64_t pos = 0;
    qml_status_t r = claim(t, s, timeout_us, &pos);
    if (r != QML_OK)
        return r;
    cell_t * c = cell_at(t, s, pos);
    uint8_t * inl = reinterpret_cast<uint8_t *>(c) + sizeof(cell_t);
    if (len)
        memcpy(inl, data, len);
    c->msg.key = key;
    c->msg.seq = pos;
    c->msg.t_pub_us = now_us();
    c->msg.len = len;
    c->msg.topic_id = t->p.topic_id;
    c->msg.flags = 0;
    c->msg.data = inl;
    c->free_fn = nullptr;
    c->ptr = nullptr;
    commit(t, s, c, pos);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_topic_publish_ptr
//  in: t — topic; key; ptr, len — buffer; free_fn — releases it; timeout_us
// out: QML_OK, QML_ERR_QUOTA, QML_ERR_STATE
//------------------------------------------------------------
qml_status_t qml_topic_publish_ptr(qml_topic_t * t, uint64_t key, void * ptr, uint32_t len, void (*free_fn)(void *),
                                   int64_t timeout_us)
{
    shard_t * s = shard_of(t, key);
    uint64_t pos = 0;
    qml_status_t r = claim(t, s, timeout_us, &pos);
    if (r != QML_OK)
        return r;
    cell_t * c = cell_at(t, s, pos);
    c->msg.key = key;
    c->msg.seq = pos;
    c->msg.t_pub_us = now_us();
    c->msg.len = len;
    c->msg.topic_id = t->p.topic_id;
    c->msg.flags = QML_MSG_PTR;
    c->msg.data = ptr;
    c->free_fn = free_fn;
    c->ptr = ptr;
    commit(t, s, c, pos);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_topic_poll
//  in: t — topic (poll-only, one polling thread); max — 0 = all queued now
// out: messages handled
//------------------------------------------------------------
uint32_t qml_topic_poll(qml_topic_t * t, uint32_t max)
{
    uint32_t n = 0;
    for (shard_t * s : t->shards)
        while ((!max || n < max) && take_one(t, s))
            n++;
    return n;
}

//------------------------------------------------------------
//Func : qml_topic_drain_key
//shard barrier: waits until the shard handled every position claimed before the call
//  in: t — topic; key; timeout_us — < 0 = forever
// out: QML_OK, QML_TIMEOUT
//------------------------------------------------------------
qml_status_t qml_topic_drain_key(qml_topic_t * t, uint64_t key, int64_t timeout_us)
{
    shard_t * s = shard_of(t, key);
    const uint64_t target = s->enq.load(std::memory_order_acquire);
    if (s->handled.load(std::memory_order_acquire) >= target)
        return QML_OK;
    if (t->p.poll_only)
        return QML_TIMEOUT;                                // the poller has to run first
    const int64_t until = timeout_us < 0 ? INT64_MAX : now_us() + timeout_us;
    std::unique_lock<std::mutex> g(s->mu);
    s->drain_waiters.fetch_add(1);
    qml_status_t r = QML_OK;
    while (s->handled.load(std::memory_order_acquire) < target)
    {
        const int64_t now = now_us();
        if (now >= until)
        {
            r = QML_TIMEOUT;
            break;
        }
        s->cv_done.wait_for(g, std::chrono::microseconds(std::min<int64_t>(until - now, 1000)));
    }
    s->drain_waiters.fetch_sub(1);
    return r;
}

//------------------------------------------------------------
//Func : qml_topic_subscribe
//  in: t — topic; fn, user — handler
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_topic_subscribe(qml_topic_t * t, qml_topic_fn fn, void * user)
{
    if (!fn)
        return QML_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> g(t->sub_mu);
    auto next = std::make_shared<std::vector<sub_t>>(*std::atomic_load(&t->subs));
    next->push_back({ fn, user });
    std::atomic_store(&t->subs, std::shared_ptr<const std::vector<sub_t>>(next));
    t->subs_ver.fetch_add(1, std::memory_order_release);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_topic_stats
//  in: t — topic; out (out) — counters
// out: none
//------------------------------------------------------------
void qml_topic_stats(const qml_topic_t * t, qml_topic_stats_t * out)
{
    memset(out, 0, sizeof *out);
    out->refused = t->refused.load();
    out->waits = t->waits.load();
    for (const shard_t * s : t->shards)
    {
        out->published += s->published.load();
        const uint64_t h = s->handled.load();
        out->handled += h;
        out->depth += QML_CAST(uint32_t, s->enq.load() - h);
    }
}

//------------------------------------------------------------
//Type : qml_bus — topic registry
//------------------------------------------------------------
struct qml_bus
{
    std::mutex                           mu;
    std::vector<qml_topic *>             order;      // creation order
    std::map<std::string, qml_topic *>   by_name;
};

//------------------------------------------------------------
//Func : qml_bus_create
//  in: out (out) — registry
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_bus_create(qml_bus_t ** out)
{
    *out = new (std::nothrow) qml_bus;
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_bus_destroy
//  in: b — bus (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_bus_destroy(qml_bus_t * b)
{
    if (!b)
        return;
    for (auto it = b->order.rbegin(); it != b->order.rend(); ++it)
        qml_topic_destroy(*it);
    delete b;
}

//------------------------------------------------------------
//Func : qml_bus_topic
//  in: b — bus; p — parameters; fn, user — first subscriber; out (out) — topic
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_bus_topic(qml_bus_t * b, const qml_topic_params_t * p, qml_topic_fn fn, void * user, qml_topic_t ** out)
{
    *out = nullptr;
    std::lock_guard<std::mutex> g(b->mu);
    if (!p || !p->name[0] || b->by_name.count(p->name))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_BUS, QML_E_INVALID_ARG), "topic %s: no name or taken", p ? p->name : "?");
    qml_status_t r = qml_topic_create(p, fn, user, out);
    if (r != QML_OK)
        return r;
    b->order.push_back(*out);
    b->by_name[p->name] = *out;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_bus_remove
//  in: b — bus; t — topic (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_bus_remove(qml_bus_t * b, qml_topic_t * t)
{
    if (!t)
        return;
    {
        std::lock_guard<std::mutex> g(b->mu);
        b->order.erase(std::remove(b->order.begin(), b->order.end(), t), b->order.end());
        b->by_name.erase(t->p.name);
    }
    qml_topic_destroy(t);                                   // outside the lock: handlers may use the bus
}

//------------------------------------------------------------
//Func : qml_bus_find
//  in: b — bus; name — topic
// out: topic or NULL
//------------------------------------------------------------
qml_topic_t * qml_bus_find(qml_bus_t * b, const char * name)
{
    std::lock_guard<std::mutex> g(b->mu);
    auto it = b->by_name.find(name ? name : "");
    return it == b->by_name.end() ? nullptr : it->second;
}

//------------------------------------------------------------
//Func : qml_bus_prometheus
//  in: b — bus; buf (out), size — destination
// out: bytes written, QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
int64_t qml_bus_prometheus(qml_bus_t * b, char * buf, size_t size)
{
    std::lock_guard<std::mutex> g(b->mu);
    size_t len = 0;
    static const char * const k_names[] = { "qml_topic_published_total", "qml_topic_handled_total", "qml_topic_refused_total",
                                            "qml_topic_waits_total", "qml_topic_depth" };
    for (int f = 0; f < 5; f++)
    {
        int n = snprintf(buf + len, size - len, "# TYPE %s %s\n", k_names[f], f == 4 ? "gauge" : "counter");
        if (n < 0 || QML_CAST(size_t, n) >= size - len)
            return QML_ERR_SHORT_BUFFER;
        len += QML_CAST(size_t, n);
        for (qml_topic * t : b->order)
        {
            qml_topic_stats_t st;
            qml_topic_stats(t, &st);
            const unsigned long long v[5] = { st.published, st.handled, st.refused, st.waits, st.depth };
            n = snprintf(buf + len, size - len, "%s{topic=\"%s\"} %llu\n", k_names[f], t->p.name, v[f]);
            if (n < 0 || QML_CAST(size_t, n) >= size - len)
                return QML_ERR_SHORT_BUFFER;
            len += QML_CAST(size_t, n);
        }
    }
    return QML_CAST(int64_t, len);
}
