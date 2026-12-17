// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/telemetry/qml_telemetry.cpp — telemetry tables (see include/qml/qml_telemetry.h)
//
//   sessions : open-addressing table keyed by owner_hash (capacity = power of
//              two >= 2 x max_sessions); insert / release under a mutex, the
//              record itself is written by its one writer under a seqlock
//   tenants  : fixed array (QML_TM_MAX_TENANTS), created on first use,
//              counters updated with atomic adds
//   events   : ring of a power-of-two size; appends under a mutex (events are
//              per request, not per token)
// Access scope of every read: USER -> its own sessions (an agent principal:
// that agent's sessions), TENANT -> its tenant, SERVICE / ROOT -> everything.

#include "qml/qml_telemetry.h"
#include "common/qml_common.h"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#define QML_TM_MAX_TENANTS 256

namespace
{
//------------------------------------------------------------
//Type : sess_ent_t — one session table entry (record first: pointer <-> entry)
//------------------------------------------------------------
struct sess_ent_t
{
    qml_tm_session_t      rec;
    std::atomic<uint32_t> seq { 0 };      // odd while the writer is inside
    uint64_t              user_hash = 0;  // tenant::user
    uint64_t              agent_hash = 0; // agent_id ("" -> 0)
    uint8_t               used = 0;       // 0 empty, 1 live, 2 released (tombstone)
};

//------------------------------------------------------------
//Func : now_us
// out: wall-clock microseconds since 1970
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : str_hash
//  in: s — NUL-terminated text ("" -> 0)
// out: FNV-1a 64 of the text
//------------------------------------------------------------
uint64_t str_hash(const char * s)
{
    return (s && *s) ? qml_fnv1a64(QML_FNV1A64_INIT, s, strlen(s)) : 0;
}

//------------------------------------------------------------
//Func : user_hash_of
//  in: tenant, user — ids
// out: FNV-1a 64 of "tenant::user"
//------------------------------------------------------------
uint64_t user_hash_of(const char * tenant, const char * user)
{
    std::string k = std::string(tenant) + QML_IDENTITY_SEP + user;
    return qml_fnv1a64(QML_FNV1A64_INIT, k.data(), k.size());
}

//------------------------------------------------------------
//Func : visible
//access scope check of one record
//  in: who — principal; tenant_hash, user_hash, agent_hash — record owner
// out: true when the principal may read it
//------------------------------------------------------------
bool visible(const qml_principal_t * who, uint64_t tenant_hash, uint64_t user_hash, uint64_t agent_hash)
{
    if (!who)
        return false;
    switch (who->role)
    {
    case QML_PRINCIPAL_ROOT:
    case QML_PRINCIPAL_SERVICE:
        return true;
    case QML_PRINCIPAL_TENANT:
        return str_hash(who->tenant_id) == tenant_hash;
    case QML_PRINCIPAL_USER:
        if (user_hash_of(who->tenant_id, who->user_id) != user_hash)
            return false;
        return !who->agent_id[0] || str_hash(who->agent_id) == agent_hash;
    default:
        return false;
    }
}

//------------------------------------------------------------
//Func : hist_copy
//  in: dst (out), src — histograms (relaxed atomic loads)
// out: none
//------------------------------------------------------------
void hist_copy(qml_tm_hist_t * dst, const qml_tm_hist_t * src)
{
    dst->sum_us = __atomic_load_n(&src->sum_us, __ATOMIC_RELAXED);
    dst->count = __atomic_load_n(&src->count, __ATOMIC_RELAXED);
    for (int i = 0; i < QML_TM_HIST_BUCKETS; i++)
        dst->bucket[i] = __atomic_load_n(&src->bucket[i], __ATOMIC_RELAXED);
    dst->reserved = 0;
}
} // namespace

//------------------------------------------------------------
//Type : qml_telemetry — tables
//------------------------------------------------------------
struct qml_telemetry
{
    std::mutex                  mu;          // session table structure, tenant creation
    std::vector<sess_ent_t>     sess;
    uint32_t                    sess_mask = 0;
    uint32_t                    max_sessions = 0;
    uint32_t                    n_sessions = 0;
    // the records the engine adds to atomically start on a cache line: the record types are packed (alignment 1), and at
    // their natural offset here (76) a 64-bit counter of a tenant could straddle two cache lines depending on where the
    // heap put this struct; an atomic add there is a split lock, which Linux (split_lock_mitigate, B200 host) answers by
    // putting the thread to sleep about 10 ms: every request of such a process waited 11.5 ms at its prefill start
    alignas(64) qml_tm_tenant_t tenants[QML_TM_MAX_TENANTS];
    std::atomic<uint32_t>       n_tenants { 0 };
    alignas(64) qml_tm_engine_t engine;
    std::mutex                  ev_mu;
    std::vector<qml_tm_event_t> ev;
    std::vector<uint64_t>       ev_user;     // user hash per ring entry (USER scope)
    std::vector<uint64_t>       ev_agent;
    uint64_t                    ev_seq = 0;  // events appended so far
};

// every counter added to atomically is naturally aligned inside its record (and the records start on a cache line)
static_assert(sizeof(qml_tm_tenant_t) % 8 == 0 && offsetof(qml_tm_tenant_t, requests) % 8 == 0 && offsetof(qml_tm_tenant_t, rejected) % 8 == 0 &&
                  offsetof(qml_tm_tenant_t, tokens_in) % 8 == 0 && offsetof(qml_tm_tenant_t, tokens_out) % 8 == 0 &&
                  offsetof(qml_tm_tenant_t, tokens_reused) % 8 == 0 && offsetof(qml_tm_tenant_t, tokens_recomputed) % 8 == 0 &&
                  offsetof(qml_tm_tenant_t, queued) % 4 == 0 && offsetof(qml_tm_tenant_t, in_flight) % 4 == 0 &&
                  offsetof(qml_tm_tenant_t, restore) % 8 == 0 && offsetof(qml_tm_tenant_t, ttft) % 8 == 0 && offsetof(qml_tm_tenant_t, queue_wait) % 8 == 0,
              "tenant counters naturally aligned");
static_assert(offsetof(qml_tm_engine_t, decode_steps) % 8 == 0 && offsetof(qml_tm_engine_t, tokens_out) % 8 == 0 &&
                  offsetof(qml_tm_engine_t, errors) % 8 == 0 && offsetof(qml_tm_engine_t, step) % 8 == 0,
              "engine counters naturally aligned");
static_assert(offsetof(qml_tm_hist_t, sum_us) % 8 == 0 && offsetof(qml_tm_hist_t, count) % 4 == 0 && offsetof(qml_tm_hist_t, bucket) % 4 == 0,
              "histogram counters naturally aligned");

namespace
{
//------------------------------------------------------------
//Func : find_ent
//probe for a key (caller holds tm->mu)
//  in: tm — telemetry; key — owner hash
//  in: for_insert — return the first free entry when the key is absent
// out: entry, or NULL
//------------------------------------------------------------
sess_ent_t * find_ent(qml_telemetry * tm, uint64_t key, bool for_insert)
{
    sess_ent_t * free_e = nullptr;
    for (uint32_t i = 0, h = QML_CAST(uint32_t, key ^ (key >> 32)); i <= tm->sess_mask; i++)
    {
        sess_ent_t & e = tm->sess[(h + i) & tm->sess_mask];
        if (e.used == 1 && e.rec.owner_hash == key)
            return &e;
        if (e.used != 1 && !free_e)
            free_e = &e;
        if (e.used == 0)
            break;
    }
    return for_insert ? free_e : nullptr;
}

//------------------------------------------------------------
//Func : snapshot
//consistent copy of a session record (seqlock read)
//  in: e — entry; out (out) — copy
// out: none
//------------------------------------------------------------
void snapshot(const sess_ent_t * e, qml_tm_session_t * out)
{
    for (;;)
    {
        uint32_t s0 = e->seq.load(std::memory_order_acquire);
        if (s0 & 1)
            continue;
        memcpy(out, &e->rec, sizeof *out);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (e->seq.load(std::memory_order_relaxed) == s0)
            return;
    }
}

//------------------------------------------------------------
//Func : find_tenant
//  in: tm — telemetry; tenant_id — tenant
// out: record, or NULL
//------------------------------------------------------------
qml_tm_tenant_t * find_tenant(qml_telemetry * tm, const char * tenant_id)
{
    const uint32_t n = tm->n_tenants.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < n; i++)
        if (!strncmp(tm->tenants[i].tenant_id, tenant_id, QML_TENANT_ID_MAX))
            return &tm->tenants[i];
    return nullptr;
}
} // namespace

//------------------------------------------------------------
//Func : qml_telemetry_create
//  in: max_sessions — session record slots
//  in: event_ring — ring entries (power of two)
//  in: out (out) — telemetry
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_telemetry_create(uint32_t max_sessions, uint32_t event_ring, qml_telemetry_t ** out)
{
    *out = nullptr;
    if (!max_sessions || !event_ring || (event_ring & (event_ring - 1)) || max_sessions > (1u << 28))
        return QML_ERR_INVALID_ARG;
    qml_telemetry * tm = new (std::nothrow) qml_telemetry;
    if (!tm)
        return QML_ERR_NO_MEMORY;
    uint32_t cap = 16;
    while (cap < 2 * max_sessions)
        cap <<= 1;
    try
    {
        tm->sess = std::vector<sess_ent_t>(cap);
        tm->ev.assign(event_ring, qml_tm_event_t());
        tm->ev_user.assign(event_ring, 0);
        tm->ev_agent.assign(event_ring, 0);
    }
    catch (...)
    {
        delete tm;
        return QML_ERR_NO_MEMORY;
    }
    tm->sess_mask = cap - 1;
    tm->max_sessions = max_sessions;
    memset(tm->tenants, 0, sizeof tm->tenants);
    memset(&tm->engine, 0, sizeof tm->engine);
    tm->engine.t_start_us = now_us();
    *out = tm;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_telemetry_destroy
//  in: tm (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_telemetry_destroy(qml_telemetry_t * tm)
{
    delete tm;
}

//------------------------------------------------------------
//Func : qml_tm_session_acquire
//record for a session, created on first use
//  in: tm — telemetry; id — session
// out: record pointer valid until qml_tm_session_release, NULL if slots are full
//------------------------------------------------------------
qml_tm_session_t * qml_tm_session_acquire(qml_telemetry_t * tm, const qml_identity_t * id)
{
    std::lock_guard<std::mutex> g(tm->mu);
    sess_ent_t * e = find_ent(tm, id->hash, true);
    if (!e)
        return nullptr;
    if (e->used == 1)
        return &e->rec;
    if (tm->n_sessions >= tm->max_sessions)
        return nullptr;
    e->seq.fetch_add(1, std::memory_order_acq_rel);
    memset(&e->rec, 0, sizeof e->rec);
    e->rec.owner_hash = id->hash;
    e->rec.tenant_hash = str_hash(id->tenant_id);
    e->rec.t_created_us = now_us();
    e->user_hash = user_hash_of(id->tenant_id, id->user_id);
    e->agent_hash = str_hash(id->agent_id);
    e->used = 1;
    e->seq.fetch_add(1, std::memory_order_release);
    tm->n_sessions++;
    return &e->rec;
}

//------------------------------------------------------------
//Func : qml_tm_session_release
//drops a session record (session deleted)
//  in: tm — telemetry; owner_hash — session identity hash
// out: none
//------------------------------------------------------------
void qml_tm_session_release(qml_telemetry_t * tm, uint64_t owner_hash)
{
    std::lock_guard<std::mutex> g(tm->mu);
    sess_ent_t * e = find_ent(tm, owner_hash, false);
    if (!e)
        return;
    e->used = 2;
    tm->n_sessions--;
}

//------------------------------------------------------------
//Func : qml_tm_write_begin
//seqlock: start of a group of field updates (one writer per session)
//  in: tm — telemetry; s — session record (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_tm_write_begin(qml_telemetry_t * tm, qml_tm_session_t * s)
{
    (void) tm;
    if (s)
    {
        QML_CAST(sess_ent_t *, QML_CAST(void *, s))->seq.fetch_add(1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
    }
}

//------------------------------------------------------------
//Func : qml_tm_write_end
//seqlock: end of the group; readers see the new values
//  in: tm — telemetry; s — session record (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_tm_write_end(qml_telemetry_t * tm, qml_tm_session_t * s)
{
    (void) tm;
    if (s)
        QML_CAST(sess_ent_t *, QML_CAST(void *, s))->seq.fetch_add(1, std::memory_order_release);
}

//------------------------------------------------------------
//Func : qml_tm_hist_add
//adds one latency sample to a histogram (atomic)
//  in: h — histogram; us — latency in microseconds
// out: none
//------------------------------------------------------------
void qml_tm_hist_add(qml_tm_hist_t * h, int64_t us)
{
    if (us < 0)
        us = 0;
    int b = 0;
    for (uint64_t v = QML_CAST(uint64_t, us); v && b < QML_TM_HIST_BUCKETS - 1; v >>= 1)
        b++;                                   // bucket b holds [2^(b-1), 2^b) us, bucket 0 holds 0
    __atomic_fetch_add(&h->sum_us, QML_CAST(uint64_t, us), __ATOMIC_RELAXED);
    __atomic_fetch_add(&h->count, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&h->bucket[b], 1u, __ATOMIC_RELAXED);
}

//------------------------------------------------------------
//Func : qml_tm_tenant
//aggregate record of a tenant, created on first use
//  in: tm — telemetry; tenant_id — tenant
// out: record pointer, NULL if the tenant table is full
//------------------------------------------------------------
qml_tm_tenant_t * qml_tm_tenant(qml_telemetry_t * tm, const char * tenant_id)
{
    if (!tenant_id || !*tenant_id)
        return nullptr;
    qml_tm_tenant_t * t = find_tenant(tm, tenant_id);
    if (t)
        return t;
    std::lock_guard<std::mutex> g(tm->mu);
    if ((t = find_tenant(tm, tenant_id)))
        return t;
    const uint32_t n = tm->n_tenants.load(std::memory_order_relaxed);
    if (n >= QML_TM_MAX_TENANTS)
        return nullptr;
    t = &tm->tenants[n];
    memset(t, 0, sizeof *t);
    t->tenant_hash = str_hash(tenant_id);
    snprintf(t->tenant_id, sizeof t->tenant_id, "%s", tenant_id);
    tm->n_tenants.store(n + 1, std::memory_order_release);
    return t;
}

//------------------------------------------------------------
//Func : qml_tm_tenant_at
//  in: tm — telemetry; i — index (creation order)
// out: record pointer, NULL past the last tenant
//------------------------------------------------------------
qml_tm_tenant_t * qml_tm_tenant_at(qml_telemetry_t * tm, uint32_t i)
{
    return tm && i < tm->n_tenants.load(std::memory_order_acquire) ? &tm->tenants[i] : nullptr;
}

//------------------------------------------------------------
//Func : qml_tm_engine
//  in: tm — telemetry
// out: engine-wide record
//------------------------------------------------------------
qml_tm_engine_t * qml_tm_engine(qml_telemetry_t * tm)
{
    return &tm->engine;
}

//------------------------------------------------------------
//Func : qml_tm_event
//appends an event; overwrites the oldest when the ring is full
//  in: tm — telemetry; type — qml_tm_event_type_t; id — session (NULL for engine events)
//  in: value0, value1 — event values
// out: none
//------------------------------------------------------------
void qml_tm_event(qml_telemetry_t * tm, qml_tm_event_type_t type, const qml_identity_t * id, int64_t value0,
                  int64_t value1)
{
    qml_tm_event_t e;
    memset(&e, 0, sizeof e);
    e.t_us = now_us();
    e.type = QML_CAST(uint16_t, type);
    e.value0 = value0;
    e.value1 = value1;
    uint64_t uh = 0, ah = 0;
    if (id)
    {
        e.owner_hash = id->hash;
        e.tenant_hash = str_hash(id->tenant_id);
        uh = user_hash_of(id->tenant_id, id->user_id);
        ah = str_hash(id->agent_id);
    }
    std::lock_guard<std::mutex> g(tm->ev_mu);
    const size_t i = tm->ev_seq & (tm->ev.size() - 1);
    e.seq = ++tm->ev_seq;
    tm->ev[i] = e;
    tm->ev_user[i] = uh;
    tm->ev_agent[i] = ah;
}

//------------------------------------------------------------
//Func : qml_telemetry_get_session
//consistent snapshot of one session
//  in: tm — telemetry; who — principal; id — session; out (out) — snapshot
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED
//------------------------------------------------------------
qml_status_t qml_telemetry_get_session(qml_telemetry_t * tm, const qml_principal_t * who, const qml_identity_t * id,
                                       qml_tm_session_t * out)
{
    if (!visible(who, str_hash(id->tenant_id), user_hash_of(id->tenant_id, id->user_id), str_hash(id->agent_id)))
        return QML_ERR_DENIED;
    std::lock_guard<std::mutex> g(tm->mu);
    const sess_ent_t * e = find_ent(tm, id->hash, false);
    if (!e)
        return QML_ERR_NOT_FOUND;
    snapshot(e, out);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_telemetry_list_sessions
//snapshots visible to the principal
//  in: tm — telemetry; who — principal; out (out), max — caller array
// out: number written (>= 0)
//------------------------------------------------------------
int32_t qml_telemetry_list_sessions(qml_telemetry_t * tm, const qml_principal_t * who, qml_tm_session_t * out,
                                    int32_t max)
{
    std::lock_guard<std::mutex> g(tm->mu);
    int32_t n = 0;
    for (const sess_ent_t & e : tm->sess)
    {
        if (n >= max)
            break;
        if (e.used == 1 && visible(who, e.rec.tenant_hash, e.user_hash, e.agent_hash))
            snapshot(&e, &out[n++]);
    }
    return n;
}

//------------------------------------------------------------
//Func : qml_telemetry_get_tenant
//consistent snapshot of a tenant aggregate
//  in: tm — telemetry; who — principal; tenant_id — tenant; out (out) — snapshot
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED
//------------------------------------------------------------
qml_status_t qml_telemetry_get_tenant(qml_telemetry_t * tm, const qml_principal_t * who, const char * tenant_id,
                                      qml_tm_tenant_t * out)
{
    if (!who || who->role == QML_PRINCIPAL_USER ||
        (who->role == QML_PRINCIPAL_TENANT && strncmp(who->tenant_id, tenant_id, QML_TENANT_ID_MAX)))
        return QML_ERR_DENIED;
    const qml_tm_tenant_t * t = find_tenant(tm, tenant_id);
    if (!t)
        return QML_ERR_NOT_FOUND;
    // counters one by one (each 8-byte load is atomic; the set is not one instant)
    const uint64_t * src = &t->tenant_hash;
    uint64_t * dst = &out->tenant_hash;
    const size_t n64 = offsetof(qml_tm_tenant_t, sessions_total) / 8;
    for (size_t i = 0; i < n64; i++)
        dst[i] = __atomic_load_n(&src[i], __ATOMIC_RELAXED);
    out->sessions_total = __atomic_load_n(&t->sessions_total, __ATOMIC_RELAXED);
    out->sessions_resident = __atomic_load_n(&t->sessions_resident, __ATOMIC_RELAXED);
    out->queued = __atomic_load_n(&t->queued, __ATOMIC_RELAXED);
    out->in_flight = __atomic_load_n(&t->in_flight, __ATOMIC_RELAXED);
    hist_copy(&out->ttft, &t->ttft);
    hist_copy(&out->queue_wait, &t->queue_wait);
    hist_copy(&out->restore, &t->restore);
    memcpy(out->tenant_id, t->tenant_id, sizeof out->tenant_id);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_telemetry_events
//events after seq visible to the principal (oldest first)
//  in: tm — telemetry; who — principal; after_seq — last seq the caller has
//  in: out (out), max — caller array
// out: number written (>= 0)
//------------------------------------------------------------
int32_t qml_telemetry_events(qml_telemetry_t * tm, const qml_principal_t * who, uint64_t after_seq,
                             qml_tm_event_t * out, int32_t max)
{
    std::lock_guard<std::mutex> g(tm->ev_mu);
    const uint64_t size = tm->ev.size();
    uint64_t first = tm->ev_seq > size ? tm->ev_seq - size + 1 : 1;   // oldest seq still in the ring
    if (after_seq + 1 > first)
        first = after_seq + 1;
    int32_t n = 0;
    for (uint64_t q = first; q <= tm->ev_seq && n < max; q++)
    {
        const size_t i = (q - 1) & (size - 1);
        const qml_tm_event_t & e = tm->ev[i];
        bool ok = e.owner_hash ? visible(who, e.tenant_hash, tm->ev_user[i], tm->ev_agent[i])
                               : (who && (who->role == QML_PRINCIPAL_ROOT || who->role == QML_PRINCIPAL_SERVICE));
        if (ok)
            out[n++] = e;
    }
    return n;
}

namespace
{
//------------------------------------------------------------
//Type : prom_t — bounded text writer
//------------------------------------------------------------
struct prom_t
{
    char * buf;
    size_t size;
    size_t len = 0;
    bool   overflow = false;
};

//------------------------------------------------------------
//Func : pf
//appends formatted text
//  in: w — writer; fmt, ... — printf format
// out: none (overflow flagged)
//------------------------------------------------------------
__attribute__((format(printf, 2, 3))) void pf(prom_t & w, const char * fmt, ...)
{
    if (w.overflow)
        return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(w.buf + w.len, w.size - w.len, fmt, ap);
    va_end(ap);
    if (n < 0 || QML_CAST(size_t, n) >= w.size - w.len)
        w.overflow = true;
    else
        w.len += QML_CAST(size_t, n);
}

//------------------------------------------------------------
//Func : prom_hist
//one Prometheus histogram from log2 microsecond buckets (le in seconds)
//  in: w — writer; name — metric; tenant — label value; h — histogram
// out: none
//------------------------------------------------------------
void prom_hist(prom_t & w, const char * name, const char * tenant, const qml_tm_hist_t * h)
{
    qml_tm_hist_t c;
    hist_copy(&c, h);
    uint64_t cum = 0;
    for (int b = 0; b < QML_TM_HIST_BUCKETS - 1; b++)
    {
        cum += c.bucket[b];
        pf(w, "%s_bucket{tenant=\"%s\",le=\"%.6f\"} %llu\n", name, tenant, QML_CAST(double, 1ull << b) * 1e-6,
           QML_CAST(unsigned long long, cum));
    }
    pf(w, "%s_bucket{tenant=\"%s\",le=\"+Inf\"} %u\n", name, tenant, c.count);
    pf(w, "%s_sum{tenant=\"%s\"} %.6f\n", name, tenant, QML_CAST(double, c.sum_us) * 1e-6);
    pf(w, "%s_count{tenant=\"%s\"} %u\n", name, tenant, c.count);
}
} // namespace

//------------------------------------------------------------
//Func : qml_telemetry_prometheus
//Prometheus text exposition for the principal's scope (TENANT: its tenant;
//SERVICE / ROOT: every tenant and the engine; USER: denied)
//  in: tm — telemetry; who — principal; buf (out), buf_size — destination
// out: bytes written, QML_ERR_DENIED, or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
int64_t qml_telemetry_prometheus(qml_telemetry_t * tm, const qml_principal_t * who, char * buf, size_t buf_size)
{
    if (!who || who->role == QML_PRINCIPAL_USER)
        return QML_ERR_DENIED;
    const bool all = who->role == QML_PRINCIPAL_ROOT || who->role == QML_PRINCIPAL_SERVICE;
    prom_t w { buf, buf_size };
    static const struct
    {
        const char * name;
        const char * type;
        size_t       off;
    } k_ctr[] = {
        { "qml_requests_total", "counter", offsetof(qml_tm_tenant_t, requests) },
        { "qml_rejected_total", "counter", offsetof(qml_tm_tenant_t, rejected) },
        { "qml_tokens_in_total", "counter", offsetof(qml_tm_tenant_t, tokens_in) },
        { "qml_tokens_out_total", "counter", offsetof(qml_tm_tenant_t, tokens_out) },
        { "qml_tokens_reused_total", "counter", offsetof(qml_tm_tenant_t, tokens_reused) },
        { "qml_tokens_recomputed_total", "counter", offsetof(qml_tm_tenant_t, tokens_recomputed) },
        { "qml_kv_bytes_l1", "gauge", offsetof(qml_tm_tenant_t, kv_bytes_l1) },
        { "qml_kv_bytes_l3", "gauge", offsetof(qml_tm_tenant_t, kv_bytes_l3) },
    };
    const uint32_t nt = tm->n_tenants.load(std::memory_order_acquire);
    for (const auto & c : k_ctr)
    {
        pf(w, "# TYPE %s %s\n", c.name, c.type);
        for (uint32_t i = 0; i < nt; i++)
        {
            const qml_tm_tenant_t & t = tm->tenants[i];
            if (!all && strncmp(t.tenant_id, who->tenant_id, QML_TENANT_ID_MAX))
                continue;
            uint64_t v = __atomic_load_n(QML_CAST(const uint64_t *, QML_CAST(const void *, QML_PTR_CAST(const uint8_t *, &t) + c.off)), __ATOMIC_RELAXED);
            pf(w, "%s{tenant=\"%s\"} %llu\n", c.name, t.tenant_id, QML_CAST(unsigned long long, v));
        }
    }
    static const struct
    {
        const char * name;
        size_t       off;
    } k_g32[] = {
        { "qml_sessions_resident", offsetof(qml_tm_tenant_t, sessions_resident) },
        { "qml_queued", offsetof(qml_tm_tenant_t, queued) },
        { "qml_in_flight", offsetof(qml_tm_tenant_t, in_flight) },
    };
    for (const auto & c : k_g32)
    {
        pf(w, "# TYPE %s gauge\n", c.name);
        for (uint32_t i = 0; i < nt; i++)
        {
            const qml_tm_tenant_t & t = tm->tenants[i];
            if (!all && strncmp(t.tenant_id, who->tenant_id, QML_TENANT_ID_MAX))
                continue;
            uint32_t v = __atomic_load_n(QML_CAST(const uint32_t *, QML_CAST(const void *, QML_PTR_CAST(const uint8_t *, &t) + c.off)), __ATOMIC_RELAXED);
            pf(w, "%s{tenant=\"%s\"} %u\n", c.name, t.tenant_id, v);
        }
    }
    static const struct
    {
        const char * name;
        size_t       off;
    } k_h[] = {
        { "qml_ttft_seconds", offsetof(qml_tm_tenant_t, ttft) },
        { "qml_queue_wait_seconds", offsetof(qml_tm_tenant_t, queue_wait) },
        { "qml_restore_seconds", offsetof(qml_tm_tenant_t, restore) },
    };
    for (const auto & c : k_h)
    {
        pf(w, "# TYPE %s histogram\n", c.name);
        for (uint32_t i = 0; i < nt; i++)
        {
            const qml_tm_tenant_t & t = tm->tenants[i];
            if (!all && strncmp(t.tenant_id, who->tenant_id, QML_TENANT_ID_MAX))
                continue;
            prom_hist(w, c.name, t.tenant_id, QML_PTR_CAST(const qml_tm_hist_t *, QML_PTR_CAST(const uint8_t *, &t) + c.off));
        }
    }
    if (all)
    {
        const qml_tm_engine_t & e = tm->engine;
        pf(w, "# TYPE qml_engine_slots gauge\nqml_engine_slots{state=\"total\"} %u\nqml_engine_slots{state=\"busy\"} %u\n",
           __atomic_load_n(&e.slots_total, __ATOMIC_RELAXED), __atomic_load_n(&e.slots_busy, __ATOMIC_RELAXED));
        pf(w, "# TYPE qml_engine_queue_depth gauge\nqml_engine_queue_depth %u\n", __atomic_load_n(&e.queue_depth, __ATOMIC_RELAXED));
        pf(w, "# TYPE qml_engine_background gauge\nqml_engine_background{state=\"queued\"} %u\nqml_engine_background{state=\"running\"} %u\n",
           __atomic_load_n(&e.background_queued, __ATOMIC_RELAXED), __atomic_load_n(&e.background_active, __ATOMIC_RELAXED));
        pf(w, "# TYPE qml_engine_decode_steps_total counter\nqml_engine_decode_steps_total %llu\n",
           QML_CAST(unsigned long long, __atomic_load_n(&e.decode_steps, __ATOMIC_RELAXED)));
        pf(w, "# TYPE qml_engine_tokens_out_total counter\nqml_engine_tokens_out_total %llu\n",
           QML_CAST(unsigned long long, __atomic_load_n(&e.tokens_out, __ATOMIC_RELAXED)));
        pf(w, "# TYPE qml_engine_errors_total counter\nqml_engine_errors_total %llu\n",
           QML_CAST(unsigned long long, __atomic_load_n(&e.errors, __ATOMIC_RELAXED)));
        pf(w, "# TYPE qml_engine_kv_pages gauge\nqml_engine_kv_pages{state=\"total\"} %llu\nqml_engine_kv_pages{state=\"free\"} %llu\n",
           QML_CAST(unsigned long long, __atomic_load_n(&e.kv_pages_total, __ATOMIC_RELAXED)),
           QML_CAST(unsigned long long, __atomic_load_n(&e.kv_pages_free, __ATOMIC_RELAXED)));
        float step;
        __atomic_load(&e.step_ms_ewma, &step, __ATOMIC_RELAXED);
        pf(w, "# TYPE qml_engine_step_ms gauge\nqml_engine_step_ms %.3f\n", QML_CAST(double, step));
        pf(w, "# TYPE qml_engine_uptime_seconds gauge\nqml_engine_uptime_seconds %.1f\n", QML_CAST(double, now_us() - e.t_start_us) * 1e-6);
        prom_hist(w, "qml_engine_step_seconds", "*", &e.step);
    }
    if (w.overflow)
        return QML_ERR_SHORT_BUFFER;
    return QML_CAST(int64_t, w.len);
}
