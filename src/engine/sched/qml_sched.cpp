// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/sched/qml_sched.cpp — per-session serial queues and tenant fair
// share (see qml_sched.h). Not thread safe: the engine calls it under its lock.

#include "engine/sched/qml_sched.h"
#include "common/qml_common.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <new>
#include <string>
#include <unordered_map>

namespace
{
//------------------------------------------------------------
//Type : sess_t — one session's serial queue
//------------------------------------------------------------
struct sess_t
{
    std::deque<void *> q;          // waiting items in arrival order
    void *             running = nullptr;
    std::string        tenant;
    bool               in_ready = false;
    bool               ready_bg = false;     // in the tenant's background ready list (its head item is background)
};

//------------------------------------------------------------
//Type : tenant_t — fair-share state of one tenant
//------------------------------------------------------------
struct tenant_t
{
    qml_sched_tenant_t   pol = { 1, 0, 0, 0 };
    qml_sched_usage_t    use;
    std::deque<uint64_t> ready;    // sessions with a waiting foreground head item and none running
    std::deque<uint64_t> ready_bg; // the same with a background head item
    double               bucket = 0.0;
    int64_t              bucket_us = 0;
    tenant_t() { memset(&use, 0, sizeof use); }
};

//------------------------------------------------------------
//Type : item_t — where an item is
//------------------------------------------------------------
struct item_t
{
    uint64_t owner = 0;
    uint64_t cost = 0;
    bool     running = false;
    bool     bg = false;
};
} // namespace

//------------------------------------------------------------
//Type : qml_sched — scheduler state
//------------------------------------------------------------
struct qml_sched
{
    qml_sched_params_t                     p;
    std::unordered_map<std::string, tenant_t> tenants;
    std::unordered_map<uint64_t, sess_t>     sessions;
    std::unordered_map<void *, item_t>       items;
    uint32_t                               n_queued = 0;
    uint32_t                               n_active = 0;
    uint32_t                               n_queued_bg = 0;
    uint32_t                               n_active_bg = 0;
};

namespace
{
//------------------------------------------------------------
//Func : busy
//  in: t — tenant
// out: true when the tenant has waiting or running requests
//------------------------------------------------------------
bool busy(const tenant_t & t)
{
    return t.use.queued || t.use.active;
}

//------------------------------------------------------------
//Func : wake_vtime
//virtual time for a tenant that becomes busy: no credit for the idle time
//  in: s — scheduler; me — the waking tenant
// out: smallest virtual time among the other busy tenants (own vtime if larger)
//------------------------------------------------------------
double wake_vtime(const qml_sched * s, const tenant_t * me)
{
    double v = -1.0;
    for (const auto & kv : s->tenants)
        if (&kv.second != me && busy(kv.second) && (v < 0.0 || kv.second.use.vtime < v))
            v = kv.second.use.vtime;
    return v < 0.0 ? me->use.vtime : std::max(v, me->use.vtime);
}

//------------------------------------------------------------
//Func : charge
//  in: t — tenant; cost — tokens
// out: none
//------------------------------------------------------------
void charge(tenant_t & t, uint64_t cost)
{
    t.use.served += cost;
    t.use.vtime += QML_CAST(double, cost) / QML_CAST(double, std::max<uint32_t>(1, t.pol.weight));
}
//------------------------------------------------------------
//Func : make_ready
//puts a session with a waiting head item and none running into its tenant's ready list of the head's class
//  in: s — scheduler; t — its tenant; owner; ss — the session
// out: none
//------------------------------------------------------------
void make_ready(qml_sched * s, tenant_t & t, uint64_t owner, sess_t & ss)
{
    ss.ready_bg = s->items[ss.q.front()].bg;
    (ss.ready_bg ? t.ready_bg : t.ready).push_back(owner);
    ss.in_ready = true;
}

//------------------------------------------------------------
//Func : unready
//  in: t — tenant; owner; ss — a session in a ready list
// out: none (taken out of it)
//------------------------------------------------------------
void unready(tenant_t & t, uint64_t owner, sess_t & ss)
{
    std::deque<uint64_t> & l = ss.ready_bg ? t.ready_bg : t.ready;
    l.erase(std::find(l.begin(), l.end(), owner));
    ss.in_ready = false;
}
} // namespace

//------------------------------------------------------------
//Func : qml_sched_create
//  in: p — parameters
//  in: out (out) — scheduler
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_sched_create(const qml_sched_params_t * p, qml_sched_t ** out)
{
    *out = nullptr;
    if (!p || !p->max_active)
        return QML_ERR_INVALID_ARG;
    qml_sched * s = new (std::nothrow) qml_sched;
    if (!s)
        return QML_ERR_NO_MEMORY;
    s->p = *p;
    if (!s->p.max_background)
        s->p.max_background = std::max<uint32_t>(1, p->max_active / 4);
    *out = s;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sched_destroy
//  in: s — scheduler (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_sched_destroy(qml_sched_t * s)
{
    delete s;
}

//------------------------------------------------------------
//Func : qml_sched_set_tenant
//  in: s — scheduler; tenant_id — tenant; t — policy
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_sched_set_tenant(qml_sched_t * s, const char * tenant_id, const qml_sched_tenant_t * t)
{
    if (!tenant_id || !*tenant_id || !t)
        return QML_ERR_INVALID_ARG;
    tenant_t & e = s->tenants[tenant_id];
    e.pol = *t;
    if (!e.pol.weight)
        e.pol.weight = 1;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sched_admit
//  in: s — scheduler; tenant_id — tenant; owner_hash — session; item — request
//  in: cost — tokens charged at start; now_us — admission time
// out: QML_OK, QML_ERR_QUOTA, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_sched_admit(qml_sched_t * s, const char * tenant_id, uint64_t owner_hash, void * item,
                             uint64_t cost, int64_t now_us)
{
    return qml_sched_admit_ex(s, tenant_id, owner_hash, item, cost, now_us, 0);
}

//------------------------------------------------------------
//Func : qml_sched_admit_ex
//  in: s; tenant_id; owner_hash; item; cost; now_us; background
// out: QML_OK, QML_ERR_QUOTA, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_sched_admit_ex(qml_sched_t * s, const char * tenant_id, uint64_t owner_hash, void * item,
                                uint64_t cost, int64_t now_us, int background)
{
    if (!item || !tenant_id || !*tenant_id || s->items.count(item))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "admit: no item / tenant, or item queued twice");
    tenant_t & t = s->tenants[tenant_id];
    const uint32_t max_q = t.pol.max_queued ? t.pol.max_queued : s->p.max_queued_tenant;
    auto si = s->sessions.find(owner_hash);
    if (si != s->sessions.end() && si->second.tenant != tenant_id)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "admit: session %016llx belongs to tenant %s",
                             QML_CAST(unsigned long long, owner_hash), si->second.tenant.c_str());   // one session, one tenant
    const size_t sq = si == s->sessions.end() ? 0 : si->second.q.size();
    bool over = (max_q && t.use.queued >= max_q) || (s->p.max_queued_session && sq >= s->p.max_queued_session);
    if (!over && t.pol.max_rps)
    {
        // token bucket: refill max_rps per second, burst max_rps
        if (!t.bucket_us)
        {
            t.bucket = t.pol.max_rps;
            t.bucket_us = now_us;
        }
        t.bucket = std::min<double>(t.pol.max_rps, t.bucket + QML_CAST(double, now_us - t.bucket_us) * 1e-6 * t.pol.max_rps);
        t.bucket_us = now_us;
        if (t.bucket < 1.0)
            over = true;
        else
            t.bucket -= 1.0;
    }
    if (over)
    {
        t.use.rejected++;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_QUOTA), "tenant %s: queue / rate limit", tenant_id);
    }
    if (!busy(t))
        t.use.vtime = wake_vtime(s, &t);
    sess_t & ss = s->sessions[owner_hash];
    ss.tenant = tenant_id;
    ss.q.push_back(item);
    s->items[item] = { owner_hash, cost, false, background != 0 };
    t.use.queued++;
    t.use.admitted++;
    s->n_queued++;
    if (background)
    {
        t.use.queued_background++;
        s->n_queued_bg++;
    }
    if (!ss.running && !ss.in_ready)
        make_ready(s, t, owner_hash, ss);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sched_next
//  in: s — scheduler
// out: item, or NULL when nothing can start now
//------------------------------------------------------------
void * qml_sched_next(qml_sched_t * s)
{
    if (s->n_active >= s->p.max_active)
        return nullptr;
    // foreground first; background only when no foreground item can start, within max_background
    tenant_t * best = nullptr;
    bool bg = false;
    for (int pass = 0; pass < 2 && !best; pass++)
    {
        if (pass == 1 && s->n_active_bg >= s->p.max_background)
            break;
        for (auto & kv : s->tenants)
        {
            tenant_t & t = kv.second;
            if ((pass ? t.ready_bg : t.ready).empty() || (t.pol.max_active && t.use.active >= t.pol.max_active))
                continue;
            if (!best || t.use.vtime < best->use.vtime)
                best = &t;
        }
        bg = pass == 1;
    }
    if (!best)
        return nullptr;
    std::deque<uint64_t> & l = bg ? best->ready_bg : best->ready;
    const uint64_t owner = l.front();
    l.pop_front();
    sess_t & ss = s->sessions[owner];
    ss.in_ready = false;
    void * item = ss.q.front();
    ss.q.pop_front();
    ss.running = item;
    item_t & it = s->items[item];
    it.running = true;
    best->use.queued--;
    best->use.active++;
    s->n_queued--;
    s->n_active++;
    if (it.bg)
    {
        best->use.queued_background--;
        best->use.active_background++;
        s->n_queued_bg--;
        s->n_active_bg++;
    }
    charge(*best, it.cost);
    return item;
}

//------------------------------------------------------------
//Func : qml_sched_done
//  in: s — scheduler; item — running item; extra_cost — tokens charged at the end
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_sched_done(qml_sched_t * s, void * item, uint64_t extra_cost)
{
    auto ii = s->items.find(item);
    if (ii == s->items.end() || !ii->second.running)
        return QML_ERR_NOT_FOUND;
    const uint64_t owner = ii->second.owner;
    const bool bg = ii->second.bg;
    s->items.erase(ii);
    sess_t & ss = s->sessions[owner];
    tenant_t & t = s->tenants[ss.tenant];
    ss.running = nullptr;
    t.use.active--;
    s->n_active--;
    if (bg)
    {
        t.use.active_background--;
        s->n_active_bg--;
    }
    charge(t, extra_cost);
    if (!ss.q.empty())
        make_ready(s, t, owner, ss);
    else
        s->sessions.erase(owner);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sched_cancel
//  in: s — scheduler; item — waiting item
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_sched_cancel(qml_sched_t * s, void * item)
{
    auto ii = s->items.find(item);
    if (ii == s->items.end() || ii->second.running)
        return QML_ERR_NOT_FOUND;
    const uint64_t owner = ii->second.owner;
    const bool bg = ii->second.bg;
    s->items.erase(ii);
    sess_t & ss = s->sessions[owner];
    tenant_t & t = s->tenants[ss.tenant];
    const bool was_head = ss.q.front() == item;
    ss.q.erase(std::find(ss.q.begin(), ss.q.end(), item));
    t.use.queued--;
    s->n_queued--;
    if (bg)
    {
        t.use.queued_background--;
        s->n_queued_bg--;
    }
    if (ss.in_ready && (ss.q.empty() || was_head))
    {
        unready(t, owner, ss);
        if (!ss.q.empty())
            make_ready(s, t, owner, ss);              // the new head may be of the other class
    }
    if (ss.q.empty() && !ss.running)
        s->sessions.erase(owner);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sched_usage
//  in: s — scheduler; tenant_id — tenant; out (out) — counters
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_sched_usage(const qml_sched_t * s, const char * tenant_id, qml_sched_usage_t * out)
{
    auto ti = s->tenants.find(tenant_id ? tenant_id : "");
    if (ti == s->tenants.end())
        return QML_ERR_NOT_FOUND;
    *out = ti->second.use;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sched_counts
//  in: s — scheduler; queued (out), active (out) — totals (NULL allowed)
// out: none
//------------------------------------------------------------
void qml_sched_counts(const qml_sched_t * s, uint32_t * queued, uint32_t * active)
{
    if (queued)
        *queued = s->n_queued;
    if (active)
        *active = s->n_active;
}

//------------------------------------------------------------
//Func : qml_sched_counts_background
//  in: s — scheduler; queued (out), active (out) — background items (NULL allowed)
// out: none
//------------------------------------------------------------
void qml_sched_counts_background(const qml_sched_t * s, uint32_t * queued, uint32_t * active)
{
    if (queued)
        *queued = s->n_queued_bg;
    if (active)
        *active = s->n_active_bg;
}
