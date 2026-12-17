// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/sched/qml_sched.h
//
// Request ordering of the engine (M7). Pure bookkeeping, no GPU and no
// threads: the engine loop calls it under its own lock.
//
//   per-session serial queue : requests of one session run one at a time,
//                              in arrival order (a turn needs the previous
//                              turn's tokens)
//   tenant fair share        : among tenants with a runnable session the
//                              one with the smallest virtual time
//                              (served cost / weight) goes next; a tenant
//                              that was idle restarts at the smallest
//                              virtual time of the busy tenants, so idling
//                              earns no credit
//   admission caps           : queued requests per tenant and per session,
//                              requests per second (token bucket); a refused
//                              request is QML_ERR_QUOTA (HTTP 429)
//   active cap               : running requests per tenant (policy
//                              max_resident_slots) and in total (slots)
//   background priority      : a background item (agents, batch work) starts
//                              only when no foreground item of any tenant can
//                              start, and at most max_background of them run at
//                              once, so slots stay free for chats that come
//                              later (a running request is never preempted)
//
// Items are opaque pointers owned by the caller.

#ifndef QML_SCHED_H
#define QML_SCHED_H

#include "qml/qml_identity.h"

QML_EXTERN_C_BEGIN

typedef struct qml_sched qml_sched_t; // opaque

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_sched_params_t
//------------------------------------------------------------
typedef struct
{
    uint32_t max_active;            // running requests in total (= engine slots)
    uint32_t max_queued_tenant;     // default per tenant (0 = unlimited)
    uint32_t max_queued_session;    // per session (0 = unlimited)
    uint32_t max_background;        // running background items (0 = max_active / 4, at least 1)
} qml_sched_params_t;

//------------------------------------------------------------
//Type : qml_sched_tenant_t — policy of one tenant in the scheduler
//------------------------------------------------------------
typedef struct
{
    uint32_t weight;                // fair-share weight (0 -> 1)
    uint32_t max_active;            // running requests (0 = no tenant cap)
    uint32_t max_queued;            // waiting requests (0 = params default)
    uint32_t max_rps;               // admissions per second (0 = unlimited); burst = max_rps
} qml_sched_tenant_t;

//------------------------------------------------------------
//Type : qml_sched_usage_t — live counters of one tenant
//------------------------------------------------------------
typedef struct
{
    uint64_t served;                // cost charged so far (tokens)
    uint64_t admitted;
    uint64_t rejected;
    double   vtime;                 // served / weight, adjusted on wake-up
    uint32_t queued;
    uint32_t active;
    uint32_t queued_background;     // of queued / active: background items
    uint32_t active_background;
} qml_sched_usage_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_sched_create
//  in: p — parameters
//  in: out (out) — scheduler
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_sched_create(const qml_sched_params_t * p, qml_sched_t ** out);

//------------------------------------------------------------
//Func : qml_sched_destroy
//  in: s — scheduler (NULL is a no-op); queued items are not touched
// out: none
//------------------------------------------------------------
void qml_sched_destroy(qml_sched_t * s);

//------------------------------------------------------------
//Func : qml_sched_set_tenant
//sets or replaces a tenant's policy (tenants without one get weight 1, no caps)
//  in: s — scheduler; tenant_id — tenant; t — policy
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_sched_set_tenant(qml_sched_t * s, const char * tenant_id, const qml_sched_tenant_t * t);

//------------------------------------------------------------
//Func : qml_sched_admit
//queues an item behind the session's earlier requests
//  in: s — scheduler; tenant_id — tenant; owner_hash — session
//  in: item — caller's request (non-NULL, not queued elsewhere)
//  in: cost — tokens charged when the item starts (prompt length estimate)
//  in: now_us — admission time (token bucket)
// out: QML_OK, QML_ERR_QUOTA (tenant / session queue full, rate exceeded)
//------------------------------------------------------------
qml_status_t qml_sched_admit(qml_sched_t * s, const char * tenant_id, uint64_t owner_hash, void * item,
                             uint64_t cost, int64_t now_us);

//------------------------------------------------------------
//Func : qml_sched_admit_ex
//qml_sched_admit with a priority class
//  in: s; tenant_id; owner_hash; item; cost; now_us — as qml_sched_admit
//  in: background — 1 = background item (starts after every runnable foreground item, within max_background)
// out: QML_OK, QML_ERR_QUOTA, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_sched_admit_ex(qml_sched_t * s, const char * tenant_id, uint64_t owner_hash, void * item,
                                uint64_t cost, int64_t now_us, int background);

//------------------------------------------------------------
//Func : qml_sched_next
//dequeues the next runnable item: a session with no running request, of an
//eligible tenant with the smallest virtual time; the session becomes busy
//  in: s — scheduler
// out: item, or NULL when nothing can start now
//------------------------------------------------------------
void * qml_sched_next(qml_sched_t * s);

//------------------------------------------------------------
//Func : qml_sched_done
//ends a running item: the session becomes runnable again, extra cost charged
//  in: s — scheduler; item — item returned by qml_sched_next
//  in: extra_cost — tokens charged at the end (generated tokens)
// out: QML_OK, QML_ERR_NOT_FOUND (not running)
//------------------------------------------------------------
qml_status_t qml_sched_done(qml_sched_t * s, void * item, uint64_t extra_cost);

//------------------------------------------------------------
//Func : qml_sched_cancel
//removes a waiting item (client gone before it started)
//  in: s — scheduler; item — queued item
// out: QML_OK, QML_ERR_NOT_FOUND (not waiting: running, done or unknown)
//------------------------------------------------------------
qml_status_t qml_sched_cancel(qml_sched_t * s, void * item);

//------------------------------------------------------------
//Func : qml_sched_usage
//  in: s — scheduler; tenant_id — tenant; out (out) — counters
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_sched_usage(const qml_sched_t * s, const char * tenant_id, qml_sched_usage_t * out);

//------------------------------------------------------------
//Func : qml_sched_counts
//  in: s — scheduler; queued (out), active (out) — totals (NULL allowed)
// out: none
//------------------------------------------------------------
void qml_sched_counts(const qml_sched_t * s, uint32_t * queued, uint32_t * active);

//------------------------------------------------------------
//Func : qml_sched_counts_background
//  in: s — scheduler; queued (out), active (out) — background items of the totals (NULL allowed)
// out: none
//------------------------------------------------------------
void qml_sched_counts_background(const qml_sched_t * s, uint32_t * queued, uint32_t * active);

QML_EXTERN_C_END

#endif // QML_SCHED_H
