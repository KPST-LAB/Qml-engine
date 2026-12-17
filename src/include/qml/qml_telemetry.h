// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_telemetry.h
//
// Telemetry: per-session progress, KV placement, restore hits, storage
// size and token counts; per-tenant and engine aggregates; an event ring.
//
// Write side (engine threads, hot path):
//   - a session is processed by one request at a time (per-session queue),
//     so each session record has exactly one writer. The writer updates the
//     record in place between qml_tm_write_begin / qml_tm_write_end
//     (seqlock); no lock, no allocation, relaxed atomics only.
//   - tenant and engine aggregates are atomic adds.
// Read side (exporters, any thread):
//   - qml_telemetry_get_* copy a consistent snapshot (seqlock retry).
// Export (telemetry/, server/):
//   - HTTP (libevent): GET /metrics (Prometheus text, tenant-scoped labels),
//     GET /v1/qml/sessions/{key}/telemetry and /v1/qml/tenants/{id}/telemetry (JSON),
//     GET /v1/qml/events (server-sent events from the event ring)
//   - SQLite qml_telemetry_sample: periodic per-session/tenant rows for history
//   - later: DDS topic qml/telemetry (extension module)
// Access: every export call takes the requesting principal; a USER sees its
// own sessions, a TENANT admin its tenant, ROOT everything. Telemetry never
// contains token ids or text — counts, sizes and times only.

#ifndef QML_TELEMETRY_H
#define QML_TELEMETRY_H

#include "qml_identity.h"

QML_EXTERN_C_BEGIN

#define QML_TM_HIST_BUCKETS 24   // log2 microsecond buckets: [0,1) [1,2) [2,4) ... up to ~8 s and above

//------------------------------------------------------------
//Type : qml_tm_phase_t — where the session's current request is
//------------------------------------------------------------
typedef enum
{
    QML_TM_IDLE      = 0, // no request in flight
    QML_TM_QUEUED    = 1, // waiting in the per-session / tenant queue
    QML_TM_RESTORING = 2, // KV being materialized (L2 / L3 / rebuild)
    QML_TM_PREFILL   = 3,
    QML_TM_DECODE    = 4,
    QML_TM_CAPTURE   = 5, // KV segment being written after the turn
    QML_TM_FAILED    = 6,
} qml_tm_phase_t;

//------------------------------------------------------------
//Type : qml_tm_event_type_t — event ring entries
//------------------------------------------------------------
typedef enum
{
    QML_TM_EV_REQ_START    = 1,
    QML_TM_EV_RESTORE_DONE = 2,  // value0 = tokens restored, value1 = source tier
    QML_TM_EV_FIRST_TOKEN  = 3,  // value0 = ttft us
    QML_TM_EV_REQ_DONE     = 4,  // value0 = tokens generated, value1 = status
    QML_TM_EV_CAPTURE      = 5,  // value0 = segment bytes, value1 = seg_id
    QML_TM_EV_EVICT        = 6,  // value0 = bytes, value1 = from tier
    QML_TM_EV_TAWT         = 7,  // value0 = tokens archived
    QML_TM_EV_REJECT       = 8,  // value1 = status (QUOTA, DENIED)
    QML_TM_EV_ERROR        = 9,  // value1 = status
} qml_tm_event_type_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_tm_hist_t — latency histogram (log2 us buckets)
//------------------------------------------------------------
typedef struct
{
    uint64_t sum_us;
    uint32_t count;
    uint32_t bucket[QML_TM_HIST_BUCKETS];
    uint32_t reserved;
} qml_tm_hist_t;

//------------------------------------------------------------
//Type : qml_tm_session_t — one session's telemetry record
//------------------------------------------------------------
typedef struct
{
    // identity
    uint64_t owner_hash;          // qml_identity_t.hash
    uint64_t tenant_hash;         // FNV-1a of tenant_id
    int64_t  t_created_us;
    int64_t  t_last_active_us;

    // current (or last) request progress
    uint64_t req_id;
    int64_t  t_req_start_us;
    int64_t  queue_wait_us;       // admission -> slot acquired
    int64_t  restore_us;          // slot acquired -> KV ready
    int64_t  ttft_us;             // request start -> first token sent
    uint32_t n_prompt;            // new-turn tokens (+ injected)
    uint32_t n_prefilled;         // of n_prompt, computed so far
    uint32_t n_generated;
    uint32_t n_predict;           // target, 0 = until end-of-turn
    float    prefill_tps;
    float    decode_tps;

    // KV placement
    uint64_t kv_bytes_l1;         // device pages mapped (span layout)
    uint64_t kv_bytes_l2;         // pinned host copy
    uint64_t kv_bytes_l3;         // READY segments in the store
    uint32_t kv_tokens_l1;        // tokens resident on the device
    uint32_t kv_pages_l1;         // 2 MiB pages mapped
    uint32_t n_segments;          // READY I-SKV segments
    uint32_t chain_tokens;        // tokens covered by the READY chain
    uint16_t kv_dtype;            // qml_dtype_t
    uint8_t  tier;                // highest tier holding the KV (qml_kv_tier_t)
    uint8_t  phase;               // qml_tm_phase_t
    uint32_t reserved0;

    // restore hits (cumulative)
    uint32_t n_requests;
    uint32_t hit_resident;        // KV already on the device
    uint32_t hit_l2;              // restored from host RAM
    uint32_t hit_l3;              // restored from store segments
    uint32_t hit_prefix;          // part restored, tail prefilled (PREFIX)
    uint32_t rebuild;             // nothing usable, prefilled from QTF (REBUILD)
    uint64_t tokens_reused;       // tokens not recomputed thanks to stored KV
    uint64_t tokens_recomputed;   // tokens prefilled again (rebuild / prefix tail)

    // storage
    uint64_t tokenlog_tokens;     // live QTF length
    uint64_t archive_tokens;      // tokens moved out by TAWT
    uint64_t store_bytes;         // meta rows (estimate) + L3 payload

    // tokens (cumulative)
    uint64_t tokens_in;           // user-sent tokens
    uint64_t tokens_out;          // generated tokens
    uint64_t tokens_injected;     // retrieval / connector tokens placed by the engine
} qml_tm_session_t;

//------------------------------------------------------------
//Type : qml_tm_tenant_t — tenant aggregate
//------------------------------------------------------------
typedef struct
{
    uint64_t      tenant_hash;
    uint64_t      requests;
    uint64_t      rejected;        // quota / denied
    uint64_t      tokens_in;
    uint64_t      tokens_out;
    uint64_t      tokens_reused;
    uint64_t      tokens_recomputed;
    uint64_t      kv_bytes_l1;
    uint64_t      kv_bytes_l2;
    uint64_t      kv_bytes_l3;
    uint64_t      store_bytes;
    uint32_t      sessions_total;
    uint32_t      sessions_resident;
    uint32_t      queued;
    uint32_t      in_flight;
    qml_tm_hist_t ttft;
    qml_tm_hist_t queue_wait;
    qml_tm_hist_t restore;
    char          tenant_id[QML_TENANT_ID_MAX];
} qml_tm_tenant_t;

//------------------------------------------------------------
//Type : qml_tm_engine_t — whole-process view
//------------------------------------------------------------
typedef struct
{
    int64_t       t_start_us;
    uint64_t      gpu_mem_total;
    uint64_t      gpu_mem_used;
    uint64_t      kv_pages_total;      // span-layout page pool
    uint64_t      kv_pages_free;
    uint64_t      l2_bytes_used;
    uint64_t      l2_bytes_budget;
    uint64_t      sqlite_bytes;        // qml.db + WAL
    uint64_t      lmdb_bytes_used;
    uint64_t      lmdb_map_bytes;
    uint64_t      decode_steps;
    uint64_t      tokens_out;
    uint64_t      errors;
    uint32_t      slots_total;
    uint32_t      slots_busy;
    uint32_t      queue_depth;
    float         step_ms_ewma;        // decode step time
    float         load_gbps;           // last model load
    uint32_t      reserved;
    uint8_t       model_fp[32];
    qml_tm_hist_t step;
    // fields added later go here, after the fixed layout of the earlier ones
    uint32_t      background_queued;   // of queue_depth / slots_busy: background requests (priority 1)
    uint32_t      background_active;
    // counted at every pass (tokens_out above is added when a request ends): a rate over a short interval (GET /v1/qml/monitor)
    uint64_t      tokens_decoded;      // tokens of the requests that were generating in the pass (one a request)
    uint64_t      tokens_prefilled;    // prompt tokens computed in the pass
} qml_tm_engine_t;

//------------------------------------------------------------
//Type : qml_tm_event_t — one event ring entry
//------------------------------------------------------------
typedef struct
{
    int64_t  t_us;
    uint64_t seq;                // monotonically increasing, for consumers to resume
    uint64_t owner_hash;
    uint64_t tenant_hash;
    int64_t  value0;
    int64_t  value1;
    uint16_t type;               // qml_tm_event_type_t
    uint16_t reserved[3];
} qml_tm_event_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_tm_hist_t) % 8 == 0, "qml_tm_hist_t size multiple of 8");
QML_STATIC_ASSERT(sizeof(qml_tm_session_t) % 8 == 0, "qml_tm_session_t size multiple of 8");
QML_STATIC_ASSERT(sizeof(qml_tm_event_t) == 56, "qml_tm_event_t layout");

typedef struct qml_telemetry qml_telemetry_t; // opaque

//------------------------------------------------------------
//Func : qml_telemetry_create
//creates the telemetry tables and the event ring
//  in: max_sessions — session record slots
//  in: event_ring — ring entries (power of two)
//  in: out (out) — telemetry
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_telemetry_create(uint32_t max_sessions, uint32_t event_ring, qml_telemetry_t ** out);

//------------------------------------------------------------
//Func : qml_telemetry_destroy
//frees the telemetry tables
//  in: tm (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void         qml_telemetry_destroy(qml_telemetry_t * tm);

//------------------------------------------------------------
//write side (engine internal; one writer per session)
//------------------------------------------------------------
//Func : qml_tm_session_acquire — record for a session, created on first use
// out: record pointer valid until qml_tm_session_release, NULL if slots are full
QML_API qml_tm_session_t * qml_tm_session_acquire(qml_telemetry_t * tm, const qml_identity_t * id);

//------------------------------------------------------------
//Func : qml_tm_session_release
//drops a session record (session deleted)
//  in: tm — telemetry
//  in: owner_hash — session identity hash
// out: none
//------------------------------------------------------------
QML_API void               qml_tm_session_release(qml_telemetry_t * tm, uint64_t owner_hash);  // session deleted

//Func : qml_tm_write_begin / qml_tm_write_end — seqlock around a group of field updates

//------------------------------------------------------------
//Func : qml_tm_write_begin
//seqlock: start of a group of field updates (one writer per session)
//  in: tm — telemetry
//  in: s — session record
// out: none
//------------------------------------------------------------
QML_API void qml_tm_write_begin(qml_telemetry_t * tm, qml_tm_session_t * s);

//------------------------------------------------------------
//Func : qml_tm_write_end
//seqlock: end of the group; readers see the new values
//  in: tm — telemetry
//  in: s — session record
// out: none
//------------------------------------------------------------
QML_API void qml_tm_write_end(qml_telemetry_t * tm, qml_tm_session_t * s);

//------------------------------------------------------------
//Func : qml_tm_hist_add
//adds one latency sample to a histogram (atomic)
//  in: h — histogram
//  in: us — latency in microseconds
// out: none
//------------------------------------------------------------
QML_API void qml_tm_hist_add(qml_tm_hist_t * h, int64_t us);

//------------------------------------------------------------
//Func : qml_tm_tenant
//aggregate record of a tenant, created on first use
//  in: tm — telemetry
//  in: tenant_id — tenant
// out: record pointer, NULL if the tenant table is full
//------------------------------------------------------------
QML_API qml_tm_tenant_t * qml_tm_tenant(qml_telemetry_t * tm, const char * tenant_id);

//------------------------------------------------------------
//Func : qml_tm_tenant_at
//aggregate record of the i-th tenant seen (creation order)
//  in: tm — telemetry; i — index
// out: record pointer, NULL past the last tenant
//------------------------------------------------------------
QML_API qml_tm_tenant_t * qml_tm_tenant_at(qml_telemetry_t * tm, uint32_t i);

//------------------------------------------------------------
//Func : qml_tm_engine
//engine-wide record
//  in: tm — telemetry
// out: record pointer
//------------------------------------------------------------
QML_API qml_tm_engine_t * qml_tm_engine(qml_telemetry_t * tm);

//------------------------------------------------------------
//Func : qml_tm_event
//appends an event; overwrites the oldest when the ring is full
//  in: tm — telemetry
//  in: type — qml_tm_event_type_t
//  in: id — session (NULL for engine events)
//  in: value0, value1 — event values
// out: none
//------------------------------------------------------------
QML_API void qml_tm_event(qml_telemetry_t * tm, qml_tm_event_type_t type, const qml_identity_t * id,
                          int64_t value0, int64_t value1);

//------------------------------------------------------------
//read side (exporters; access checked against the principal)
//------------------------------------------------------------
//Func : qml_telemetry_get_session — consistent snapshot of one session
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED
QML_API qml_status_t qml_telemetry_get_session(qml_telemetry_t * tm, const qml_principal_t * who,
                                               const qml_identity_t * id, qml_tm_session_t * out);

//Func : qml_telemetry_list_sessions — snapshots visible to the principal
//  in: out (out), max — caller array
// out: number written (>= 0) or a negative qml_status_t
QML_API int32_t qml_telemetry_list_sessions(qml_telemetry_t * tm, const qml_principal_t * who,
                                            qml_tm_session_t * out, int32_t max);

//------------------------------------------------------------
//Func : qml_telemetry_get_tenant
//consistent snapshot of a tenant aggregate
//  in: tm — telemetry
//  in: who — requesting principal
//  in: tenant_id — tenant
//  in: out (out) — snapshot
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED
//------------------------------------------------------------
QML_API qml_status_t qml_telemetry_get_tenant(qml_telemetry_t * tm, const qml_principal_t * who,
                                              const char * tenant_id, qml_tm_tenant_t * out);

//Func : qml_telemetry_events — events after seq visible to the principal
// out: number written (>= 0)
QML_API int32_t qml_telemetry_events(qml_telemetry_t * tm, const qml_principal_t * who, uint64_t after_seq,
                                     qml_tm_event_t * out, int32_t max);

//Func : qml_telemetry_prometheus — Prometheus text exposition for the principal's scope
// out: bytes written, or QML_ERR_SHORT_BUFFER
QML_API int64_t qml_telemetry_prometheus(qml_telemetry_t * tm, const qml_principal_t * who,
                                         char * buf, size_t buf_size);

QML_EXTERN_C_END

#endif // QML_TELEMETRY_H
