// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/bus/qml_topic.h — in-process topic message layer
//
// Asynchronous work between engine modules goes through named topics
// ("qml/<area>/<name>") instead of hand-made queues. No DDS inside the
// process; a DDS bridge for external modules may later publish / subscribe
// the same names.
//
//   topic    : n_shards bounded MPSC rings (Vyukov sequence cells). A message
//              goes to shard (key mod n_shards): messages of one key keep their
//              publish order and never run at the same time; other keys run in
//              parallel on the other shards.
//   slot     : header (pack(1), 32 B) + inline payload up to slot_bytes - 32,
//              or a pointer handed over with its free function (large data)
//   delivery : one worker thread per shard calls the handler, or (n_workers 0)
//              the owner drains the topic itself with qml_topic_poll
//   full     : publish waits up to timeout_us for a free cell, then
//              QML_ERR_QUOTA (timeout 0 = refuse at once: back-pressure)
//   barrier  : qml_topic_drain_key waits until every message of the key
//              published before the call has been handled (shard barrier)
//   fan-out  : every subscriber (qml_topic_subscribe) gets every message, in
//              subscription order, on the shard's worker; a slow subscriber
//              should re-publish to a topic of its own
//   bus      : a registry of topics by name (lookup, stats, Prometheus text);
//              a later DDS bridge for external modules maps the same names
// Measured (topic experiment, i7-5820K): 6 - 14 M msg/s with 1 - 8 producers vs 0.4 - 4.3
// M msg/s for a mutex + deque + condition variable queue; per-key order and
// no concurrent handling of a key under 8 producers x 500,000 messages.
//
// Usage rules (each break was shown to deadlock or crash):
//   - a handler must not wait on its own shard: no publish into its own topic
//     without a time limit, no drain_key of its own topic, no destroy of its own topic
//   - topics whose handlers publish into each other (or into a poll-only topic the
//     publishing thread itself polls) form a cycle: keep the messages in flight at or
//     below the sum of the ring capacities, or use a time limit and handle QUOTA
//   - a poll-only topic is polled by one thread at a time
//   - destroy only after every producer stopped publishing

#ifndef QML_TOPIC_H
#define QML_TOPIC_H

#include "qml/qml_types.h"

QML_EXTERN_C_BEGIN

typedef struct qml_topic qml_topic_t; // opaque
typedef struct qml_bus qml_bus_t;     // opaque

#define QML_MSG_PTR 0x0001            // payload is a pointer handed over (qml_msg_t.ptr / free_fn)

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_msg_t — message header as the handler sees it
//------------------------------------------------------------
typedef struct
{
    uint64_t key;          // ordering key (session owner_hash, 0 = none)
    uint64_t seq;          // per-shard publish sequence
    int64_t  t_pub_us;     // publish time (monotonic)
    uint32_t len;          // payload bytes
    uint16_t topic_id;
    uint16_t flags;        // QML_MSG_*
    const void * data;     // payload (inline copy, or the handed-over pointer)
} qml_msg_t;

//------------------------------------------------------------
//Type : qml_topic_params_t
//------------------------------------------------------------
typedef struct
{
    uint32_t capacity;     // cells per shard (power of two)
    uint32_t slot_bytes;   // inline payload bytes per cell
    uint16_t n_shards;     // ordering shards = worker threads (>= 1)
    uint16_t topic_id;
    uint8_t  poll_only;    // 1 = no workers: the owner calls qml_topic_poll
    uint8_t  reserved[3];
    char     name[64];     // "qml/<area>/<name>"
} qml_topic_params_t;

//------------------------------------------------------------
//Type : qml_topic_stats_t
//------------------------------------------------------------
typedef struct
{
    uint64_t published;
    uint64_t handled;
    uint64_t refused;      // QML_ERR_QUOTA (full past the timeout)
    uint64_t waits;        // publishes that had to wait for a free cell
    uint32_t depth;        // queued now (all shards)
    uint32_t reserved;
} qml_topic_stats_t;

QML_PACK_END

//------------------------------------------------------------
//Type : qml_topic_fn — handler (worker thread, or the qml_topic_poll caller)
//------------------------------------------------------------
typedef void (*qml_topic_fn)(void * user, const qml_msg_t * m);

//------------------------------------------------------------
//Func : qml_topic_create
//standalone topic (not in a bus)
//  in: p — parameters; fn, user — first subscriber (NULL allowed: add with qml_topic_subscribe)
//  in: out (out) — topic
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_topic_create(const qml_topic_params_t * p, qml_topic_fn fn, void * user, qml_topic_t ** out);

//------------------------------------------------------------
//Func : qml_topic_destroy
//stops the workers after the queued messages are handled (drain), then frees
//  in: t — topic (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_topic_destroy(qml_topic_t * t);

//------------------------------------------------------------
//Func : qml_topic_publish
//copies a payload into the next cell of the key's shard
//  in: t — topic; key — ordering key; data, len — payload (len <= slot_bytes)
//  in: timeout_us — wait for a free cell (0 = refuse at once, < 0 = forever)
// out: QML_OK, QML_ERR_QUOTA (full), QML_ERR_INVALID_ARG (too long), QML_ERR_STATE (stopping)
//------------------------------------------------------------
qml_status_t qml_topic_publish(qml_topic_t * t, uint64_t key, const void * data, uint32_t len, int64_t timeout_us);

//------------------------------------------------------------
//Func : qml_topic_publish_ptr
//hands a buffer over (no copy); free_fn(ptr) runs after the handler
//  in: t — topic; key; ptr, len — buffer; free_fn — releases it (NULL = caller keeps it)
//  in: timeout_us — as qml_topic_publish
// out: as qml_topic_publish (on an error the buffer stays the caller's)
//------------------------------------------------------------
qml_status_t qml_topic_publish_ptr(qml_topic_t * t, uint64_t key, void * ptr, uint32_t len, void (*free_fn)(void *),
                                   int64_t timeout_us);

//------------------------------------------------------------
//Func : qml_topic_poll
//poll-only topics: handles up to max queued messages on the calling thread
//  in: t — topic; max — messages (0 = all queued now)
// out: messages handled
//------------------------------------------------------------
uint32_t qml_topic_poll(qml_topic_t * t, uint32_t max);

//------------------------------------------------------------
//Func : qml_topic_drain_key
//waits until every message of key published before this call was handled
//  in: t — topic; key; timeout_us — < 0 = forever
// out: QML_OK, QML_TIMEOUT
//------------------------------------------------------------
qml_status_t qml_topic_drain_key(qml_topic_t * t, uint64_t key, int64_t timeout_us);

//------------------------------------------------------------
//Func : qml_topic_stats
//  in: t — topic; out (out) — counters
// out: none
//------------------------------------------------------------
void qml_topic_stats(const qml_topic_t * t, qml_topic_stats_t * out);

//------------------------------------------------------------
//Func : qml_topic_subscribe
//adds a subscriber: it gets every message published from now on (fan-out)
//  in: t — topic; fn, user — handler
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_topic_subscribe(qml_topic_t * t, qml_topic_fn fn, void * user);

//------------------------------------------------------------
//Func : qml_bus_create
//  in: out (out) — empty registry
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_bus_create(qml_bus_t ** out);

//------------------------------------------------------------
//Func : qml_bus_destroy
//destroys the topics in reverse creation order (each drains first)
//  in: b — bus (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_bus_destroy(qml_bus_t * b);

//------------------------------------------------------------
//Func : qml_bus_topic
//creates a topic and registers it by name
//  in: b — bus; p — parameters (name unique); fn, user — first subscriber (NULL allowed)
//  in: out (out) — topic (owned by the bus)
// out: QML_OK, QML_ERR_INVALID_ARG (name taken / bad parameters), QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_bus_topic(qml_bus_t * b, const qml_topic_params_t * p, qml_topic_fn fn, void * user, qml_topic_t ** out);

//------------------------------------------------------------
//Func : qml_bus_remove
//unregisters a topic and destroys it (queued messages are handled first)
//  in: b — bus; t — topic of this bus (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_bus_remove(qml_bus_t * b, qml_topic_t * t);

//------------------------------------------------------------
//Func : qml_bus_find
//  in: b — bus; name — topic name
// out: the topic, NULL if none
//------------------------------------------------------------
qml_topic_t * qml_bus_find(qml_bus_t * b, const char * name);

//------------------------------------------------------------
//Func : qml_bus_prometheus
//appends Prometheus lines for every topic (published, handled, refused, waits, depth)
//  in: b — bus; buf (out), size — destination
// out: bytes written, or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
QML_API int64_t qml_bus_prometheus(qml_bus_t * b, char * buf, size_t size);

QML_EXTERN_C_END

#endif // QML_TOPIC_H
