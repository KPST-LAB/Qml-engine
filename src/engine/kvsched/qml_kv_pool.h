// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/kvsched/qml_kv_pool.h
//
// Span-layout physical KV pool: per-slot contiguous virtual spans, token-major layout,
// physical memory mapped on demand.
//
//   virtual:  [slot 0 span][slot 1 span] ... one reservation, span = max_tokens x bytes_per_token
//             (rounded to the chunk size), uniform so ggml sees slot stride nb3 = span
//   in a span: token-major  [token][layer][K row | V row]
//   physical: chunks taken from a pre-created pool and mapped at the end of
//             a slot's mapped range. QML_KV_CHUNK_PAGES: chunk_pages x
//             granularity (2 MiB on CUDA). QML_KV_CHUNK_TOKEN_ALIGNED: the
//             token row stride is padded (multiple of 256 B, at most what
//             keeps lcm(granularity, stride) <= 64 MiB) and a chunk holds a
//             whole number of token rows — required for prefix sharing
//             (growth to 128K and quantized row padding: padding 0..4.6 %)
//   sharing:  qml_kv_pool_share_prefix maps the whole prefix chunks of one
//             slot read-only into another (same physical memory, reference
//             counted); the prefix becomes read-only in both (span experiment, shared-prefix correctness)
//
//   CUDA (device >= 0): cuMemAddressReserve / cuMemCreate / cuMemMap
//   host (device <  0): mmap(PROT_NONE, MAP_NORESERVE) reservation; chunks are ranges of one memfd,
//                       mapped MAP_SHARED | MAP_FIXED into a span (a chunk can be in two spans:
//                       shared prefix), zeroed by punching a hole (pages back to the kernel)
//
// Conditions from the span layout review:
//   - zero on reuse: a chunk returned by a slot is zeroed before any other
//     slot can map it (CUDA: one memset over the released range; host:
//     fallocate PUNCH_HOLE)
//   - bound check: qml_kv_pool_check() rejects a batch whose n_kv exceeds a
//     slot's mapped tokens — an out-of-range read faults and kills the context
//   - sync streams before release: callers synchronize streams using a slot
//     before releasing it
// A session keeps its slot while resident (remap is slower than a copy:
// VMM slot move by remap, span remap vs copy move); swap-out is
// copy_out + release. Host buffers of copy_out /
// copy_in use the pool's token_stride.

#ifndef QML_KV_POOL_H
#define QML_KV_POOL_H

#include "qml/qml_qkvf.h"

QML_EXTERN_C_BEGIN

typedef struct qml_kv_pool qml_kv_pool_t; // opaque

//------------------------------------------------------------
//Type : qml_kv_chunk_mode_t
//------------------------------------------------------------
typedef enum
{
    QML_KV_CHUNK_PAGES         = 0,   // chunk = chunk_pages x granularity; token rows may straddle chunks
    QML_KV_CHUNK_TOKEN_ALIGNED = 1,   // chunk = whole token rows (padded stride); prefix sharing possible
} qml_kv_chunk_mode_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_kv_pool_params_t
//------------------------------------------------------------
typedef struct
{
    uint64_t budget_bytes;     // physical KV memory (rounded down to whole chunks)
    uint32_t n_slots;          // spans
    uint32_t max_tokens;       // per slot (virtual only; no memory until used)
    uint32_t chunk_pages;      // granularity pages per chunk, 0 = 1 (VMM experiment: fewer map calls vs more waste)
    int32_t  device;           // CUDA device, -1 = host memory
    uint8_t  zero_on_alloc;    // 1 = zero again when mapped (debug; zero on reuse already zeroes on release)
    uint8_t  chunk_mode;       // qml_kv_chunk_mode_t
    uint16_t chunk_min_mib;    // TOKEN_ALIGNED: smallest chunk in MiB (0 = the aligned minimum); larger
                               // chunks need fewer map calls (span growth to 128K: B200 128K tokens 2 MiB 834 ms, 56 MiB 42 ms)
    uint8_t  block_chunks;     // TOKEN_ALIGNED: 1 = a chunk is one 256-row identity block when that is a whole number of
                               // mapping units (overrides chunk_min_mib)
    uint8_t  reserved[3];
} qml_kv_pool_params_t;

//------------------------------------------------------------
//Type : qml_kv_pool_stats_t
//------------------------------------------------------------
typedef struct
{
    uint64_t granularity;      // device page size (2 MiB CUDA; host chunks also in 2 MiB units)
    uint64_t chunk_bytes;
    uint64_t span_bytes;       // per slot
    uint64_t bytes_per_token;
    uint32_t chunks_total;
    uint32_t chunks_free;
    uint32_t slots_bound;
    uint32_t n_slots;          // spans (the pool tensor covers n_slots * span_bytes)
    uint64_t token_stride;     // bytes between token rows (>= bytes_per_token; padded in TOKEN_ALIGNED)
    uint32_t tokens_per_chunk; // TOKEN_ALIGNED: rows per chunk, 0 otherwise
    uint32_t chunks_shared;    // chunks mapped by more than one slot
    uint64_t map_calls;        // cumulative
    uint64_t zeroed_bytes;     // cumulative (zero on reuse)
    uint64_t chunks_reclaimed; // cumulative: chunks taken back from slots past their used tokens (pool out of chunks)
    uint32_t prefixes_held;    // shared prefixes held (qml_kv_pool_prefix_hold)
    uint32_t reserved2;
    uint64_t prefix_maps;      // cumulative: prefixes mapped into a slot
    uint64_t chunks_unshared;  // cumulative: shared chunks copied on write
} qml_kv_pool_stats_t;

//------------------------------------------------------------
//Type : qml_kv_slot_info_t
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;       // 0 = unbound
    uint64_t base;             // device / host address of the slot span
    uint32_t mapped_tokens;    // tokens covered by mapped chunks
    uint32_t n_chunks;
    uint32_t ro_tokens;        // rows [0, ro_tokens) are read-only (shared prefix); writes below are refused
    uint32_t reserved;
} qml_kv_slot_info_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_kv_pool_create
//reserves n_slots spans and creates budget_bytes of physical chunks
//  in: g — KV geometry (bytes_per_token and K/V row sizes)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_UNSUPPORTED (no VMM on the device)
//------------------------------------------------------------
qml_status_t qml_kv_pool_create(const qml_qkvf_geometry_t * g, const qml_kv_pool_params_t * p,
                                qml_kv_pool_t ** out);

//------------------------------------------------------------
//Func : qml_kv_pool_destroy
//releases every slot (zeroed), frees the chunks and the reservation
//  in: kp — pool (NULL is a no-op)
// out: none
//------------------------------------------------------------
void         qml_kv_pool_destroy(qml_kv_pool_t * kp);

//------------------------------------------------------------
//Func : qml_kv_pool_bind / qml_kv_pool_release
//bind: give an unbound slot to a session (no memory mapped yet)
//release: unmap all chunks of the slot, zero them (zero on reuse), return them to the pool
// out: QML_OK, QML_ERR_BUSY (slot bound to another owner), QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_kv_pool_bind(qml_kv_pool_t * kp, uint32_t slot, uint64_t owner_hash);

//------------------------------------------------------------
//Func : qml_kv_pool_release
//unbinds a slot and returns its chunks after zeroing them (zero on reuse)
//  in: kp — pool
//  in: slot — slot index
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_release(qml_kv_pool_t * kp, uint32_t slot);

//------------------------------------------------------------
//Func : qml_kv_pool_set_used
//tokens a slot still needs after its KV got shorter (TAWT cut, rewind). reserve raises the count; when the pool
//runs out, reserve takes back other slots' mapped chunks past their count (zeroed, largest surplus first)
//  in: kp, slot; n_tokens — tokens in use
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_kv_pool_set_used(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens);

//------------------------------------------------------------
//Func : qml_kv_pool_reserve
//makes sure tokens [0, n_tokens) of the slot are backed by memory; out of chunks, it first takes back other slots'
//chunks past their used tokens (qml_kv_pool_set_used)
// out: QML_OK, QML_ERR_NO_MEMORY (pool exhausted: caller evicts), QML_ERR_INVALID_ARG (> max_tokens)
//------------------------------------------------------------
qml_status_t qml_kv_pool_reserve(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens);

//------------------------------------------------------------
//Func : qml_kv_pool_reserve_early
//qml_kv_pool_reserve for rows a later pass writes: only out of free chunks (nothing is taken back from other slots), the
//slot's used tokens as they were. The later reserve call then has nothing left to map
//  in: kp, slot; n_tokens — tokens to back
// out: QML_OK; QML_EMPTY (no free chunks for it: nothing done), otherwise as qml_kv_pool_reserve
//------------------------------------------------------------
qml_status_t qml_kv_pool_reserve_early(qml_kv_pool_t * kp, uint32_t slot, uint32_t n_tokens);

//------------------------------------------------------------
//Func : qml_kv_pool_check (bound check)
//  in: slots, n_kv, n — the batch about to run
// out: QML_OK, or QML_ERR_MAKE(QML_MOD_KVSCHED, QML_E_INVALID_ARG) naming the first bad slot
//------------------------------------------------------------
qml_status_t qml_kv_pool_check(const qml_kv_pool_t * kp, const uint32_t * slots, const uint32_t * n_kv, uint32_t n);

//------------------------------------------------------------
//addressing (token-major)
//------------------------------------------------------------

//------------------------------------------------------------
//Func : qml_kv_pool_base
//address of slot 0's span (base of the ggml pool tensor)
//  in: kp — pool
// out: device or host address
//------------------------------------------------------------
uint64_t qml_kv_pool_base(const qml_kv_pool_t * kp);          // span of slot 0

//------------------------------------------------------------
//Func : qml_kv_pool_span
//bytes between slot spans (ggml nb3)
//  in: kp — pool
// out: bytes
//------------------------------------------------------------
uint64_t qml_kv_pool_span(const qml_kv_pool_t * kp);          // nb3 for ggml views

//------------------------------------------------------------
//Func : qml_kv_pool_k_offset
//offset of a layer's K row inside one token
//  in: kp — pool
//  in: layer — layer index
// out: bytes
//------------------------------------------------------------
uint64_t qml_kv_pool_k_offset(const qml_kv_pool_t * kp, uint32_t layer);  // inside a token

//------------------------------------------------------------
//Func : qml_kv_pool_v_offset
//offset of a layer's V row inside one token
//  in: kp — pool
//  in: layer — layer index
// out: bytes
//------------------------------------------------------------
uint64_t qml_kv_pool_v_offset(const qml_kv_pool_t * kp, uint32_t layer);

//------------------------------------------------------------
//Func : qml_kv_pool_slot_info
//owner, base address and mapped extent of a slot
//  in: kp — pool
//  in: slot — slot index
//  in: out (out) — info, zeroed for an invalid slot
// out: none
//------------------------------------------------------------
void     qml_kv_pool_slot_info(const qml_kv_pool_t * kp, uint32_t slot, qml_kv_slot_info_t * out);

//------------------------------------------------------------
//Func : qml_kv_pool_share_prefix
//read-only shared prefix: gives dst the first n_tokens rows of src without copying the whole
//chunks: they are mapped read-only into dst (same physical memory, reference
//counted) and switched to read-only in src too, so neither can change the
//shared rows; the rows of a final partial chunk are copied into a private
//chunk of dst. The caller decides who may share (same tenant, same model,
//same token prefix — the pool does not see tenants or tokens).
//  in: kp — pool (QML_KV_CHUNK_TOKEN_ALIGNED; CUDA or host)
//  in: src_slot — bound slot holding at least n_tokens mapped rows
//  in: dst_slot — bound slot with no mapped chunks
//  in: n_tokens — prefix rows
//  in: out_shared (out) — rows shared without copy (multiple of tokens_per_chunk), NULL allowed
// out: QML_OK, QML_ERR_UNSUPPORTED (chunk mode), QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_share_prefix(qml_kv_pool_t * kp, uint32_t src_slot, uint32_t dst_slot, uint32_t n_tokens,
                                      uint32_t * out_shared);

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_hold
//holds a shared prefix: the whole chunks of the slot's rows [0, n_tokens) become read-only
//(in that slot too) and are kept by the pool with one reference; the rows past the last whole chunk are copied into a
//chunk of the prefix. At most 8 prefixes are held (the least recently used goes). CUDA token-aligned pools
//  in: kp; key — the prefix's identity (shared-prefix session hash); src_slot — a slot holding the rows; n_tokens
// out: QML_OK (also when already held), QML_ERR_UNSUPPORTED, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_prefix_hold(qml_kv_pool_t * kp, uint64_t key, uint32_t src_slot, uint32_t n_tokens);

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_map
//a held prefix into a bound, empty slot: its whole chunks mapped read-only (no copy), the tail rows copied into a private
//chunk; writes below the read-only rows later copy those chunks first (qml_kv_pool_unshare)
//  in: kp; key; dst_slot; out_rows (out, may be NULL) — rows now in the slot
// out: QML_OK, QML_ERR_NOT_FOUND (not held), QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_prefix_map(qml_kv_pool_t * kp, uint64_t key, uint32_t dst_slot, uint32_t * out_rows);

//------------------------------------------------------------
//Func : qml_kv_pool_prefix_drop
//  in: kp; key
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_kv_pool_prefix_drop(qml_kv_pool_t * kp, uint64_t key);

//------------------------------------------------------------
//Func : qml_kv_pool_unshare
//copy-on-write: the slot's read-only rows become its own (chunks another holder maps are copied; the pool's row writers do
//this by themselves, kernels that write rows need it called first)
//  in: kp; slot
// out: QML_OK, QML_ERR_UNSUPPORTED (host pool), QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_unshare(qml_kv_pool_t * kp, uint32_t slot);

//------------------------------------------------------------
//Func : qml_kv_pool_copy_slot
//copies token rows [0, n) of one slot into another on the device (a forked answer of the same
//prompt, OpenAI n > 1); dst is reserved for n rows here
//  in: kp — pool; src, dst — bound slots; n — rows (mapped in src)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_copy_slot(qml_kv_pool_t * kp, uint32_t src, uint32_t dst, uint32_t n);

//------------------------------------------------------------
//Func : qml_kv_pool_copy_out / qml_kv_pool_copy_in
//tokens [pos0, pos0 + n) of a slot <-> a host buffer, one contiguous copy
//(segment capture and restore; VMM segment capture copy). stream = cudaStream_t or NULL; host
//pools copy synchronously.
// out: QML_OK, QML_ERR_INVALID_ARG (range not mapped)
//------------------------------------------------------------
qml_status_t qml_kv_pool_copy_out(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n,
                                  void * host_dst, void * stream);

//------------------------------------------------------------
//Func : qml_kv_pool_copy_in
//host to tokens [pos0, pos0 + n) of a slot, one contiguous copy (segment restore)
//  in: kp, slot, pos0, n — target range
//  in: host_src — source
//  in: stream — cudaStream_t or NULL (synchronous)
// out: QML_OK, QML_ERR_INVALID_ARG (range not mapped), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_copy_in(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n,
                                 const void * host_src, void * stream);

//------------------------------------------------------------
//Func : qml_kv_pool_move_rows
//moves token rows inside a slot on the device (TAWT: the kept tail goes down
//to the end of the kept prefix). Overlapping ranges are allowed: a move to
//lower rows copies in pieces no longer than the distance, front first.
//  in: kp — pool; slot — span
//  in: from, to, n — source rows [from, from + n), target rows [to, to + n)
//  in: stream — cudaStream_t, NULL = synchronous
// out: QML_OK, QML_ERR_INVALID_ARG (outside the mapped rows, into read-only rows, to > from), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_move_rows(qml_kv_pool_t * kp, uint32_t slot, uint32_t from, uint32_t to, uint32_t n, void * stream);

//------------------------------------------------------------
//Func : qml_kv_pool_dev_rows
//address of token rows [pos0, pos0 + n) of a slot's span, for a kernel that reads or writes them in place (the span
//is one virtual range: rows of mapped chunks are contiguous, token_stride bytes apart)
//  in: kp — pool; slot; pos0, n — rows; write — 1: the rows must not be in the read-only shared prefix
//  in: out (out) — device address (host pool: host address)
// out: QML_OK, QML_ERR_INVALID_ARG (outside the mapped rows, into read-only rows)
//------------------------------------------------------------
qml_status_t qml_kv_pool_dev_rows(qml_kv_pool_t * kp, uint32_t slot, uint32_t pos0, uint32_t n, int write, void ** out);

//------------------------------------------------------------
//Func : qml_kv_pool_write_bytes
//host bytes into a slot's span at a byte offset (streaming restore: the
//payload arrives in pieces that do not follow token rows). Asynchronous on
//stream; the source must stay valid until the stream reaches the copy.
//  in: kp — pool; slot — span
//  in: byte_off — offset from the span base (row t starts at t x token_stride)
//  in: src, bytes — host source (pinned for overlap)
//  in: stream — cudaStream_t, NULL = synchronous
// out: QML_OK, QML_ERR_INVALID_ARG (outside the mapped rows or into read-only rows), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kv_pool_write_bytes(qml_kv_pool_t * kp, uint32_t slot, uint64_t byte_off, const void * src, uint64_t bytes,
                                     void * stream);

//------------------------------------------------------------
//Func : qml_kv_pool_add_device
//a mirror pool on another GPU (qml_serve --gpus): the same geometry and parameters on device, every later slot operation
//(bind, reserve, release, prefixes, copies) run on it too; its layers own bytes [byte_lo, byte_hi) of a token row, which
//qml_kv_pool_copy_out takes from it. qml_kv_pool_dev_rows then refuses (a token's rows on more than one GPU). Call before
//any slot is bound
//  in: kp; device; byte_lo, byte_hi
// out: QML_OK, QML_ERR_INVALID_ARG, or the creation's failure
qml_status_t qml_kv_pool_add_device(qml_kv_pool_t * kp, int32_t device, uint64_t byte_lo, uint64_t byte_hi);

//Func : qml_kv_pool_add_part
//a pool on another GPU with rows of its own width (qml_serve --gpus: that GPU's layers' bytes of a token alone), every later
//slot operation run on it too as on a mirror; the budget scaled by the widths. Only for a geometry of plain rows (n_layer 0:
//the sliding-window ring); qml_kv_pool_copy_in / write_bytes / copy_out are refused from then on. Call before any slot is bound
//  in: kp; device; bytes_per_token — the rows' width on that GPU
// out: QML_OK, QML_ERR_INVALID_ARG, or the creation's failure
qml_status_t qml_kv_pool_add_part(qml_kv_pool_t * kp, int32_t device, uint64_t bytes_per_token);

//Func : qml_kv_pool_on_device
//the pool of a GPU: kp on its own device, its mirror on another (qml_kv_pool_add_device)
//  in: kp; device
// out: the pool, or NULL
qml_kv_pool_t * qml_kv_pool_on_device(const qml_kv_pool_t * kp, int32_t device);

//Func : qml_kv_pool_stats
//pool counters (chunks, map calls, zeroed bytes)
//  in: kp — pool
//  in: out (out) — stats
// out: none
//------------------------------------------------------------
void qml_kv_pool_stats(const qml_kv_pool_t * kp, qml_kv_pool_stats_t * out);

QML_EXTERN_C_END

#endif // QML_KV_POOL_H
