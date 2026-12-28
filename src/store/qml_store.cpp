// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/qml_store.cpp — store facade: transaction order, fencing, eviction.
//
// Rules this file owns (the store design's remaining defects and conditions):
//   - lock epoch fencing: every session write runs inside one meta
//     transaction that first checks the caller's lock epoch (fence); a
//     taken-over session rejects the old owner's writes with QML_ERR_BUSY
//   - durable token log: log_append returns after a durable commit
//     (SQLite WAL synchronous=FULL)
//   - READY + version in one transaction: seg_put writes a WRITING row ->
//     blob payload -> one transaction that flips the row READY and bumps
//     the session version / chain fields
//   - sweep grace: sweep never touches WRITING segments younger than
//     sweep_grace_ms
// A full blob store (or the L3 budget) evicts whole segment chains of
// sessions nobody holds, least recently used first; when that is not
// enough the new segment is dropped and the session falls back to its
// token log (restore = prefill), never losing state.

#include "store/qml_token_rec_v1.h"
#include "store/qml_store_backend.h"
#include "common/qml_env.h"
#include "security/qml_secret.h"
#include "store/sqlite/qml_sqlite_store.h"
#include "store/lmdb/qml_lmdb_store.h"
#include "security/qml_keyring.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <openssl/crypto.h>

#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <sys/file.h>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <set>
#include <unistd.h>
#include <dlfcn.h>
#include <unordered_map>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : gjob_t — one write waiting for a group commit
//------------------------------------------------------------
struct gjob_t
{
    const std::function<qml_status_t()> * body;
    qml_status_t                          r;
    bool                                  done;
    char                                  detail[256];   // error detail (the leader's thread recorded it)
};

//------------------------------------------------------------
//Type : store_t — facade state (public struct first)
//------------------------------------------------------------
struct store_t
{
    qml_store_t pub;
    std::mutex  mu;      // one meta transaction at a time on the connection
    // group commit: writes queue here while a group runs; the next caller to find no
    // leader runs everything queued in one transaction
    std::mutex              gmu;
    std::condition_variable gcv;
    std::vector<gjob_t *>   gq;
    bool                    gleader = false;
    // encryption option: DEKs of the sessions seen (unwrapped once, wiped when the session goes)
    qml_keyring_t *         kr = nullptr;
    std::mutex              kmu;
    // owner -> DEK, empty = not encrypted; the DEKs live in dump-excluded, locked slots (qml_secret.h)
    std::unordered_map<uint64_t, std::vector<uint8_t, qml_secret_alloc<uint8_t>>> deks;
    int                     enc_threads = 8;
    // session MAC: with a keyring, segments of sessions without the encryption option carry an
    // AES-256 GMAC per stored chunk; the key of the current KEK is derived once
    bool                    mac_on = false;
    uint8_t                 mac_key[QML_MAC_KEY_BYTES];
    uint8_t                 mac_kek_id[16];
    std::atomic<uint64_t>   mac_verified { 0 };
    std::atomic<uint64_t>   mac_absent { 0 };
    // state anchor
    struct anchor_ent_t
    {
        int64_t  version = 0;
        int64_t  n_tokens = 0;
        int64_t  stamp_us = 0;           // wall clock of the record: the later one wins when files are merged
        uint32_t flags = 0;              // 1 = deleted
    };
    std::mutex                                 amu;
    std::condition_variable                    acv;
    std::string                                apath;
    uint8_t                                    akey[32];
    uint8_t                                    akek_id[16];
    bool                                       aon = false;
    bool                                       adirty = false;
    bool                                       astop = false;
    std::thread                                aflush;
    std::unordered_map<uint64_t, anchor_ent_t> amap;
    uint32_t                                   astate = 0, aaudit_back = 0, arolled = 0, amissing = 0;
    std::atomic<uint64_t>                      arefused { 0 };
};

//------------------------------------------------------------
//Func : SS
//  in: s — public handle
// out: facade state
//------------------------------------------------------------
inline store_t * SS(qml_store_t * s)
{
    return QML_PTR_CAST(store_t *, s);
}

//------------------------------------------------------------
//Func : key_of
//the session's DEK when it has the encryption option (unwrapped once, then cached)
//  in: s — store; owner_hash — session; dek (out, QML_DEK_BYTES); encrypted (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (encrypted session, no keyring), keyring errors
//------------------------------------------------------------
qml_status_t key_of(qml_store_t * s, uint64_t owner_hash, uint8_t * dek, bool * encrypted);

//------------------------------------------------------------
//Func : forget_key
//  in: s — store; owner_hash — session (its cached DEK wiped)
// out: none
//------------------------------------------------------------
void forget_key(qml_store_t * s, uint64_t owner_hash)
{
    store_t * f = SS(s);
    std::lock_guard<std::mutex> g(f->kmu);
    auto it = f->deks.find(owner_hash);
    if (it == f->deks.end())
        return;
    if (!it->second.empty())
        qml_secret_cleanse(it->second.data(), it->second.size());
    f->deks.erase(it);
}

//------------------------------------------------------------
//Func : M
//  in: s — store
// out: meta backend
//------------------------------------------------------------
inline qml_meta_backend_t * M(qml_store_t * s)
{
    return s->meta;
}

//------------------------------------------------------------
//Func : B
//  in: s — store
// out: blob backend
//------------------------------------------------------------
inline qml_blob_backend_t * B(qml_store_t * s)
{
    return s->blob;
}

const size_t k_dek_entries_max = 65536;   // key_of: cached session entries before the empty ones are dropped

//------------------------------------------------------------
//Func : key_of
//  in: s — store; owner_hash; dek (out); encrypted (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, keyring errors
//------------------------------------------------------------
qml_status_t key_of(qml_store_t * s, uint64_t owner_hash, uint8_t * dek, bool * encrypted)
{
    store_t * f = SS(s);
    {
        std::lock_guard<std::mutex> g(f->kmu);
        auto it = f->deks.find(owner_hash);
        if (it != f->deks.end())
        {
            *encrypted = !it->second.empty();
            if (*encrypted)
                memcpy(dek, it->second.data(), QML_DEK_BYTES);
            return QML_OK;
        }
    }
    qml_session_key_t key;
    qml_status_t r;
    {
        std::lock_guard<std::mutex> g(f->mu);
        r = M(s)->ops->key_get(M(s), owner_hash, &key);
    }
    std::vector<uint8_t, qml_secret_alloc<uint8_t>> v;
    if (r == QML_OK)
    {
        if (!f->kr)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED),
                                 "session %016llx has the encryption option and no keyring is set", QML_CAST(unsigned long long, owner_hash));
        v.resize(QML_DEK_BYTES);
        r = qml_keyring_unwrap(f->kr, &key, v.data());
        qml_secret_cleanse(&key, sizeof key);
        if (r != QML_OK)
            return r;
    }
    else if (!QML_IS(r, QML_E_NOT_FOUND))
        return r;
    *encrypted = !v.empty();
    if (*encrypted)
        memcpy(dek, v.data(), QML_DEK_BYTES);
    std::lock_guard<std::mutex> g(f->kmu);
    // the "no encryption" entries (empty) are only a cache of the key table: past k_dek_entries_max sessions they are
    // dropped and read again when used (one entry per session ever written grew without end)
    if (f->deks.size() >= k_dek_entries_max)
        for (auto it = f->deks.begin(); it != f->deks.end();)
            it = it->second.empty() ? f->deks.erase(it) : std::next(it);
    f->deks[owner_hash] = std::move(v);
    return QML_OK;
}

//------------------------------------------------------------
//Func : seg_ad
//  in: seg — segment row
// out: associated data of its chunks (chunk_index 0)
//------------------------------------------------------------
qml_aead_ad_t seg_ad(const qml_iskv_segment_t * seg)
{
    qml_aead_ad_t ad;
    memset(&ad, 0, sizeof ad);
    ad.owner_hash = seg->key.owner_hash;
    ad.session_version = seg->session_version;
    ad.seg_id = seg->key.seg_id;
    return ad;
}

//------------------------------------------------------------
//Func : block_ad
//associated data of an encrypted token block: seg_id 0, session_version = its first position
//(log) / archive sequence (archive), adapter_fp[0] = 1 (log) / 2 (archive)
//  in: owner_hash; kind — 0 log / 1 archive; seq0
// out: associated data (chunk_index 0)
//------------------------------------------------------------
qml_aead_ad_t block_ad(uint64_t owner_hash, int kind, int64_t seq0)
{
    qml_aead_ad_t ad;
    memset(&ad, 0, sizeof ad);
    ad.owner_hash = owner_hash;
    ad.session_version = seq0;
    ad.adapter_fp[0] = QML_CAST(uint8_t, 1 + kind);
    return ad;
}

//------------------------------------------------------------
//Func : block_seal
//  in: dek; owner_hash; kind; seq0; rows, n; out (out) — encrypted body; threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t block_seal(const uint8_t * dek, uint64_t owner_hash, int kind, int64_t seq0, const qml_token_rec_t * rows, size_t n,
                        std::vector<uint8_t> & out, int threads)
{
    const uint64_t plain = QML_CAST(uint64_t, n) * sizeof(qml_token_rec_t);
    out.resize(qml_enc_size(plain));
    const qml_aead_ad_t ad = block_ad(owner_hash, kind, seq0);
    return qml_encrypt_payload(dek, &ad, rows, plain, out.data(), out.size(), threads);
}

//------------------------------------------------------------
//Func : block_decrypt
//plaintext of an encrypted token block
//  in: dek; owner_hash; kind; seq0; body, bytes; dst (out) — qml_runner_size(bytes) bytes
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t block_decrypt(const uint8_t * dek, uint64_t owner_hash, int kind, int64_t seq0, const uint8_t * body, uint64_t bytes,
                           uint8_t * dst)
{
    const uint32_t chunks = QML_CAST(uint32_t, (bytes + QML_ENC_CHUNK_BYTES - 1) / QML_ENC_CHUNK_BYTES);
    std::vector<const void *> ptr(chunks);
    std::vector<uint64_t> len(chunks);
    for (uint32_t i = 0; i < chunks; i++)
    {
        ptr[i] = body + QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES;
        len[i] = std::min<uint64_t>(QML_ENC_CHUNK_BYTES, bytes - QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES);
    }
    const qml_aead_ad_t ad = block_ad(owner_hash, kind, seq0);
    // chunks land QML_ENC_PLAIN_CHUNK apart: a block of more than one chunk needs a staging copy
    if (chunks <= 1)
        return qml_decrypt_chunks(dek, &ad, 0, ptr.data(), len.data(), chunks, dst, 1);
    std::vector<uint8_t> plain(QML_CAST(size_t, chunks) * QML_ENC_PLAIN_CHUNK);
    qml_status_t r = qml_decrypt_chunks(dek, &ad, 0, ptr.data(), len.data(), chunks, plain.data(), 4);
    if (r == QML_OK)
        memcpy(dst, plain.data(), qml_runner_size(bytes));
    qml_secret_cleanse(plain.data(), plain.size());
    return r;
}

//------------------------------------------------------------
//Func : block_open
//rows of an encrypted token block: 24-byte rows, or the 16-byte rows of a block sealed earlier (uint16
//turn numbers, store/qml_token_rec_v1.h), converted; the plaintext size tells them apart (n > 0)
//  in: dek; owner_hash; kind; seq0; n — rows; body, bytes; out — rows appended
// out: QML_OK, QML_ERR_INTEGRITY, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t block_open(const uint8_t * dek, uint64_t owner_hash, int kind, int64_t seq0, uint32_t n, const uint8_t * body,
                        uint64_t bytes, std::vector<qml_token_rec_t> & out)
{
    const uint64_t plain = qml_runner_size(bytes);
    const bool v1 = n && plain == QML_CAST(uint64_t, n) * sizeof(qml_token_rec_v1_t);
    if (!v1 && plain != QML_CAST(uint64_t, n) * sizeof(qml_token_rec_t))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "token block at %lld: %llu bytes for %u rows",
                             QML_CAST(long long, seq0), QML_CAST(unsigned long long, bytes), n);
    const size_t at = out.size();
    out.resize(at + n);
    if (!v1)
        return block_decrypt(dek, owner_hash, kind, seq0, body, bytes, QML_PTR_CAST(uint8_t *, out.data() + at));
    std::vector<uint8_t> old(QML_CAST(size_t, plain));
    qml_status_t r = block_decrypt(dek, owner_hash, kind, seq0, body, bytes, old.data());
    if (r == QML_OK)
        qml_token_rec_from_v1(old.data(), n, out.data() + at);
    qml_secret_cleanse(old.data(), old.size());
    return r;
}

//------------------------------------------------------------
//Type : block_copy_t — bodies of the blocks of one kind (copied out of the statement)
//------------------------------------------------------------
struct block_copy_t
{
    std::vector<int64_t>              seq0;
    std::vector<uint32_t>             n;
    std::vector<std::vector<uint8_t>> body;
};

//------------------------------------------------------------
//Func : block_collect
//  in: user — block_copy_t; seq0, n, body, bytes — one block
// out: QML_OK
//------------------------------------------------------------
qml_status_t block_collect(void * user, int64_t seq0, uint32_t n, const void * body, uint64_t bytes)
{
    block_copy_t * c = QML_PTR_CAST(block_copy_t *, user);
    c->seq0.push_back(seq0);
    c->n.push_back(n);
    c->body.emplace_back(QML_PTR_CAST(const uint8_t *, body), QML_PTR_CAST(const uint8_t *, body) + bytes);
    return QML_OK;
}

//------------------------------------------------------------
//Func : blocks_open
//  in: dek; owner_hash; kind; c — blocks; out — rows (in order)
// out: QML_OK, QML_ERR_INTEGRITY, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t blocks_open(const uint8_t * dek, uint64_t owner_hash, int kind, const block_copy_t & c,
                         std::vector<qml_token_rec_t> & out)
{
    for (size_t i = 0; i < c.body.size(); i++)
    {
        qml_status_t r = block_open(dek, owner_hash, kind, c.seq0[i], c.n[i], c.body[i].data(), c.body[i].size(), out);
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Type : nodump_buf_t — a buffer of decrypted bytes: left out of core dumps, cleansed and freed with its owner
//------------------------------------------------------------
struct nodump_buf_t
{
    uint8_t * p = nullptr;
    size_t    n = 0;

    //------------------------------------------------------------
    //Func : nodump_buf_t::reset
    //  in: bytes — new size (the old content is cleansed)
    // out: false when out of memory
    //------------------------------------------------------------
    bool reset(size_t bytes)
    {
        release();
        p = QML_PTR_CAST(uint8_t *, qml_alloc_nodump(bytes));
        n = p ? bytes : 0;
        return p != nullptr;
    }

    //------------------------------------------------------------
    //Func : nodump_buf_t::release
    //------------------------------------------------------------
    void release()
    {
        if (p)
        {
            qml_secret_cleanse(p, n);
            free(p);
        }
        p = nullptr;
        n = 0;
    }

    //------------------------------------------------------------
    //Func : nodump_buf_t::~nodump_buf_t
    //------------------------------------------------------------
    ~nodump_buf_t() { release(); }
};

//------------------------------------------------------------
//Block record of a storage-format-2 segment (meta column mac): kind 2 | KEK id (16) |
//nonce (8) | piece rows (2) | flags (2: 1 = tags follow) | header bytes (4) | row bytes (8) | state bytes (8) | chunks (4) |
//model, adapter, description fingerprints (32 each) | (flags & 2) the pieces' chained token digests (32 each) | one GMAC
//tag per chunk (flags & 1: sessions without the encryption option).
//Every format-2 segment has one (encrypted ones without tags): the chunk layout comes from it
//------------------------------------------------------------
const uint8_t  k_blk_kind = 2;
const uint64_t k_blk_head = 1 + 16 + QML_MAC_NONCE_BYTES + 2 + 2 + 4 + 8 + 8 + 4 + 3 * 32;

//------------------------------------------------------------
//Type : blk_layout_t — what a format-2 image's chunks are cut by
//------------------------------------------------------------
struct blk_layout_t
{
    uint32_t hb = 0;              // header and extensions (chunk 0)
    uint64_t row_bytes = 0, state_bytes = 0;
    uint16_t piece_rows = 0;
    uint8_t  model_fp[32] = {}, adapter_fp[32] = {}, desc_fp[32] = {};
    std::vector<uint8_t> digests;   // 32 bytes per row piece (QML_QKVF_FLAG_DIGESTS), or empty
};

//------------------------------------------------------------
//Type : seg_plan_t — the chunks of a stored segment: stored end offsets, plaintext sizes, and (format 2) each chunk's
//       associated data
//------------------------------------------------------------
struct seg_plan_t
{
    bool                        v2 = false;
    std::vector<uint64_t>       end;          // stored end offset of chunk k
    std::vector<uint64_t>       plain;        // plaintext bytes of chunk k
    std::vector<qml_block_ad_t> ad;           // format 2
    uint64_t                    plain_total = 0;
};

//------------------------------------------------------------
//Func : plan_v1
//format 1: stored chunks of 4 MiB (plaintext 4 MiB, or 4 MiB - 28 when encrypted)
//  in: stored — bytes; enc; p (out)
// out: none
//------------------------------------------------------------
void plan_v1(uint64_t stored, bool enc, seg_plan_t * p)
{
    *p = seg_plan_t();
    for (uint64_t o = 0; o < stored; o += QML_ENC_CHUNK_BYTES)
    {
        const uint64_t n = std::min<uint64_t>(QML_ENC_CHUNK_BYTES, stored - o);
        p->end.push_back(o + n);
        p->plain.push_back(enc ? (n > QML_ENC_OVERHEAD ? n - QML_ENC_OVERHEAD : 0) : n);
        p->plain_total += p->plain.back();
    }
}

//------------------------------------------------------------
//Func : plan_v2
//format 2: chunk 0 = header and extensions, then one chunk per piece of an identity block (pieces on the absolute grid of
//piece_rows positions, never across a 256-position block), then the states in chunks of at most QML_ENC_PLAIN_CHUNK
//  in: L — layout; seg — row (owner, version, pos0, n_tokens); enc; p (out)
// out: true when the layout is valid for the row
//------------------------------------------------------------
bool plan_v2(const blk_layout_t & L, const qml_iskv_segment_t * seg, bool enc, seg_plan_t * p)
{
    *p = seg_plan_t();
    p->v2 = true;
    const uint32_t P = L.piece_rows;
    if (!P || P > 256 || (P & (P - 1)) || !L.row_bytes || QML_CAST(uint64_t, P) * L.row_bytes > QML_ENC_PLAIN_CHUNK || L.hb < sizeof(qml_qkvf_header_t) ||
        L.hb > QML_ENC_PLAIN_CHUNK || seg->pos0 < 0)
        return false;
    qml_block_ad_t base;
    memset(&base, 0, sizeof base);
    base.magic = QML_BLOCK_AD_MAGIC, base.owner_hash = seg->key.owner_hash, base.session_version = seg->session_version;
    memcpy(base.model_fp, L.model_fp, 32), memcpy(base.adapter_fp, L.adapter_fp, 32), memcpy(base.desc_fp, L.desc_fp, 32);
    const uint64_t ov = enc ? QML_ENC_OVERHEAD : 0;
    uint64_t at = 0;
    auto add = [&](uint64_t n, const qml_block_ad_t & a) {
        at += n + ov;
        p->end.push_back(at);
        p->plain.push_back(n);
        p->ad.push_back(a);
        p->plain_total += n;
    };
    qml_block_ad_t a = base;
    a.kind = QML_BLOCK_CHUNK_HEADER, a.row0 = -1, a.rows = L.hb;
    add(L.hb, a);
    const uint64_t pos0 = QML_CAST(uint64_t, seg->pos0), n = seg->n_tokens;
    for (uint64_t r = 0, k = 0; r < n; k++)
    {
        const uint64_t pos = pos0 + r, next = std::min<uint64_t>(n, (pos / P + 1) * P - pos0);
        a = base;
        a.kind = QML_BLOCK_CHUNK_ROWS, a.block = QML_CAST(uint32_t, pos / 256), a.piece = QML_CAST(uint32_t, pos % 256 / P), a.row0 = QML_CAST(int32_t, pos),
        a.rows = QML_CAST(uint32_t, next - r);
        if (!L.digests.empty())
        {
            if ((k + 1) * 32 > L.digests.size())
                return false;
            memcpy(a.token_digest, L.digests.data() + k * 32, 32);
        }
        add((next - r) * L.row_bytes, a);
        r = next;
    }
    if (!L.digests.empty() && (p->ad.size() - 1) * 32 != L.digests.size())   // one digest per row piece
        return false;
    for (uint64_t o = 0, k = 0; o < L.state_bytes; o += QML_ENC_PLAIN_CHUNK, k++)
    {
        const uint64_t m = std::min<uint64_t>(QML_ENC_PLAIN_CHUNK, L.state_bytes - o);
        a = base;
        a.kind = QML_BLOCK_CHUNK_STATES, a.block = QML_CAST(uint32_t, k), a.row0 = -1, a.rows = QML_CAST(uint32_t, m);
        add(m, a);
    }
    return true;
}

//------------------------------------------------------------
//Func : blk_layout_of
//the layout of a format-2 QKVF image (QML_QKVF_FLAG_BLOCKS), checked against its sizes
//  in: h — header (the image follows it); L (out)
// out: true when the image is format 2 and consistent
//------------------------------------------------------------
bool blk_layout_of(const qml_qkvf_header_t * h, blk_layout_t * L)
{
    if (!(h->flags & QML_QKVF_FLAG_BLOCKS))
        return false;
    const uint8_t * ext = QML_PTR_CAST(const uint8_t *, h + 1);
    *L = blk_layout_t();
    if (h->flags & QML_QKVF_FLAG_DESC)
    {
        memcpy(L->desc_fp, (QML_PTR_CAST(const qml_qkvf_desc_ext_t *, ext))->desc_fp, 32);
        ext += sizeof(qml_qkvf_desc_ext_t);
    }
    qml_qkvf_blocks_ext_t b;
    memcpy(&b, ext, sizeof b);
    ext += sizeof b;
    if (h->flags & QML_QKVF_FLAG_DIGESTS)
    {
        if (h->config.reserved[0] != b.piece_rows)
            return false;
        L->digests.assign(ext, ext + 32ull * qml_qkvf_n_pieces(h));
    }
    L->hb = QML_CAST(uint32_t, sizeof *h + qml_qkvf_ext_bytes(h));
    L->row_bytes = b.row_bytes, L->state_bytes = b.state_bytes, L->piece_rows = b.piece_rows;
    memcpy(L->model_fp, h->config.model_fp, 32), memcpy(L->adapter_fp, h->config.adapter_fp, 32);
    return h->payload_bytes == qml_qkvf_ext_bytes(h) + QML_CAST(uint64_t, h->n_tokens) * b.row_bytes + b.state_bytes;
}

//------------------------------------------------------------
//Func : blk_record
//the block record of a format-2 segment (tags appended by the caller for sessions with a MAC)
//  in: L; chunks; kek_id, nonce (zero for encrypted segments); tags — present; rec (out)
// out: none
//------------------------------------------------------------
void blk_record(const blk_layout_t & L, uint32_t chunks, const uint8_t * kek_id, const uint8_t * nonce, bool tags, std::vector<uint8_t> & rec)
{
    rec.assign(k_blk_head + L.digests.size() + (tags ? QML_CAST(uint64_t, chunks) * QML_MAC_TAG_BYTES : 0), 0);
    uint8_t * p = rec.data();
    p[0] = k_blk_kind;
    if (kek_id)
        memcpy(p + 1, kek_id, 16);
    if (nonce)
        memcpy(p + 17, nonce, QML_MAC_NONCE_BYTES);
    uint64_t o = 17 + QML_MAC_NONCE_BYTES;
    const uint16_t fl = QML_CAST(uint16_t, (tags ? 1 : 0) | (L.digests.empty() ? 0 : 2));
    memcpy(p + o, &L.piece_rows, 2), o += 2;
    memcpy(p + o, &fl, 2), o += 2;
    memcpy(p + o, &L.hb, 4), o += 4;
    memcpy(p + o, &L.row_bytes, 8), o += 8;
    memcpy(p + o, &L.state_bytes, 8), o += 8;
    memcpy(p + o, &chunks, 4), o += 4;
    memcpy(p + o, L.model_fp, 32), memcpy(p + o + 32, L.adapter_fp, 32), memcpy(p + o + 64, L.desc_fp, 32);
    if (!L.digests.empty())
        memcpy(p + k_blk_head, L.digests.data(), L.digests.size());
}

//------------------------------------------------------------
//Func : blk_parse
//  in: rec, n — a block record; L (out); chunks (out); tags (out) — present
// out: true when well formed
//------------------------------------------------------------
bool blk_parse(const uint8_t * rec, size_t n, blk_layout_t * L, uint32_t * chunks, bool * tags)
{
    if (n < k_blk_head || rec[0] != k_blk_kind)
        return false;
    uint64_t o = 17 + QML_MAC_NONCE_BYTES;
    uint16_t fl = 0;
    memcpy(&L->piece_rows, rec + o, 2), o += 2;
    memcpy(&fl, rec + o, 2), o += 2;
    memcpy(&L->hb, rec + o, 4), o += 4;
    memcpy(&L->row_bytes, rec + o, 8), o += 8;
    memcpy(&L->state_bytes, rec + o, 8), o += 8;
    memcpy(chunks, rec + o, 4), o += 4;
    memcpy(L->model_fp, rec + o, 32), memcpy(L->adapter_fp, rec + o + 32, 32), memcpy(L->desc_fp, rec + o + 64, 32);
    *tags = (fl & 1) != 0;
    const uint64_t tb = *tags ? QML_CAST(uint64_t, *chunks) * QML_MAC_TAG_BYTES : 0;
    if (n < k_blk_head + tb)
        return false;
    L->digests.clear();
    if (fl & 2)
        L->digests.assign(rec + k_blk_head, rec + n - tb);
    return L->digests.size() % 32 == 0 && ((fl & 2) ? !L->digests.empty() : n == k_blk_head + tb);
}

//------------------------------------------------------------
//Type : dec_sink_t — streaming read of an encrypted segment: stored chunks are collected as their pieces (they stay
//       mapped while the blob read runs; a chunk across two blob records is two pieces, read where they lie: assembling
//       them in a copy took 72 % of an authenticated restore), decrypted in parallel a batch at a time, and handed to
//       the caller's sink as plaintext in order. Two batch buffers: one batch decrypts (with the CRC of its stored
//       chunks) while the one before goes to the caller's sink
//------------------------------------------------------------
struct dec_sink_t
{
    qml_seg_sink_fn                      sink;
    void *                               user;
    uint8_t                              dek[QML_DEK_BYTES];
    qml_aead_ad_t                        ad;
    uint64_t                             total = 0;      // stored bytes
    uint64_t                             got = 0;        // stored bytes seen
    uint64_t                             plain_off = 0;  // plaintext handed on
    uint32_t                             first = 0;      // chunk index of ptr[0]
    uint32_t                             batch = 32;     // chunks per batch (H200, 16K-token Llama-3.1-8B restore: 8 -> 245 ms, 32 -> 154 ms;
                                                         //   two plaintext buffers of this many chunks)
    int                                  threads = 8;
    uint32_t *                           crc = nullptr;  // the blob read's running CRC (get_stream_crc), NULL = the backend's
    const seg_plan_t *                   plan = nullptr; // chunk boundaries (and format-2 associated data)
    uint32_t                             ci = 0;         // chunk being read
    std::vector<qml_iov_t>               iov;            // the batch's pieces; chunk k = iov[iov0[k]] .. iov[iov0[k + 1] - 1]
    std::vector<uint32_t>                iov0{ 0 };
    std::vector<uint64_t>                len;            // stored bytes of each whole chunk of the batch
    nodump_buf_t                         plain[2];       // batch plaintext (not zero-filled, not in a core dump)
    int                                  cur = 0;        // plain[] buffer of the next batch
    std::vector<uint64_t>                ready_len;      // the decrypted batch not handed on yet (in plain[ready])
    int                                  ready = -1;
};

//------------------------------------------------------------
//Func : dec_flush
//  in: d — decrypting sink
// out: QML_OK, QML_ERR_INTEGRITY, the caller's sink error
//------------------------------------------------------------
qml_status_t dec_hand(dec_sink_t * d)
{
    qml_status_t r = QML_OK;
    for (size_t k = 0; d->ready >= 0 && r == QML_OK && k < d->ready_len.size(); k++)
    {
        const uint64_t pl = d->ready_len[k] - QML_ENC_OVERHEAD;
        r = d->sink(d->user, d->plain[d->ready].p + QML_CAST(uint64_t, k) * QML_ENC_PLAIN_CHUNK, pl, d->plain_off);
        d->plain_off += pl;
    }
    d->ready = -1;
    return r;
}

//------------------------------------------------------------
//Func : dec_flush
//the collected batch decrypted on another thread while the batch before it goes to the caller's sink; with last, the
//collected batch handed on as well
//  in: d — decrypting sink; last — the read's last chunk is in
// out: QML_OK, QML_ERR_INTEGRITY, the caller's sink error
//------------------------------------------------------------
qml_status_t dec_flush(dec_sink_t * d, bool last)
{
    const uint32_t n = QML_CAST(uint32_t, d->len.size());
    std::vector<uint32_t> pc(n);
    qml_status_t rd = QML_OK;
    std::thread t;
    if (n)
        t = std::thread([&] {
            rd = d->plan->v2 ? qml_decrypt_list_iov(d->dek, d->plan->ad.data() + d->first, d->iov.data(), d->iov0.data(), n, d->plain[d->cur].p,
                                                    nullptr, d->threads, d->crc ? pc.data() : nullptr)
                             : qml_decrypt_chunks_iov(d->dek, &d->ad, d->first, d->iov.data(), d->iov0.data(), n, d->plain[d->cur].p, d->threads,
                                                      d->crc ? pc.data() : nullptr);
        });
    qml_status_t r = dec_hand(d);                        // the batch before, while this one decrypts
    if (t.joinable())
        t.join();
    if (r == QML_OK)
        r = rd;
    if (r == QML_OK && n)
    {
        for (uint32_t k = 0; d->crc && k < n; k++)       // the stored chunks' CRC, in order
            *d->crc = qml_cpu_crc32c_combine(*d->crc, pc[k], d->len[k]);
        d->ready_len = d->len;
        d->ready = d->cur;
        d->cur ^= 1;
        d->first += n;
    }
    d->iov.clear();
    d->iov0.assign(1, 0);
    d->len.clear();
    if (r == QML_OK && last)
        r = dec_hand(d);
    return r;
}

//------------------------------------------------------------
//Func : dec_sink
//blob read sink of an encrypted segment. Chunks are kept as pointers to their pieces in the blob read:
//LMDB keeps them mapped until its read transaction ends, after the last sink call (a blob
//backend that reuses its buffer between calls must hand over whole chunks or copies).
//  in: user — dec_sink_t; data, bytes — stored piece; offset — in the stored image
// out: QML_OK, QML_ERR_FORMAT (out of order), QML_ERR_INTEGRITY, the caller's sink error
//------------------------------------------------------------
qml_status_t dec_sink(void * user, const void * data, uint64_t bytes, uint64_t offset)
{
    dec_sink_t * d = QML_PTR_CAST(dec_sink_t *, user);
    if (offset != d->got)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "encrypted segment: piece at %llu, expected %llu",
                             QML_CAST(unsigned long long, offset), QML_CAST(unsigned long long, d->got));
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, data);
    while (bytes && d->got < d->total)
    {
        if (d->ci >= d->plan->end.size())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "encrypted segment: bytes past its chunks");
        const uint64_t start = d->ci ? d->plan->end[d->ci - 1] : 0;
        const uint64_t end = d->plan->end[d->ci];
        const uint64_t take = std::min(bytes, end - d->got);  // the chunk's piece in this blob piece (all of it, or a part)
        d->iov.push_back({ p, take });
        p += take;
        bytes -= take;
        d->got += take;
        if (d->got < end)
            return QML_OK;                                    // the chunk continues in the next blob piece
        d->iov0.push_back(QML_CAST(uint32_t, d->iov.size()));
        d->len.push_back(end - start);
        d->ci++;
        if (d->len.size() == d->batch || d->got == d->total)
        {
            qml_status_t r = dec_flush(d, d->got == d->total);
            if (r != QML_OK)
                return r;
        }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : dec_sink_crc
//dec_sink of a read with the CRC left to the sink: the stored chunks' CRCs are computed by the decrypting threads
//  in: user — dec_sink_t; data, bytes, offset — piece; crc — the read's running state
// out: see dec_sink
//------------------------------------------------------------
qml_status_t dec_sink_crc(void * user, const void * data, uint64_t bytes, uint64_t offset, uint32_t * crc)
{
    (QML_PTR_CAST(dec_sink_t *, user))->crc = crc;
    return dec_sink(user, data, bytes, offset);
}

//------------------------------------------------------------
//MAC record of a segment (meta column mac): kind (1 = AES-256 GMAC per stored chunk) | KEK id (16) | nonce (8) |
//one tag per stored chunk
//------------------------------------------------------------
const uint8_t  k_mac_kind = 1;
const uint64_t k_mac_head = 1 + 16 + QML_MAC_NONCE_BYTES;

//------------------------------------------------------------
//Func : mac_ad
//associated data of a segment's chunk tags: the AEAD data of encrypted chunks, adapter_fp[0] = 3 (MAC), the
//payload size in model_fp (a cut or longer payload fails)
//  in: seg — row
// out: associated data (chunk_index 0)
//------------------------------------------------------------
qml_aead_ad_t mac_ad(const qml_iskv_segment_t * seg)
{
    qml_aead_ad_t ad = seg_ad(seg);
    ad.adapter_fp[0] = 3;
    memcpy(ad.model_fp, &seg->payload_bytes, sizeof seg->payload_bytes);
    return ad;
}

//------------------------------------------------------------
//Func : mac_key_for
//  in: s — store; kek_id — of the record; key (out)
// out: QML_OK, QML_ERR_INTEGRITY (no keyring: a MAC that cannot be checked), keyring errors
//------------------------------------------------------------
qml_status_t mac_key_for(qml_store_t * s, const uint8_t kek_id[16], uint8_t key[QML_MAC_KEY_BYTES])
{
    store_t * f = SS(s);
    std::lock_guard<std::mutex> g(f->kmu);
    if (f->mac_on && memcmp(kek_id, f->mac_kek_id, 16) == 0)
    {
        memcpy(key, f->mac_key, QML_MAC_KEY_BYTES);
        return QML_OK;
    }
    if (!f->kr)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "segment MAC without a keyring to check it");
    return qml_keyring_mac_key(f->kr, kek_id, key, nullptr);
}

//------------------------------------------------------------
//Func : chunk_ptrs
//  in: p, n — a stored image; ptr, len (out) — its 4 MiB chunks
// out: none
//------------------------------------------------------------
void chunk_ptrs(const void * p, uint64_t n, std::vector<const void *> & ptr, std::vector<uint64_t> & len)
{
    const uint32_t chunks = QML_CAST(uint32_t, (n + QML_ENC_CHUNK_BYTES - 1) / QML_ENC_CHUNK_BYTES);
    ptr.resize(chunks);
    len.resize(chunks);
    for (uint32_t i = 0; i < chunks; i++)
    {
        ptr[i] = QML_PTR_CAST(const uint8_t *, p) + QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES;
        len[i] = std::min<uint64_t>(QML_ENC_CHUNK_BYTES, n - QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES);
    }
}

//------------------------------------------------------------
//Func : mac_make
//the MAC record of a plain payload (segment id and version already set)
//  in: s — store (mac_on); seg — row; payload, bytes; rec (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mac_make(qml_store_t * s, const qml_iskv_segment_t * seg, const void * payload, uint64_t bytes, std::vector<uint8_t> & rec)
{
    store_t * f = SS(s);
    std::vector<const void *> ptr;
    std::vector<uint64_t> len;
    chunk_ptrs(payload, bytes, ptr, len);
    rec.assign(k_mac_head + ptr.size() * QML_MAC_TAG_BYTES, 0);
    rec[0] = k_mac_kind;
    uint8_t key[QML_MAC_KEY_BYTES];
    {
        std::lock_guard<std::mutex> g(f->kmu);
        memcpy(key, f->mac_key, sizeof key);
        memcpy(rec.data() + 1, f->mac_kek_id, 16);
    }
    if (!qml_secret_random(rec.data() + 17, QML_MAC_NONCE_BYTES))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "segment MAC nonce");
    const qml_aead_ad_t ad = mac_ad(seg);
    qml_status_t r = qml_mac_chunks(key, &ad, rec.data() + 17, 0, ptr.data(), len.data(), QML_CAST(uint32_t, ptr.size()), rec.data() + k_mac_head,
                                    f->enc_threads);
    qml_secret_cleanse(key, sizeof key);
    return r;
}

//------------------------------------------------------------
//Type : mac_check_t — a segment's MAC record ready to check chunks against
//------------------------------------------------------------
struct mac_check_t
{
    bool                 has = false;          // tags to check (format 1 MAC, or format 2 of a session without encryption)
    seg_plan_t           plan;                 // the chunks (format 1: 4 MiB; format 2: from the block record)
    uint8_t              key[QML_MAC_KEY_BYTES];
    uint8_t              nonce[QML_MAC_NONCE_BYTES];
    qml_aead_ad_t        ad;
    std::vector<uint8_t> tags;
    int                  threads = 8;
    ~mac_check_t() { qml_secret_cleanse(key, sizeof key); }
};

//------------------------------------------------------------
//Func : mac_load
//the MAC record of a plain segment; none: counted (CRC only)
//  in: s — store; seg — row (read); c (out)
// out: QML_OK, QML_ERR_FORMAT (record of another size / kind), key errors
//------------------------------------------------------------
qml_status_t mac_load(qml_store_t * s, const qml_iskv_segment_t * seg, mac_check_t * c)
{
    uint8_t * rec = nullptr;
    size_t n = 0;
    qml_status_t r;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = M(s)->ops->seg_mac_get(M(s), &seg->key, &rec, &n);
    }
    plan_v1(seg->payload_bytes, seg->encrypted != 0, &c->plan);
    if (r != QML_OK || !rec)
    {
        free(rec);
        if (!seg->encrypted)
            SS(s)->mac_absent++;
        return r == QML_ERR_NOT_FOUND ? QML_OK : r;
    }
    if (rec[0] == k_blk_kind)
    {
        // storage format 2: the chunk layout (and, without encryption, the tags) from the block record
        blk_layout_t L;
        uint32_t chunks = 0;
        bool tags = false;
        if (!blk_parse(rec, n, &L, &chunks, &tags) || !plan_v2(L, seg, seg->encrypted != 0, &c->plan) || c->plan.end.size() != chunks ||
            c->plan.end.back() != seg->payload_bytes || (tags && seg->encrypted))
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "segment %u: block record does not fit its row", seg->key.seg_id);
        else if (tags)
            r = mac_key_for(s, rec + 1, c->key);
        if (r == QML_OK && tags)
        {
            memcpy(c->nonce, rec + 17, QML_MAC_NONCE_BYTES);
            c->tags.assign(rec + n - c->plan.end.size() * QML_MAC_TAG_BYTES, rec + n);
            c->threads = SS(s)->enc_threads;
            c->has = true;
        }
        free(rec);
        return r;
    }
    if (seg->encrypted)
    {
        free(rec);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "segment %u: a MAC record on an encrypted segment", seg->key.seg_id);
    }
    const uint64_t chunks = (seg->payload_bytes + QML_ENC_CHUNK_BYTES - 1) / QML_ENC_CHUNK_BYTES;
    if (rec[0] != k_mac_kind || n != k_mac_head + chunks * QML_MAC_TAG_BYTES)
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "segment %u: MAC record of %zu bytes for %llu chunks",
                          seg->key.seg_id, n, QML_CAST(unsigned long long, chunks));
    else
        r = mac_key_for(s, rec + 1, c->key);
    if (r == QML_OK)
    {
        memcpy(c->nonce, rec + 17, QML_MAC_NONCE_BYTES);
        c->tags.assign(rec + k_mac_head, rec + n);
        c->ad = mac_ad(seg);
        c->threads = SS(s)->enc_threads;
        c->has = true;
    }
    free(rec);
    return r;
}

//------------------------------------------------------------
//Func : mac_verify
//  in: c — loaded record; first — index of the first chunk; iov, iov0, count — stored chunks as pieces (as qml_mac_list_iov)
// out: QML_OK, QML_ERR_INTEGRITY (a chunk's tag differs)
//------------------------------------------------------------
qml_status_t mac_verify(const mac_check_t * c, uint32_t first, const qml_iov_t * iov, const uint32_t * iov0, uint32_t count)
{
    std::vector<uint8_t> got(QML_CAST(size_t, count) * QML_MAC_TAG_BYTES);
    if (c->plan.v2 && QML_CAST(uint64_t, first) + count > c->plan.ad.size())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "segment: chunk %u past its block record", first + count);
    qml_status_t r = c->plan.v2 ? qml_mac_list_iov(c->key, c->plan.ad.data() + first, c->nonce, iov, iov0, count, got.data(), c->threads)
                                : qml_mac_chunks_iov(c->key, &c->ad, c->nonce, first, iov, iov0, count, got.data(), c->threads);
    for (uint32_t k = 0; r == QML_OK && k < count; k++)
        if (QML_CAST(uint64_t, first + k + 1) * QML_MAC_TAG_BYTES > c->tags.size() ||
            CRYPTO_memcmp(got.data() + QML_CAST(size_t, k) * QML_MAC_TAG_BYTES, c->tags.data() + QML_CAST(size_t, first + k) * QML_MAC_TAG_BYTES,
                          QML_MAC_TAG_BYTES) != 0)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "segment %u chunk %u: MAC mismatch", c->ad.seg_id,
                              first + k);
    return r;
}

//------------------------------------------------------------
//Type : mac_batch_t — chunks collected for one check
//------------------------------------------------------------
struct mac_batch_t
{
    uint32_t                          first = 0;
    std::vector<qml_iov_t>            iov;            // pieces; chunk k = iov[iov0[k]] .. iov[iov0[k + 1] - 1] (a chunk across two
    std::vector<uint32_t>             iov0{ 0 };      //   blob records is two pieces, read where they lie: no assembly copy)
    uint32_t chunks() const { return QML_CAST(uint32_t, iov0.size()) - 1; }
};

//------------------------------------------------------------
//Type : mac_sink_t — streaming read of a plain segment with a MAC: chunks collected as their pieces (mapped while
//       the blob read runs) in batches; a batch is checked on other threads while the caller's sink copies the batch before
//       it, so a batch reaches the sink only after its check (no unchecked byte is handed on) and the check
//       overlaps the copy
//------------------------------------------------------------
struct mac_sink_t
{
    qml_seg_sink_fn                   sink = nullptr;
    qml_seg_sink_crc_fn               sink_crc = nullptr;
    void *                            user = nullptr;
    uint32_t *                        crc = nullptr;   // the blob read's running CRC (sink_crc)
    const mac_check_t *               c = nullptr;
    uint64_t                          total = 0;
    uint64_t                          got = 0;
    uint64_t                          out_off = 0;
    uint32_t                          ci = 0;          // chunk being read (c->plan)
    uint32_t                          batch = 64;      // chunks per check (pointers only; H200, 16K-token Llama-3.1-8B restore: 8 -> 232 ms,
                                                       //   32 -> 106 ms, 64 -> 75 ms as without a MAC, 128 no faster)
    mac_batch_t                       cur;             // being collected
    std::unique_ptr<mac_batch_t>      wait;            // checked in the background (its own address while checked)
    std::future<qml_status_t>         check;           // the check of wait
    ~mac_sink_t()
    {
        if (check.valid())
            check.wait();
    }
};

//------------------------------------------------------------
//Func : mac_hand_on
//the batch in the background: its check result, then its chunks to the caller's sink in order
//  in: d — sink state
// out: QML_OK, QML_ERR_INTEGRITY, the caller's sink error
//------------------------------------------------------------
qml_status_t mac_hand_on(mac_sink_t * d)
{
    if (!d->check.valid())
        return QML_OK;
    qml_status_t r = d->check.get();
    for (size_t k = 0; r == QML_OK && k < d->wait->iov.size(); k++)
    {
        const qml_iov_t & v = d->wait->iov[k];
        r = d->sink_crc ? d->sink_crc(d->user, v.p, v.n, d->out_off, d->crc) : d->sink(d->user, v.p, v.n, d->out_off);
        d->out_off += v.n;
    }
    d->wait.reset();
    return r;
}

//------------------------------------------------------------
//Func : mac_flush
//the collected batch goes to a background check; the batch before it is handed on meanwhile
//  in: d — sink state; last — the payload's last chunk is in (hand the new batch on too)
// out: QML_OK, QML_ERR_INTEGRITY, the caller's sink error
//------------------------------------------------------------
qml_status_t mac_flush(mac_sink_t * d, bool last)
{
    std::unique_ptr<mac_batch_t> b(new mac_batch_t(std::move(d->cur)));
    d->cur = mac_batch_t();
    d->cur.first = b->first + b->chunks();
    const mac_check_t * c = d->c;
    const mac_batch_t * bp = b.get();
    std::future<qml_status_t> f = std::async(std::launch::async, [c, bp] {
        return mac_verify(c, bp->first, bp->iov.data(), bp->iov0.data(), bp->chunks());
    });
    qml_status_t r = mac_hand_on(d);                       // the batch before, while this one is checked
    d->wait = std::move(b);
    d->check = std::move(f);
    if (r == QML_OK && last)
        r = mac_hand_on(d);
    return r;
}

//------------------------------------------------------------
//Func : mac_piece
//one blob piece: chunks kept as pointers to their pieces (LMDB keeps them mapped until its read transaction ends, after
//the last call); a full batch or the last chunk starts a check
//  in: d — sink state; data, bytes, offset — piece
// out: QML_OK, QML_ERR_FORMAT (out of order), QML_ERR_INTEGRITY, the caller's sink error
//------------------------------------------------------------
qml_status_t mac_piece(mac_sink_t * d, const void * data, uint64_t bytes, uint64_t offset)
{
    if (offset != d->got)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "segment piece at %llu, expected %llu",
                             QML_CAST(unsigned long long, offset), QML_CAST(unsigned long long, d->got));
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, data);
    while (bytes && d->got < d->total)
    {
        const seg_plan_t & pl = d->c->plan;
        if (d->ci >= pl.end.size())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "segment: bytes past its chunks");
        const uint64_t end = pl.end[d->ci];
        const uint64_t take = std::min(bytes, end - d->got);  // the chunk's piece in this blob piece (all of it, or a part)
        d->cur.iov.push_back({ p, take });
        p += take;
        bytes -= take;
        d->got += take;
        if (d->got < end)
            return QML_OK;                                    // the chunk continues in the next blob piece
        d->cur.iov0.push_back(QML_CAST(uint32_t, d->cur.iov.size()));
        d->ci++;
        if (d->cur.chunks() == d->batch || d->got == d->total)
        {
            qml_status_t r = mac_flush(d, d->got == d->total);
            if (r != QML_OK)
                return r;
        }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : mac_sink
//  in: user — mac_sink_t; data, bytes, offset — piece
// out: see mac_piece
//------------------------------------------------------------
qml_status_t mac_sink(void * user, const void * data, uint64_t bytes, uint64_t offset)
{
    return mac_piece(QML_PTR_CAST(mac_sink_t *, user), data, bytes, offset);
}

//------------------------------------------------------------
//Func : mac_sink_crc
//  in: user — mac_sink_t; data, bytes, offset — piece; crc — the blob read's running CRC (advanced by the caller's sink)
// out: see mac_piece
//------------------------------------------------------------
qml_status_t mac_sink_crc(void * user, const void * data, uint64_t bytes, uint64_t offset, uint32_t * crc)
{
    mac_sink_t * d = QML_PTR_CAST(mac_sink_t *, user);
    d->crc = crc;
    return mac_piece(d, data, bytes, offset);
}

//------------------------------------------------------------
//Func : hook
//fault-injection point (tests set store->test_hook)
//  in: s — store; point — name
// out: none
//------------------------------------------------------------
inline void hook(qml_store_t * s, const char * point)
{
    if (s->test_hook)
        s->test_hook(point);
}

//------------------------------------------------------------
//Func : tx
//one meta transaction: begin, body, commit (rollback on any error)
//  in: s — store; body — statements
// out: body's status, or the begin / commit error
//------------------------------------------------------------
qml_status_t tx(qml_store_t * s, const std::function<qml_status_t()> & body)
{
    qml_meta_backend_t * m = M(s);
    qml_status_t r = m->ops->begin(m);
    if (r != QML_OK)
        return r;
    r = body();
    if (r == QML_OK)
        r = m->ops->commit(m);
    if (r != QML_OK)
        m->ops->rollback(m);
    return r;
}

//------------------------------------------------------------
//Func : run_group
//runs queued writes in one transaction, each inside its own savepoint so a failed
//write is undone alone; one commit (one fsync) for all
//  in: s — store; batch — writes (their callers wait)
// out: none (each job's r)
//------------------------------------------------------------
void run_group(qml_store_t * s, std::vector<gjob_t *> & batch)
{
    qml_meta_backend_t * m = M(s);
    std::lock_guard<std::mutex> g(SS(s)->mu);
    s->meta_commits++;
    s->meta_writes += batch.size();
    if (batch.size() == 1)
    {
        batch[0]->r = tx(s, *batch[0]->body);
        if (batch[0]->r != QML_OK)
            snprintf(batch[0]->detail, sizeof batch[0]->detail, "%s", qml_last_error_detail());
        return;
    }
    qml_status_t r = m->ops->begin(m);
    if (r != QML_OK)
    {
        for (gjob_t * j : batch)
            j->r = r;
        return;
    }
    for (gjob_t * j : batch)
    {
        j->r = m->ops->savepoint(m, 0);
        if (j->r == QML_OK)
        {
            j->r = (*j->body)();
            const qml_status_t e = m->ops->savepoint(m, j->r == QML_OK ? 1 : 2);
            if (j->r == QML_OK)
                j->r = e;
        }
        if (j->r != QML_OK)
            snprintf(j->detail, sizeof j->detail, "%s", qml_last_error_detail());
    }
    r = m->ops->commit(m);
    if (r != QML_OK)
    {
        m->ops->rollback(m);
        for (gjob_t * j : batch)
            if (j->r == QML_OK)
                j->r = r;                                     // nothing of the group is durable
    }
}

//------------------------------------------------------------
//Func : write_tx
//one write transaction; with group commit, writes that arrive while another group
//runs share the next transaction. Returns after that commit is durable.
//  in: s — store; body — statements (fence first where the write needs it)
// out: body's status, or the begin / commit error
//------------------------------------------------------------
qml_status_t write_tx(qml_store_t * s, const std::function<qml_status_t()> & body)
{
    store_t * f = SS(s);
    if (!s->params.group_commit)
    {
        std::lock_guard<std::mutex> g(f->mu);
        s->meta_commits++;
        s->meta_writes++;
        return tx(s, body);
    }
    gjob_t j;
    j.body = &body;
    j.r = QML_OK;
    j.done = false;
    j.detail[0] = 0;
    std::unique_lock<std::mutex> lk(f->gmu);
    f->gq.push_back(&j);
    while (!j.done)
    {
        if (f->gleader)
        {
            f->gcv.wait(lk);
            continue;
        }
        f->gleader = true;                                    // lead: take everything queued
        std::vector<gjob_t *> batch;
        batch.swap(f->gq);
        lk.unlock();
        run_group(s, batch);
        lk.lock();
        for (gjob_t * b : batch)
            b->done = true;
        f->gleader = false;
        f->gcv.notify_all();
    }
    if (j.r != QML_OK && j.detail[0])
        qml_error_set(j.r, "%s", j.detail);
    return j.r;
}

//------------------------------------------------------------
//State anchor file: "QMLANC01" | KEK id (16) | audit seq (8) | audit hash (32) | n (8) |
//n x { owner (8), version (8), n_tokens (8), stamp_us (8), flags (4), pad (4) } | HMAC-SHA-256 (32)
//------------------------------------------------------------
const char     k_anchor_magic[8] = { 'Q', 'M', 'L', 'A', 'N', 'C', '0', '1' };
const uint64_t k_anchor_head = 8 + 16 + 8 + 32 + 8;
const uint64_t k_anchor_ent = 40;

//------------------------------------------------------------
//Func : anchor_mac
//  in: key — 32 bytes; data, n; tag (out, 32 bytes)
// out: true on success
//------------------------------------------------------------
bool anchor_mac(const uint8_t * key, const uint8_t * data, size_t n, uint8_t * tag)
{
    return qml_secret_hmac(key, 32, data, n, tag);
}

//------------------------------------------------------------
//Type : anchor_file_t — a parsed anchor file
//------------------------------------------------------------
struct anchor_file_t
{
    int64_t                                              audit_seq = 0;
    uint8_t                                              audit_hash[32] = { 0 };
    std::unordered_map<uint64_t, store_t::anchor_ent_t>  map;
};

//------------------------------------------------------------
//Func : anchor_read
//  in: path; key; out (out)
// out: 0 read, 1 no file, 2 the file fails its format or HMAC check
//------------------------------------------------------------
int anchor_read(const std::string & path, const uint8_t * key, anchor_file_t * out)
{
    FILE * f = fopen(path.c_str(), "rb");
    if (!f)
        return 1;
    std::vector<uint8_t> b;
    uint8_t buf[65536];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;)
        b.insert(b.end(), buf, buf + n);
    fclose(f);
    if (b.size() < k_anchor_head + 32 || memcmp(b.data(), k_anchor_magic, 8) != 0)
        return 2;
    uint64_t n = 0;
    memcpy(&n, b.data() + k_anchor_head - 8, 8);
    if (n > (b.size() - k_anchor_head - 32) / k_anchor_ent || b.size() != k_anchor_head + n * k_anchor_ent + 32)
        return 2;
    uint8_t tag[32];
    if (!anchor_mac(key, b.data(), b.size() - 32, tag) || CRYPTO_memcmp(tag, b.data() + b.size() - 32, 32) != 0)
        return 2;
    memcpy(&out->audit_seq, b.data() + 24, 8);
    memcpy(out->audit_hash, b.data() + 32, 32);
    for (uint64_t i = 0; i < n; i++)
    {
        const uint8_t * e = b.data() + k_anchor_head + i * k_anchor_ent;
        uint64_t owner;
        store_t::anchor_ent_t a;
        memcpy(&owner, e, 8);
        memcpy(&a.version, e + 8, 8);
        memcpy(&a.n_tokens, e + 16, 8);
        memcpy(&a.stamp_us, e + 24, 8);
        memcpy(&a.flags, e + 32, 4);
        out->map[owner] = a;
    }
    return 0;
}

//------------------------------------------------------------
//Func : anchor_write
//temporary file, fsync, rename, directory fsync
//  in: path; key; kek_id; f — content
// out: true on success
//------------------------------------------------------------
bool anchor_write(const std::string & path, const uint8_t * key, const uint8_t * kek_id, const anchor_file_t & f)
{
    std::vector<uint8_t> b(k_anchor_head + f.map.size() * k_anchor_ent + 32, 0);
    uint8_t * const w = b.data();                           // the head and the MAC are always there: never empty
    if (!w)
        return false;
    memcpy(w, k_anchor_magic, 8);
    memcpy(w + 8, kek_id, 16);
    memcpy(w + 24, &f.audit_seq, 8);
    memcpy(w + 32, f.audit_hash, 32);
    const uint64_t n = f.map.size();
    memcpy(w + k_anchor_head - 8, &n, 8);
    uint64_t i = 0;
    for (const auto & kv : f.map)
    {
        uint8_t * e = w + k_anchor_head + i++ * k_anchor_ent;
        memcpy(e, &kv.first, 8);
        memcpy(e + 8, &kv.second.version, 8);
        memcpy(e + 16, &kv.second.n_tokens, 8);
        memcpy(e + 24, &kv.second.stamp_us, 8);
        memcpy(e + 32, &kv.second.flags, 4);
    }
    if (!anchor_mac(key, b.data(), b.size() - 32, b.data() + b.size() - 32))
        return false;
    const std::string tmp = path + ".tmp";
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0)
        return false;
    bool ok = write(fd, b.data(), b.size()) == QML_CAST(ssize_t, b.size()) && fsync(fd) == 0;
    close(fd);
    ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
    const size_t slash = path.rfind('/');
    const int dfd = open(slash == std::string::npos ? "." : path.substr(0, slash ? slash : 1).c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0)
    {
        fsync(dfd);
        close(dfd);
    }
    return ok;
}

//------------------------------------------------------------
//Func : wall_us
// out: unix microseconds
//------------------------------------------------------------
int64_t wall_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : anchor_flush
//merges this process' records into the file (under its lock; the later record of a session wins) with the audit
//chain's last link, and takes the other processes' newer records into memory
//  in: s — store (anchor on)
// out: none
//------------------------------------------------------------
void anchor_flush(qml_store_t * s)
{
    store_t * f = SS(s);
    anchor_file_t a;
    {
        std::lock_guard<std::mutex> g(f->mu);
        uint8_t h[32];
        int64_t seq = 0;
        if (M(s)->ops->audit_head(M(s), -1, &seq, h) == QML_OK)
        {
            a.audit_seq = seq;
            memcpy(a.audit_hash, h, 32);
        }
    }
    const int lfd = open((f->apath + ".lock").c_str(), O_RDWR | O_CREAT, 0600);
    if (lfd >= 0)
        flock(lfd, LOCK_EX);
    anchor_file_t old;
    if (anchor_read(f->apath, f->akey, &old) == 0)
    {
        a.map = std::move(old.map);
        if (old.audit_seq > a.audit_seq)
        {
            a.audit_seq = old.audit_seq;                     // another process saw a longer chain: keep its link
            memcpy(a.audit_hash, old.audit_hash, 32);
        }
    }
    {
        std::lock_guard<std::mutex> g(f->amu);
        for (const auto & kv : f->amap)
        {
            auto it = a.map.find(kv.first);
            if (it == a.map.end() || kv.second.stamp_us >= it->second.stamp_us)
                a.map[kv.first] = kv.second;
        }
        f->amap = a.map;                                     // newer records of other processes
        f->adirty = false;
    }
    if (!anchor_write(f->apath, f->akey, f->akek_id, a))
        qml_log(QML_LOG_WARN, "store", "state anchor %s: write failed (%s)", f->apath.c_str(), strerror(errno));
    if (lfd >= 0)
    {
        flock(lfd, LOCK_UN);
        close(lfd);
    }
}

//------------------------------------------------------------
//Func : anchor_note
//a session's state after a store write it made (its row read back)
//  in: s — store; owner — session; deleted — the session was deleted
// out: none
//------------------------------------------------------------
void anchor_note(qml_store_t * s, uint64_t owner, bool deleted)
{
    store_t * f = SS(s);
    if (!f->aon || !owner)
        return;
    store_t::anchor_ent_t e;
    e.stamp_us = wall_us();
    if (deleted)
    {
        std::lock_guard<std::mutex> g(f->amu);
        auto it = f->amap.find(owner);
        if (it != f->amap.end())
            e.version = it->second.version;
        e.flags = 1;
    }
    else
    {
        qml_identity_t id;
        memset(&id, 0, sizeof id);
        id.hash = owner;
        qml_session_meta_t m;
        {
            std::lock_guard<std::mutex> g(f->mu);
            if (M(s)->ops->session_get(M(s), &id, &m) != QML_OK)
                return;
        }
        e.version = m.version;
        e.n_tokens = m.n_tokens;
    }
    std::lock_guard<std::mutex> g(f->amu);
    f->amap[owner] = e;
    f->adirty = true;
}

//------------------------------------------------------------
//Func : anchor_older
//  in: m — the session's row; e — its anchor record
// out: true when the row is older than the record (rolled back), or the record says deleted and the session was not
//      created after it
//------------------------------------------------------------
bool anchor_older(const qml_session_meta_t & m, const store_t::anchor_ent_t & e)
{
    if (e.flags & 1)
        return m.created_at * 1000000 <= e.stamp_us;
    return m.version < e.version || (m.version == e.version && m.n_tokens < e.n_tokens);
}

//------------------------------------------------------------
//Func : anchor_audit
//an audit record of a rollback found
//  in: s — store; owner — session (0 = the store / anchor file)
// out: none
//------------------------------------------------------------
void anchor_audit(qml_store_t * s, uint64_t owner)
{
    qml_audit_rec_t a;
    memset(&a, 0, sizeof a);
    a.timestamp = wall_us();
    a.owner_hash = owner;
    a.event = QML_AUDIT_ROLLBACK;
    a.result = 1;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    tx(s, [&] { return M(s)->ops->audit_append(M(s), &a); });
}

//------------------------------------------------------------
//Func : anchor_check
//a session just locked: refused when older than its anchor (the lock is given back)
//  in: s — store; id — session; epoch — the lock's
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t anchor_check(qml_store_t * s, const qml_identity_t * id, int64_t epoch)
{
    store_t * f = SS(s);
    if (!f->aon)
        return QML_OK;
    store_t::anchor_ent_t e;
    {
        std::lock_guard<std::mutex> g(f->amu);
        auto it = f->amap.find(id->hash);
        if (it == f->amap.end())
            return QML_OK;
        e = it->second;
    }
    qml_session_meta_t m;
    {
        std::lock_guard<std::mutex> g(f->mu);
        if (M(s)->ops->session_get(M(s), id, &m) != QML_OK)
            return QML_OK;
    }
    if (!anchor_older(m, e))
        return QML_OK;
    f->arefused++;
    write_tx(s, [&] { return M(s)->ops->session_unlock(M(s), id, epoch); });
    anchor_audit(s, id->hash);
    qml_log(QML_LOG_ERROR, "store", "session %s: store state (version %lld, %lld tokens) older than its anchor (version %lld, "
            "%lld tokens%s): rolled back, refused", id->session_id, QML_CAST(long long, m.version), QML_CAST(long long, m.n_tokens),
            QML_CAST(long long, e.version), QML_CAST(long long, e.n_tokens), (e.flags & 1) ? ", deleted" : "");
    return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY),
                         "session state older than its anchor (version %lld < %lld or deleted): store rolled back",
                         QML_CAST(long long, m.version), QML_CAST(long long, e.version));
}

//------------------------------------------------------------
//Func : anchor_main
//writes the anchor once a second while something changed
//  in: s — store
// out: none
//------------------------------------------------------------
void anchor_main(qml_store_t * s)
{
    store_t * f = SS(s);
    std::unique_lock<std::mutex> g(f->amu);
    while (!f->astop)
    {
        f->acv.wait_for(g, std::chrono::seconds(1));
        if (!f->adirty)
            continue;
        g.unlock();
        anchor_flush(s);
        g.lock();
    }
}

//------------------------------------------------------------
//Func : f_session_alloc
//  in: s — store; tenant_id, user_id, agent_id — owner; out (out) — new identity
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_session_alloc(qml_store_t * s, const char * tenant_id, const char * user_id, const char * agent_id,
                             qml_identity_t * out)
{
    return write_tx(s, [&] { return M(s)->ops->session_alloc(M(s), tenant_id, user_id, agent_id, out); });
}

//------------------------------------------------------------
//Func : f_session_get
//  in: s — store; id — session; out (out) — row
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_session_get(qml_store_t * s, const qml_identity_t * id, qml_session_meta_t * out)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->session_get(M(s), id, out);
}

//------------------------------------------------------------
//Func : f_session_list
//  in: s — store; tenant_id, user_id; before_updated; limit; out (out), n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO, QML_ERR_UNSUPPORTED (backend without it)
//------------------------------------------------------------
qml_status_t f_session_list(qml_store_t * s, const char * tenant_id, const char * user_id, int64_t before_updated, uint32_t limit,
                            qml_session_meta_t ** out, size_t * n)
{
    *out = nullptr;
    *n = 0;
    if (!M(s)->ops->session_list)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->session_list(M(s), tenant_id, user_id, before_updated, limit, out, n);
}

//------------------------------------------------------------
//Func : f_session_title
//  in: s — store; owner_hash; title; first_only
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED (backend without it)
//------------------------------------------------------------
qml_status_t f_session_title(qml_store_t * s, uint64_t owner_hash, const char * title, int first_only)
{
    if (!M(s)->ops->session_title)
        return QML_ERR_UNSUPPORTED;
    return write_tx(s, [&] { return M(s)->ops->session_title(M(s), owner_hash, title, first_only); });
}

//------------------------------------------------------------
//Func : f_rig_row
//  in: s — store; mem_id; owner_hash (out), turn_no (out), created_us (out), text (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_rig_row(qml_store_t * s, int64_t mem_id, uint64_t * owner_hash, int64_t * turn_no, int64_t * created_us, char ** text)
{
    *text = nullptr;
    if (!M(s)->ops->rig_row)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->rig_row(M(s), mem_id, owner_hash, turn_no, created_us, text);
}

//------------------------------------------------------------
//Func : f_tenant_usage
//  in: s — store; tenant_id; sessions (out), bytes (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_tenant_usage(qml_store_t * s, const char * tenant_id, uint64_t * sessions, uint64_t * bytes)
{
    *sessions = *bytes = 0;
    if (!M(s)->ops->tenant_usage)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->tenant_usage(M(s), tenant_id, sessions, bytes);
}

//------------------------------------------------------------
//Func : f_tenant_doc_get
//  in: s — store; tenant_id, kind; out (out) — malloc'd text
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_NO_MEMORY, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_tenant_doc_get(qml_store_t * s, const char * tenant_id, const char * kind, char ** out)
{
    *out = nullptr;
    if (!M(s)->ops->tenant_doc_get)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->tenant_doc_get(M(s), tenant_id, kind, out);
}

//------------------------------------------------------------
//Func : f_tenant_doc_put
//  in: s — store; tenant_id, kind; body — NULL / "" removes it
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_tenant_doc_put(qml_store_t * s, const char * tenant_id, const char * kind, const char * body)
{
    if (!M(s)->ops->tenant_doc_put)
        return QML_ERR_UNSUPPORTED;
    return write_tx(s, [&] { return M(s)->ops->tenant_doc_put(M(s), tenant_id, kind, body); });
}

//------------------------------------------------------------
//Func : f_session_put
//  in: s — store; meta — row; epoch — caller's lock epoch (fencing)
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_session_put(qml_store_t * s, const qml_session_meta_t * meta, int64_t epoch)
{
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), meta->id.hash, epoch);
        return r == QML_OK ? M(s)->ops->session_put(M(s), meta) : r;
    });
}

//------------------------------------------------------------
//Func : f_session_del
//rows of every table in one transaction, then the payloads
//  in: s — store; id — session; epoch — caller's lock epoch
// out: QML_OK, QML_ERR_BUSY, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_session_del(qml_store_t * s, const qml_identity_t * id, int64_t epoch)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    // every segment of the session whatever its state (READY / WRITING from the live list, STALE from the dead list)
    std::vector<qml_seg_key_t> mine;
    for (int pass = 0; pass < 2; pass++)
    {
        qml_seg_key_t * keys = nullptr;
        size_t n = 0;
        qml_status_t lr = pass ? M(s)->ops->seg_list_dead(M(s), INT32_MAX, &keys, &n)
                               : M(s)->ops->seg_list_live(M(s), INT32_MAX, &keys, &n);
        if (lr == QML_OK)
            for (size_t i = 0; i < n; i++)
                if (keys[i].owner_hash == id->hash)
                    mine.push_back(keys[i]);
        free(keys);
    }
    qml_status_t r = tx(s, [&] {
        qml_status_t f = M(s)->ops->fence(M(s), id->hash, epoch);
        return f == QML_OK ? M(s)->ops->session_del(M(s), id) : f;   // the wrapped DEK row goes too
    });
    if (r == QML_OK)
    {
        forget_key(s, id->hash);                      // crypto-erasure: no copy of the DEK stays in memory
        for (const auto & k : mine)
            B(s)->ops->del(B(s), &k);                 // a leftover is removed by sweep
        if (B(s)->ops->drop_owner)
            B(s)->ops->drop_owner(B(s), id->hash);    // one file per session: its space returns at once
    }
    return r;
}

//------------------------------------------------------------
//Func : f_session_lock
//  in: s — store; id — session; node_id, pid — owner; out_epoch (out) — fencing token
// out: QML_OK, QML_ERR_BUSY, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_session_lock(qml_store_t * s, const qml_identity_t * id, uint64_t node_id, int32_t pid, int64_t * out_epoch)
{
    return write_tx(s, [&] { return M(s)->ops->session_lock(M(s), id, node_id, pid, s->params.lease_ms, out_epoch); });
}

//------------------------------------------------------------
//Func : f_session_renew
//  in: s — store; id — session; epoch — owner's epoch
// out: QML_OK, QML_ERR_BUSY (fenced)
//------------------------------------------------------------
qml_status_t f_session_renew(qml_store_t * s, const qml_identity_t * id, int64_t epoch)
{
    return write_tx(s, [&] { return M(s)->ops->session_renew(M(s), id, epoch, s->params.lease_ms); });
}

//------------------------------------------------------------
//Func : f_session_set_date
//  in: s — store; id — session; epoch — owner's epoch (fencing); fixed_day, last_day — date policy C state
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_session_set_date(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int32_t fixed_day,
                                int32_t last_day)
{
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        return r == QML_OK ? M(s)->ops->session_set_date(M(s), id, fixed_day, last_day) : r;
    });
}

//------------------------------------------------------------
//Func : f_session_set_vocab
//  in: s — store; id — session; epoch — owner's epoch (fencing); vocab_fp — tokenizer fingerprint
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_session_set_vocab(qml_store_t * s, const qml_identity_t * id, int64_t epoch, const uint8_t vocab_fp[32])
{
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        return r == QML_OK ? M(s)->ops->session_set_vocab(M(s), id, vocab_fp) : r;
    });
}

//------------------------------------------------------------
//Func : f_rig_segments
//  in: s — store; owner_hash; label; max; values, first_turn, first_us, n (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_segments(qml_store_t * s, uint64_t owner_hash, const char * label, int max, char ** values, int64_t * first_turn,
                            int64_t * first_us, int * n)
{
    *n = 0;
    if (!M(s)->ops->rig_segments)
        return QML_ERR_UNSUPPORTED;
    return M(s)->ops->rig_segments(M(s), owner_hash, label, max, values, first_turn, first_us, n);
}

//------------------------------------------------------------
//Func : f_rig_time_rows
//  in: s — store; owner_hash — session; from_us, to_us — created_us range; max; mem_ids, turn_no, created_us, n (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (backend without it), store errors
//------------------------------------------------------------
qml_status_t f_rig_time_rows(qml_store_t * s, uint64_t owner_hash, int64_t from_us, int64_t to_us, int max, int64_t * mem_ids,
                             int64_t * turn_no, int64_t * created_us, int * n)
{
    *n = 0;
    if (!M(s)->ops->rig_time_rows)
        return QML_ERR_UNSUPPORTED;
    return M(s)->ops->rig_time_rows(M(s), owner_hash, from_us, to_us, max, mem_ids, turn_no, created_us, n);
}

//------------------------------------------------------------
//Func : f_session_unlock
//  in: s — store; id — session; epoch — owner's epoch
// out: QML_OK, QML_ERR_BUSY (not the owner)
//------------------------------------------------------------
qml_status_t f_session_unlock(qml_store_t * s, const qml_identity_t * id, int64_t epoch)
{
    return write_tx(s, [&] { return M(s)->ops->session_unlock(M(s), id, epoch); });
}

//------------------------------------------------------------
//Func : f_log_append
//lock epoch fencing + durable token log: fenced append, returns after the durable commit
//  in: s — store; id — session; epoch — lock epoch; recs, n — rows
// out: QML_OK, QML_ERR_BUSY, QML_ERR_INVALID_ARG (gap), QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_log_append(qml_store_t * s, const qml_identity_t * id, int64_t epoch, const qml_token_rec_t * recs, size_t n)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t kr = key_of(s, id->hash, dek, &encrypted);
    if (kr != QML_OK)
        return kr;
    if (encrypted)
    {
        // encryption option: the rows go in as one encrypted block (qml_token_block)
        std::vector<uint8_t> body;
        kr = n ? block_seal(dek, id->hash, 0, recs[0].pos, recs, n, body, 1) : QML_OK;
        qml_secret_cleanse(dek, sizeof dek);
        if (kr != QML_OK || !n)
            return kr;
        return write_tx(s, [&] {
            qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
            if (r != QML_OK)
                return r;
            r = M(s)->ops->block_append(M(s), id, 0, recs[0].pos, QML_CAST(uint32_t, n), body.data(), body.size());
            hook(s, "log_append:before_commit");
            return r;
        });
    }
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        if (r != QML_OK)
            return r;
        r = M(s)->ops->log_append(M(s), id, recs, n);
        hook(s, "log_append:before_commit");
        return r;
    });
}

//------------------------------------------------------------
//Func : f_log_read
//  in: s — store; id — session; out (out), out_n (out) — rows (malloc'd)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t f_log_read(qml_store_t * s, const qml_identity_t * id, qml_token_rec_t ** out, size_t * out_n)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t r = key_of(s, id->hash, dek, &encrypted);
    if (r != QML_OK)
        return r;
    if (!encrypted)
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        return M(s)->ops->log_read(M(s), id, out, out_n);
    }
    block_copy_t c;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = M(s)->ops->block_list(M(s), id->hash, 0, block_collect, &c);
    }
    std::vector<qml_token_rec_t> rows;
    if (r == QML_OK)
        r = blocks_open(dek, id->hash, 0, c, rows);
    qml_secret_cleanse(dek, sizeof dek);
    for (size_t i = 0; r == QML_OK && i < rows.size(); i++)
        if (rows[i].pos != QML_CAST(int32_t, i))
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "encrypted token log: row %zu has position %d", i,
                              rows[i].pos);
    *out_n = 0;
    *out = r == QML_OK ? QML_PTR_CAST(qml_token_rec_t *, malloc(sizeof(qml_token_rec_t) * (rows.size() ? rows.size() : 1))) : nullptr;
    if (r == QML_OK && !*out)
        r = QML_ERR_NO_MEMORY;
    if (r == QML_OK)
    {
        if (!rows.empty())
            memcpy(*out, rows.data(), sizeof(qml_token_rec_t) * rows.size());
        *out_n = rows.size();
    }
    if (!rows.empty())
        qml_secret_cleanse(rows.data(), sizeof(qml_token_rec_t) * rows.size());
    return r;
}

//------------------------------------------------------------
//Func : f_log_trim
//TAWT in one fenced transaction (archive, renumber, segments STALE)
//  in: s — store; id — session; epoch; keep_from_pos; turn_text_utf8 — archived text for search
// out: QML_OK, QML_ERR_BUSY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_log_trim(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int32_t keep_from_pos,
                        const char * turn_text_utf8)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t kr = key_of(s, id->hash, dek, &encrypted);
    if (kr != QML_OK)
        return kr;
    if (encrypted)
    {
        // encryption option: the same TAWT on decrypted rows; the archived rows become one encrypted
        // archive block, the rest of the log one renumbered block. The archived text is not indexed
        // (a full-text index would keep it in the clear).
        kr = write_tx(s, [&] {
            qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
            block_copy_t c, a;
            std::vector<qml_token_rec_t> rows;
            if (r == QML_OK)
                r = M(s)->ops->block_list(M(s), id->hash, 0, block_collect, &c);
            if (r == QML_OK)
                r = M(s)->ops->block_list(M(s), id->hash, 1, block_collect, &a);
            if (r == QML_OK)
                r = blocks_open(dek, id->hash, 0, c, rows);
            if (r != QML_OK)
                return r;
            int32_t pfx = keep_from_pos;                       // first row outside the system prefix
            for (const auto & x : rows)
                if (!(x.flags & QML_TOK_SYSTEM_PFX))
                {
                    pfx = std::min(pfx, x.pos);
                    break;
                }
            if (keep_from_pos <= pfx || keep_from_pos > QML_CAST(int32_t, rows.size()))
                return QML_OK;
            int64_t arch0 = 0;
            for (size_t i = 0; i < a.seq0.size(); i++)
                arch0 = std::max<int64_t>(arch0, a.seq0[i] + a.n[i]);
            std::vector<qml_token_rec_t> moved(rows.begin() + pfx, rows.begin() + keep_from_pos), live;
            for (size_t i = 0; i < moved.size(); i++)
                moved[i].pos = QML_CAST(int32_t, arch0 + QML_CAST(int64_t, i));
            const int32_t d = keep_from_pos - pfx;
            live.assign(rows.begin(), rows.begin() + pfx);
            for (size_t i = QML_CAST(size_t, keep_from_pos); i < rows.size(); i++)
            {
                qml_token_rec_t x = rows[i];
                x.pos -= d;
                live.push_back(x);
            }
            std::vector<uint8_t> ab, lb;
            r = block_seal(dek, id->hash, 1, arch0, moved.data(), moved.size(), ab, 4);
            if (r == QML_OK)
                r = block_seal(dek, id->hash, 0, 0, live.data(), live.size(), lb, 4);
            if (r == QML_OK)
                r = M(s)->ops->block_append(M(s), id, 1, arch0, QML_CAST(uint32_t, moved.size()), ab.data(), ab.size());
            if (r == QML_OK)
                r = M(s)->ops->block_replace_log(M(s), id, QML_CAST(uint32_t, live.size()), lb.data(), lb.size(), pfx);
            qml_secret_cleanse(rows.data(), rows.size() * sizeof(qml_token_rec_t));
            qml_secret_cleanse(moved.data(), moved.size() * sizeof(qml_token_rec_t));
            qml_secret_cleanse(live.data(), live.size() * sizeof(qml_token_rec_t));
            return r;
        });
        qml_secret_cleanse(dek, sizeof dek);
        return kr;
    }
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        return r == QML_OK ? M(s)->ops->log_trim_to_archive(M(s), id, keep_from_pos, turn_text_utf8) : r;
    });
}

//------------------------------------------------------------
//Type : forget_plan_t — what a forget changes, computed from the session's rows
//------------------------------------------------------------
struct forget_plan_t
{
    std::vector<qml_token_rec_t> live;          // log rows kept, renumbered
    std::vector<qml_token_rec_t> arch;          // archive rows kept (positions as stored)
    std::vector<int64_t>         mem;           // turns whose memory rows go
    int32_t                      from_pos = 0;  // first row whose KV is recomputed
    bool                         arch_hit = false;
    bool                         clear_title = false;
};

//------------------------------------------------------------
//Func : forget_plan
//  in: live, arch — the session's log and archive rows; turns, n — forgotten turns; p (out)
// out: QML_OK, QML_ERR_INVALID_ARG (a system prefix turn), QML_ERR_NOT_FOUND (a turn not held)
//------------------------------------------------------------
qml_status_t forget_plan(const std::vector<qml_token_rec_t> & live, const std::vector<qml_token_rec_t> & arch,
                         const int64_t * turns, size_t n, forget_plan_t * p)
{
    std::set<int64_t> f(turns, turns + n), seen;
    int32_t pfx = QML_CAST(int32_t, live.size());                    // first row outside the system prefix
    for (const auto & x : live)
        if (!(x.flags & QML_TOK_SYSTEM_PFX))
        {
            pfx = x.pos;
            break;
        }
    p->from_pos = QML_CAST(int32_t, live.size());
    for (const auto & x : live)
        if (f.count(x.turn_no))
        {
            if (x.flags & QML_TOK_SYSTEM_PFX)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INVALID_ARG), "forget: turn %lld is part of the system prefix",
                                     QML_CAST(long long, x.turn_no));
            seen.insert(x.turn_no);
            p->from_pos = std::min(p->from_pos, x.pos);
        }
    for (const auto & x : arch)
        if (f.count(x.turn_no))
        {
            seen.insert(x.turn_no);
            p->arch_hit = true;
        }
        else
            p->arch.push_back(x);
    if (seen.size() != f.size())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "forget: %zu of %zu turns are not in the session",
                             f.size() - seen.size(), f.size());
    if (p->arch_hit)
        p->from_pos = std::min(p->from_pos, pfx);              // the tail KV was computed over the archived middle
    for (const auto & x : live)
        if (!f.count(x.turn_no))
        {
            qml_token_rec_t y = x;
            y.pos = QML_CAST(int32_t, p->live.size());
            p->live.push_back(y);
        }
    // exchanges in order (archive first): a user turn up to the next one; memory rows are per exchange
    std::vector<std::pair<int64_t, uint8_t>> order;            // turn, role
    for (const auto * v : { &arch, &live })
        for (const auto & x : *v)
            if (order.empty() || order.back().first != x.turn_no)
                order.emplace_back(x.turn_no, x.role);
    bool first_user = true;
    for (size_t i = 0; i < order.size();)
    {
        size_t j = i + 1;
        while (j < order.size() && order[j].second != QML_TURN_USER)
            j++;
        bool hit = false;
        for (size_t k = i; k < j; k++)
            hit = hit || f.count(order[k].first);
        if (order[i].second == QML_TURN_USER)
        {
            if (first_user && f.count(order[i].first))
                p->clear_title = true;                          // the chat title is the first user message
            first_user = false;
        }
        for (size_t k = i; hit && k < j; k++)
            p->mem.push_back(order[k].first);
        i = j;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : f_log_forget
//forget request in one fenced transaction (qml_store_ops_t.log_forget)
//  in: s — store; id — session; epoch; turns, n — forgotten turns; text_fn, user — archive search text
//  in: out_from_pos (out) — first position whose KV is recomputed (may be NULL)
// out: QML_OK, QML_ERR_BUSY, QML_ERR_INVALID_ARG, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_log_forget(qml_store_t * s, const qml_identity_t * id, int64_t epoch, const int64_t * turns, size_t n,
                          qml_forget_text_fn text_fn, void * user, int32_t * out_from_pos)
{
    if (!n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INVALID_ARG), "forget: no turns");
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t kr = key_of(s, id->hash, dek, &encrypted);
    if (kr != QML_OK)
        return kr;
    forget_plan_t p;
    std::vector<qml_token_rec_t> live, arch;
    kr = write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        if (r != QML_OK)
            return r;
        if (encrypted)
        {
            block_copy_t c, a;
            r = M(s)->ops->block_list(M(s), id->hash, 0, block_collect, &c);
            if (r == QML_OK)
                r = M(s)->ops->block_list(M(s), id->hash, 1, block_collect, &a);
            if (r == QML_OK)
                r = blocks_open(dek, id->hash, 0, c, live);
            if (r == QML_OK)
                r = blocks_open(dek, id->hash, 1, a, arch);
        }
        else
        {
            qml_token_rec_t * v = nullptr;
            size_t k = 0;
            r = M(s)->ops->log_read(M(s), id, &v, &k);
            if (r == QML_OK)
                live.assign(v, v + k);
            free(v);
            v = nullptr;
            if (r == QML_OK && (r = M(s)->ops->archive_read(M(s), id->hash, &v, &k)) == QML_OK)
                arch.assign(v, v + k);
            free(v);
        }
        if (r == QML_OK)
            r = forget_plan(live, arch, turns, n, &p);
        if (r != QML_OK)
            return r;
        const size_t P = QML_CAST(size_t, p.from_pos);
        if (!encrypted)
        {
            // rows from P out, the kept ones back renumbered; then archive, index and memory rows
            r = M(s)->ops->log_rewind(M(s), id, p.from_pos);
            if (r == QML_OK && p.live.size() > P)
                r = M(s)->ops->log_append(M(s), id, p.live.data() + P, p.live.size() - P);
            if (r == QML_OK)
                r = M(s)->ops->forget_turns(M(s), id, turns, n, p.mem.data(), p.mem.size(), p.clear_title, text_fn, user);
            return r;
        }
        std::vector<uint8_t> lb, ab;
        r = block_seal(dek, id->hash, 0, 0, p.live.data(), p.live.size(), lb, 4);
        if (r == QML_OK)
            r = M(s)->ops->block_replace_log(M(s), id, QML_CAST(uint32_t, p.live.size()), lb.data(), lb.size(), p.from_pos);
        if (r == QML_OK)
            r = M(s)->ops->log_rewind(M(s), id, QML_CAST(int32_t, p.live.size()));   // counters, the prefix-caching hash
        if (r == QML_OK && p.arch_hit)
        {
            for (size_t i = 0; i < p.arch.size(); i++)
                p.arch[i].pos = QML_CAST(int32_t, i);                    // the archive re-sealed from position 0
            r = M(s)->ops->block_delete_archive(M(s), id->hash);
            if (r == QML_OK && !p.arch.empty())
                r = block_seal(dek, id->hash, 1, 0, p.arch.data(), p.arch.size(), ab, 4);
            if (r == QML_OK && !p.arch.empty())
                r = M(s)->ops->block_append(M(s), id, 1, 0, QML_CAST(uint32_t, p.arch.size()), ab.data(), ab.size());
        }
        if (r == QML_OK)
            r = M(s)->ops->forget_turns(M(s), id, turns, n, p.mem.data(), p.mem.size(), p.clear_title, nullptr, nullptr);
        return r;
    });
    for (auto * v : { &live, &arch, &p.live, &p.arch })
        if (!v->empty())
            qml_secret_cleanse(v->data(), v->size() * sizeof(qml_token_rec_t));
    qml_secret_cleanse(dek, sizeof dek);
    if (kr == QML_OK && out_from_pos)
        *out_from_pos = p.from_pos;
    return kr;
}

//------------------------------------------------------------
//Func : f_log_rewind
//the log back to its first from_pos rows in one fenced transaction (encrypted sessions: the kept rows re-sealed
//as one block, the prefix-caching hash dropped)
//  in: s — store; id — session; epoch; from_pos — rows kept
// out: QML_OK, QML_ERR_BUSY, QML_ERR_IO, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t f_log_rewind(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int32_t from_pos)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t kr = key_of(s, id->hash, dek, &encrypted);
    if (kr != QML_OK)
        return kr;
    if (!encrypted)
        return write_tx(s, [&] {
            qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
            if (r == QML_OK)
                r = M(s)->ops->log_rewind(M(s), id, from_pos);
            hook(s, "log_rewind:before_commit");
            return r;
        });
    kr = write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        block_copy_t c;
        std::vector<qml_token_rec_t> rows;
        if (r == QML_OK)
            r = M(s)->ops->block_list(M(s), id->hash, 0, block_collect, &c);
        if (r == QML_OK)
            r = blocks_open(dek, id->hash, 0, c, rows);
        if (r != QML_OK)
            return r;
        if (from_pos < 0 || from_pos > QML_CAST(int32_t, rows.size()))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INVALID_ARG), "rewind to %d of %zu rows", from_pos, rows.size());
        std::vector<uint8_t> lb;
        r = block_seal(dek, id->hash, 0, 0, rows.data(), QML_CAST(size_t, from_pos), lb, 4);
        if (r == QML_OK)
            r = M(s)->ops->block_replace_log(M(s), id, QML_CAST(uint32_t, from_pos), lb.data(), lb.size(), from_pos);
        if (r == QML_OK)
            r = M(s)->ops->log_rewind(M(s), id, from_pos);      // the prefix-caching hash (no plaintext rows here)
        qml_secret_cleanse(rows.data(), rows.size() * sizeof(qml_token_rec_t));
        return r;
    });
    qml_secret_cleanse(dek, sizeof dek);
    return kr;
}

//------------------------------------------------------------
//Func : f_archive_search
//  in: s — store; id — session; query; k; out (out), out_n (out) — hits
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_archive_search(qml_store_t * s, const qml_identity_t * id, const char * query, int k, qml_archive_hit_t * out,
                              int * out_n)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    *out_n = 0;
    qml_status_t r = key_of(s, id->hash, dek, &encrypted);
    qml_secret_cleanse(dek, sizeof dek);
    if (r != QML_OK || encrypted)
        return r;                                     // encryption option: the archive has no full-text index
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->archive_search(M(s), id, query, k, out, out_n);
}

//------------------------------------------------------------
//Func : evict_session_chain
//removes every READY segment of a session nobody holds (rows, then payloads)
//and marks the session token-log-only; caller holds the mutex
//  in: s — store; owner_hash — session
// out: payload bytes released
//------------------------------------------------------------
uint64_t evict_session_chain(qml_store_t * s, uint64_t owner_hash)
{
    qml_iskv_chain_t ch;
    if (M(s)->ops->seg_chain(M(s), owner_hash, &ch) != QML_OK)
        return 0;
    uint64_t freed = 0;
    qml_status_t r = tx(s, [&] {
        for (uint32_t i = 0; i < ch.n_segs; i++)
        {
            qml_status_t d = M(s)->ops->seg_delete(M(s), &ch.segs[i].key);
            if (d != QML_OK)
                return d;
        }
        qml_identity_t id;
        memset(&id, 0, sizeof id);
        id.hash = owner_hash;
        qml_session_meta_t meta;
        if (M(s)->ops->session_get(M(s), &id, &meta) == QML_OK && meta.lock_state != QML_LOCK_HELD)
        {
            meta.state = QML_SESS_LOG_ONLY;
            return M(s)->ops->session_put(M(s), &meta);
        }
        return QML_OK;
    });
    if (r == QML_OK)
    {
        for (uint32_t i = 0; i < ch.n_segs; i++)
        {
            B(s)->ops->del(B(s), &ch.segs[i].key);
            freed += ch.segs[i].payload_bytes;
            s->evicted_segments++;
        }
        if (B(s)->ops->drop_owner)
            B(s)->ops->drop_owner(B(s), owner_hash);  // the whole chain is gone: delete the session file
    }
    free(ch.segs);
    return freed;
}

//------------------------------------------------------------
//Func : evict_lru
//evicts chains of idle sessions, least recently used first, other than keep
//  in: s — store; need — bytes wanted (0 = one chain); keep — session not to touch
// out: bytes released
//------------------------------------------------------------
uint64_t evict_lru(qml_store_t * s, uint64_t need, uint64_t keep)
{
    qml_iskv_segment_t * c = nullptr;
    size_t n = 0;
    uint64_t freed = 0;
    if (M(s)->ops->seg_list_lru(M(s), 256, &c, &n) != QML_OK)
        return 0;
    std::vector<uint64_t> done;
    for (size_t i = 0; i < n && (need == 0 ? freed == 0 : freed < need); i++)
    {
        uint64_t o = c[i].key.owner_hash;
        if (o == keep || std::find(done.begin(), done.end(), o) != done.end())
            continue;
        done.push_back(o);
        freed += evict_session_chain(s, o);
    }
    free(c);
    return freed;
}

//------------------------------------------------------------
//Func : f_seg_put
//READY + version in one transaction, with eviction / fallback. payload = qml_qkvf_header_t + data
//  in: s — store; epoch — lock epoch; seg — segment (seg_id 0 = allocate; filled);
//  in: payload — QKVF image
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_FORMAT (not QKVF), QML_ERR_QUOTA (no space
//      even after eviction: segment dropped, session falls back to its token log), QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_seg_put(qml_store_t * s, int64_t epoch, qml_iskv_segment_t * seg, const void * payload)
{
    const qml_qkvf_header_t * h = QML_PTR_CAST(const qml_qkvf_header_t *, payload);
    if (!payload || h->magic != QML_QKVF_MAGIC || h->owner_hash != seg->key.owner_hash)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "seg_put: payload is not a QKVF of this session");
    const uint64_t plain_bytes = sizeof *h + h->payload_bytes;
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t kr = key_of(s, seg->key.owner_hash, dek, &encrypted);
    if (kr != QML_OK)
        return kr;
    // encryption option: the payload is stored as AES-256-GCM chunks (encrypted below, once the
    // WRITING row has given the segment its id, which the chunks are bound to)
    // storage format 2 (QML_QKVF_FLAG_BLOCKS): chunks of identity-block pieces, cut by the
    // image's layout; the block record carries the layout (and the tags without encryption)
    blk_layout_t L;
    seg_plan_t plan;
    const bool v2 = (h->flags & QML_QKVF_FLAG_BLOCKS) != 0;
    if (v2 && (!blk_layout_of(h, &L) || !plan_v2(L, seg, encrypted, &plan) || plan.plain_total != plain_bytes))
    {
        qml_secret_cleanse(dek, sizeof dek);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "seg_put: identity-block layout does not fit the image");
    }
    const uint64_t bytes = v2 ? plan.end.back() : encrypted ? qml_enc_size(plain_bytes) : plain_bytes;
    seg->encrypted = encrypted ? 1 : 0;
    seg->payload_bytes = bytes;
    seg->n_chunks = QML_CAST(uint32_t, (bytes + (4ull << 20) - 1) / (4ull << 20));   // the blob backend's 4 MiB records
    // the facade lock guards the meta connection only: the payload write (tens of MB to GB) runs
    // without it so token-log appends and lookups of other sessions do not wait behind it (M7 stats).
    // The WRITING row exists before the payload, so a concurrent sweep keeps the payload (sweep grace).
    qml_status_t r;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = tx(s, [&] {
            qml_status_t f = M(s)->ops->fence(M(s), seg->key.owner_hash, epoch);
            return f == QML_OK ? M(s)->ops->seg_insert(M(s), seg, &h->config) : f;
        });
        if (r != QML_OK)
            return r;
        hook(s, "seg_put:after_writing");
        if (s->params.blob_budget_bytes)
        {
            qml_store_stats_t st;
            memset(&st, 0, sizeof st);
            M(s)->ops->stats(M(s), &st);
            if (st.blob_bytes + bytes > s->params.blob_budget_bytes)
                evict_lru(s, st.blob_bytes + bytes - s->params.blob_budget_bytes, seg->key.owner_hash);
        }
    }
    std::vector<uint8_t> enc;
    std::vector<const void *> cp;                     // format 2: plaintext chunks
    for (size_t k = 0, o = 0; v2 && k < plan.plain.size(); o += plan.plain[k], k++)
        cp.push_back(QML_PTR_CAST(const uint8_t *, payload) + o);
    if (encrypted && v2)
    {
        enc.resize(bytes);
        std::vector<void *> dp(plan.end.size());
        for (size_t k = 0; k < dp.size(); k++)
            dp[k] = enc.data() + (k ? plan.end[k - 1] : 0);
        r = qml_encrypt_list(dek, plan.ad.data(), cp.data(), plan.plain.data(), QML_CAST(uint32_t, cp.size()), dp.data(), SS(s)->enc_threads);
        qml_secret_cleanse(dek, sizeof dek);
        if (r != QML_OK)
        {
            std::lock_guard<std::mutex> g(SS(s)->mu);
            tx(s, [&] { return M(s)->ops->seg_delete(M(s), &seg->key); });
            return r;
        }
        payload = enc.data();
    }
    else if (encrypted)
    {
        const qml_aead_ad_t ad = seg_ad(seg);
        enc.resize(bytes);
        r = qml_encrypt_payload(dek, &ad, payload, plain_bytes, enc.data(), bytes, SS(s)->enc_threads);
        qml_secret_cleanse(dek, sizeof dek);
        if (r != QML_OK)
        {
            std::lock_guard<std::mutex> g(SS(s)->mu);
            tx(s, [&] { return M(s)->ops->seg_delete(M(s), &seg->key); });
            return r;
        }
        payload = enc.data();
    }
    std::vector<uint8_t> mac;
    if (v2)
    {
        // the block record: layout always, tags when the session has a MAC and no encryption
        const bool tags = !encrypted && SS(s)->mac_on;
        uint8_t key[QML_MAC_KEY_BYTES], kek_id[16] = {}, nonce[QML_MAC_NONCE_BYTES] = {};
        if (tags)
        {
            std::lock_guard<std::mutex> g(SS(s)->kmu);
            memcpy(key, SS(s)->mac_key, sizeof key);
            memcpy(kek_id, SS(s)->mac_kek_id, 16);
        }
        blk_record(L, QML_CAST(uint32_t, plan.end.size()), kek_id, nullptr, tags, mac);
        if (tags && !qml_secret_random(nonce, QML_MAC_NONCE_BYTES))
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "segment MAC nonce");
        else if (tags)
        {
            memcpy(mac.data() + 17, nonce, QML_MAC_NONCE_BYTES);
            r = qml_mac_list(key, plan.ad.data(), nonce, cp.data(), plan.plain.data(), QML_CAST(uint32_t, cp.size()),
                             mac.data() + k_blk_head + L.digests.size(), SS(s)->enc_threads);
        }
        if (tags)
            qml_secret_cleanse(key, sizeof key);
        if (r != QML_OK)
        {
            std::lock_guard<std::mutex> g(SS(s)->mu);
            tx(s, [&] { return M(s)->ops->seg_delete(M(s), &seg->key); });
            return r;
        }
    }
    else if (!encrypted && SS(s)->mac_on && (r = mac_make(s, seg, payload, bytes, mac)) != QML_OK)
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        tx(s, [&] { return M(s)->ops->seg_delete(M(s), &seg->key); });
        return r;
    }
    r = B(s)->ops->put(B(s), &seg->key, payload, bytes);
    for (int tries = 0; r == QML_ERR_MAKE(QML_MOD_STORE, QML_E_QUOTA) && tries < 8; tries++)
    {
        {
            std::lock_guard<std::mutex> g(SS(s)->mu);
            if (!evict_lru(s, bytes, seg->key.owner_hash))
                break;
        }
        r = B(s)->ops->put(B(s), &seg->key, payload, bytes);
    }
    if (r != QML_OK)
    {
        // the segment is dropped; the token log still rebuilds the KV by prefill
        std::lock_guard<std::mutex> g(SS(s)->mu);
        tx(s, [&] { return M(s)->ops->seg_delete(M(s), &seg->key); });
        s->log_only_fallbacks++;
        return r;
    }
    hook(s, "seg_put:after_blob");
    r = write_tx(s, [&] {
        qml_status_t f = M(s)->ops->fence(M(s), seg->key.owner_hash, epoch);
        if (f == QML_OK && !mac.empty())
            f = M(s)->ops->seg_mac_put(M(s), &seg->key, mac.data(), mac.size());   // the MAC and READY together
        return f == QML_OK ? M(s)->ops->seg_set_ready(M(s), seg) : f;
    });
    if (r == QML_OK)
        seg->state = QML_SEG_READY;
    hook(s, "seg_put:after_ready");
    return r;                                   // fenced: WRITING row + payload stay for sweep
}

//------------------------------------------------------------
//Func : f_seg_get_image
//the stored image (decrypted / MAC checked) and its size
//  in: s — store; key — segment; seg (out) — row; payload (out) — malloc'd image (NULL = row only); n_out (out) — bytes
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INTEGRITY (payload CRC / MAC / tag), QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t f_seg_get_image(qml_store_t * s, const qml_seg_key_t * key, qml_iskv_segment_t * seg, void ** payload, uint64_t * n_out)
{
    qml_status_t r;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = M(s)->ops->seg_get(M(s), key, seg);
    }
    if (r != QML_OK || !payload)
        return r;
    uint64_t n = 0;
    r = B(s)->ops->get(B(s), key, payload, &n);
    *n_out = n;
    if (r == QML_OK && !seg->encrypted)
    {
        // session MAC: every chunk checked (in parallel) when the segment has one
        mac_check_t c;
        r = mac_load(s, seg, &c);
        if (r == QML_OK && c.plan.end.back() != n)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "segment %u: %llu bytes for its chunks", key->seg_id, QML_CAST(unsigned long long, n));
        if (r == QML_OK && c.has)
        {
            std::vector<qml_iov_t> iov;
            std::vector<uint32_t> iov0{ 0 };
            for (size_t k = 0; k < c.plan.end.size(); k++)
            {
                const uint64_t a = k ? c.plan.end[k - 1] : 0;
                iov.push_back({ QML_PTR_CAST(const uint8_t *, *payload) + a, c.plan.end[k] - a });
                iov0.push_back(QML_CAST(uint32_t, iov.size()));
            }
            r = mac_verify(&c, 0, iov.data(), iov0.data(), QML_CAST(uint32_t, iov.size()));
            if (r == QML_OK)
                SS(s)->mac_verified++;
        }
        if (r != QML_OK)
        {
            free(*payload);
            *payload = nullptr;
        }
        return r;
    }
    if (r != QML_OK)
        return r;
    // encryption option: every chunk decrypted (in parallel) into a plaintext image
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    mac_check_t c;                                       // format 2: the chunk layout from the block record
    r = mac_load(s, seg, &c);
    if (r == QML_OK && (c.plan.end.empty() || c.plan.end.back() != n))
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "encrypted segment %u: %llu bytes for its chunks", key->seg_id,
                          QML_CAST(unsigned long long, n));
    const uint64_t plain = r != QML_OK ? 0 : c.plan.v2 ? c.plan.plain_total : qml_runner_size(n);
    uint8_t * out = plain ? QML_PTR_CAST(uint8_t *, qml_alloc_nodump(plain)) : nullptr;     // decrypted KV: not in a core dump
    r = r != QML_OK ? r
        : out       ? key_of(s, key->owner_hash, dek, &encrypted)
                    : qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "encrypted segment of %llu bytes", QML_CAST(unsigned long long, n));
    if (r == QML_OK && !encrypted)
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "encrypted segment of a session without a key");
    if (r == QML_OK && c.plan.v2)
    {
        std::vector<const void *> ptr;
        std::vector<uint64_t> len, at;
        for (size_t k = 0, o = 0; k < c.plan.end.size(); o += c.plan.plain[k], k++)
        {
            const uint64_t a = k ? c.plan.end[k - 1] : 0;
            ptr.push_back(QML_PTR_CAST(const uint8_t *, *payload) + a);
            len.push_back(c.plan.end[k] - a);
            at.push_back(o);
        }
        r = qml_decrypt_list(dek, c.plan.ad.data(), ptr.data(), len.data(), QML_CAST(uint32_t, ptr.size()), out, at.data(), SS(s)->enc_threads, nullptr);
        qml_secret_cleanse(dek, sizeof dek);
    }
    else if (r == QML_OK)
    {
        const uint32_t chunks = QML_CAST(uint32_t, (n + QML_ENC_CHUNK_BYTES - 1) / QML_ENC_CHUNK_BYTES);
        std::vector<const void *> ptr(chunks);
        std::vector<uint64_t> len(chunks);
        for (uint32_t i = 0; i < chunks; i++)
        {
            ptr[i] = QML_PTR_CAST(const uint8_t *, *payload) + QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES;
            len[i] = std::min<uint64_t>(QML_ENC_CHUNK_BYTES, n - QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES);
        }
        const qml_aead_ad_t ad = seg_ad(seg);
        r = qml_decrypt_chunks(dek, &ad, 0, ptr.data(), len.data(), chunks, out, SS(s)->enc_threads);
        qml_secret_cleanse(dek, sizeof dek);
    }
    free(*payload);
    *payload = nullptr;
    if (r != QML_OK)
    {
        free(out);
        return r;
    }
    *payload = out;
    *n_out = plain;
    return QML_OK;
}

//------------------------------------------------------------
//Func : f_seg_get
//the image and its row; the image must be a QKVF header and exactly the bytes it gives (a stored image is not
//trusted: callers read rows by the header)
//  in: s — store; key — segment; seg (out) — row; payload (out) — malloc'd QKVF image (NULL = row only)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INTEGRITY (payload CRC / MAC), QML_ERR_FORMAT (not a QKVF image of its size)
//------------------------------------------------------------
qml_status_t f_seg_get(qml_store_t * s, const qml_seg_key_t * key, qml_iskv_segment_t * seg, void ** payload)
{
    uint64_t n = 0;
    qml_status_t r = f_seg_get_image(s, key, seg, payload, &n);
    if (r != QML_OK || !payload)
        return r;
    const qml_qkvf_header_t * h = QML_PTR_CAST(const qml_qkvf_header_t *, *payload);
    if (n < sizeof *h || h->magic != QML_QKVF_MAGIC || h->payload_bytes != n - sizeof *h)
    {
        free(*payload);
        *payload = nullptr;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "segment %u: an image of %llu bytes that is not its QKVF header's",
                             key->seg_id, QML_CAST(unsigned long long, n));
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : f_seg_read
//  in: s — store; key — segment; seg (out) — row; sink, user — payload receiver
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INTEGRITY (CRC at the end), the sink's error
//------------------------------------------------------------
qml_status_t f_seg_read(qml_store_t * s, const qml_seg_key_t * key, qml_iskv_segment_t * seg, qml_seg_sink_fn sink, void * user)
{
    qml_status_t r;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = M(s)->ops->seg_get(M(s), key, seg);
    }
    if (r != QML_OK)
        return r;
    if (!seg->encrypted)
    {
        mac_check_t c;
        if ((r = mac_load(s, seg, &c)) != QML_OK)
            return r;
        if (!c.has)
            return B(s)->ops->get_stream(B(s), key, sink, user);
        mac_sink_t d;                                     // session MAC: chunks checked before they are handed on
        d.sink = sink;
        d.user = user;
        d.c = &c;
        d.total = seg->payload_bytes;
        r = B(s)->ops->get_stream(B(s), key, mac_sink, &d);
        if (r == QML_OK && d.got != d.total)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "segment: %llu of %llu bytes read",
                              QML_CAST(unsigned long long, d.got), QML_CAST(unsigned long long, d.total));
        if (r == QML_OK)
            SS(s)->mac_verified++;
        return r;
    }
    // encryption option: chunks decrypted in parallel batches, plaintext handed on in order
    dec_sink_t d;
    bool encrypted = false;
    r = key_of(s, key->owner_hash, d.dek, &encrypted);
    if (r == QML_OK && !encrypted)
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "encrypted segment of a session without a key");
    if (r != QML_OK)
        return r;
    mac_check_t c;                                        // format 2: the chunk layout from the block record
    if ((r = mac_load(s, seg, &c)) != QML_OK)
    {
        qml_secret_cleanse(d.dek, sizeof d.dek);
        return r;
    }
    d.sink = sink;
    d.user = user;
    d.ad = seg_ad(seg);
    d.plan = &c.plan;
    d.total = seg->payload_bytes;
    d.threads = SS(s)->enc_threads;
    const uint64_t chunks = c.plan.end.size();
    d.batch = QML_CAST(uint32_t, std::min<uint64_t>(d.batch, std::max<uint64_t>(chunks, 1)));
    if (!d.plain[0].reset(QML_CAST(size_t, d.batch) * QML_ENC_PLAIN_CHUNK) || (chunks > d.batch && !d.plain[1].reset(QML_CAST(size_t, d.batch) * QML_ENC_PLAIN_CHUNK)))
        return QML_ERR_NO_MEMORY;
    // the CRC of the stored chunks on the decrypting threads (the backend's own CRC pass is one thread over every byte)
    r = B(s)->ops->get_stream_crc ? B(s)->ops->get_stream_crc(B(s), key, dec_sink_crc, &d) : B(s)->ops->get_stream(B(s), key, dec_sink, &d);
    if (r == QML_OK && d.got != d.total)
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "encrypted segment: %llu of %llu bytes read",
                          QML_CAST(unsigned long long, d.got), QML_CAST(unsigned long long, d.total));
    qml_secret_cleanse(d.dek, sizeof d.dek);
    return r;
}

//------------------------------------------------------------
//Type : crc_adapt_t — a CRC sink called as a plain sink (encrypted segments: the AEAD tags check them)
//------------------------------------------------------------
struct crc_adapt_t
{
    qml_seg_sink_crc_fn sink;
    void *              user;
    uint32_t            state;
};

//------------------------------------------------------------
//Func : crc_adapt_sink
//  in: user — crc_adapt_t; data, bytes, offset — piece
// out: the sink's status
//------------------------------------------------------------
qml_status_t crc_adapt_sink(void * user, const void * data, uint64_t bytes, uint64_t offset)
{
    crc_adapt_t * a = QML_PTR_CAST(crc_adapt_t *, user);
    return a->sink(a->user, data, bytes, offset, nullptr);   // plaintext: no CRC to advance (the AEAD tags checked it)
}

//------------------------------------------------------------
//Func : f_seg_read_crc
//  in: s — store; key — segment; seg (out) — row; sink, user — payload receiver advancing the CRC
// out: as f_seg_read
//------------------------------------------------------------
qml_status_t f_seg_read_crc(qml_store_t * s, const qml_seg_key_t * key, qml_iskv_segment_t * seg, qml_seg_sink_crc_fn sink, void * user)
{
    qml_status_t r;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = M(s)->ops->seg_get(M(s), key, seg);
    }
    if (r != QML_OK)
        return r;
    if (!seg->encrypted)
    {
        mac_check_t c;
        if ((r = mac_load(s, seg, &c)) != QML_OK)
            return r;
        if (!c.has)
            return B(s)->ops->get_stream_crc(B(s), key, sink, user);
        mac_sink_t d;                                     // session MAC: chunks checked, then copied with the CRC
        d.sink_crc = sink;
        d.user = user;
        d.c = &c;
        d.total = seg->payload_bytes;
        r = B(s)->ops->get_stream_crc(B(s), key, mac_sink_crc, &d);
        if (r == QML_OK && d.got != d.total)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "segment: %llu of %llu bytes read",
                              QML_CAST(unsigned long long, d.got), QML_CAST(unsigned long long, d.total));
        if (r == QML_OK)
            SS(s)->mac_verified++;
        return r;
    }
    crc_adapt_t a = { sink, user, ~0u };
    return f_seg_read(s, key, seg, crc_adapt_sink, &a);
}

//------------------------------------------------------------
//Func : f_session_encrypt
//  in: s — store; id — session (new: before its first segment)
// out: QML_OK, QML_ERR_UNSUPPORTED (no keyring), QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_session_encrypt(qml_store_t * s, const qml_identity_t * id)
{
    store_t * f = SS(s);
    if (!f->kr)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "encryption option: no keyring (KEK) is set");
    qml_session_key_t key;
    std::vector<uint8_t, qml_secret_alloc<uint8_t>> dek(QML_DEK_BYTES);
    qml_status_t r = qml_keyring_new_key(f->kr, id->hash, &key, dek.data());
    if (r == QML_OK)
        r = write_tx(s, [&] {
            qml_status_t k = M(s)->ops->key_put(M(s), &key);
            return k == QML_OK ? M(s)->ops->session_set_encrypted(M(s), id->hash) : k;
        });
    if (r != QML_OK)
    {
        qml_secret_cleanse(dek.data(), dek.size());
        return r;
    }
    std::lock_guard<std::mutex> g(f->kmu);
    auto & slot = f->deks[id->hash];
    if (!slot.empty())
        qml_secret_cleanse(slot.data(), slot.size());
    slot = std::move(dek);
    return QML_OK;
}

//------------------------------------------------------------
//Func : f_seg_chain
//  in: s — store; owner_hash — session; out (out) — READY chain (segs malloc'd)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t f_seg_chain(qml_store_t * s, uint64_t owner_hash, qml_iskv_chain_t * out)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->seg_chain(M(s), owner_hash, out);
}

//------------------------------------------------------------
//Func : f_seg_mark_stale
//  in: s — store; owner_hash — session; epoch; from_pos — first changed position
// out: QML_OK, QML_ERR_BUSY
//------------------------------------------------------------
qml_status_t f_seg_mark_stale(qml_store_t * s, uint64_t owner_hash, int64_t epoch, int32_t from_pos)
{
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), owner_hash, epoch);
        return r == QML_OK ? M(s)->ops->seg_mark_stale(M(s), owner_hash, from_pos) : r;
    });
}

//------------------------------------------------------------
//Func : f_seg_del
//  in: s — store; key — segment; epoch — lock epoch of its session
// out: QML_OK, QML_ERR_BUSY
//------------------------------------------------------------
qml_status_t f_seg_del(qml_store_t * s, const qml_seg_key_t * key, int64_t epoch)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    qml_status_t r = tx(s, [&] {
        qml_status_t f = M(s)->ops->fence(M(s), key->owner_hash, epoch);
        return f == QML_OK ? M(s)->ops->seg_delete(M(s), key) : f;
    });
    if (r == QML_OK)
        B(s)->ops->del(B(s), key);
    return r;
}

//------------------------------------------------------------
//Func : key_less
//  in: a, b — segment keys
// out: unsigned (owner_hash, seg_id) order
//------------------------------------------------------------
bool key_less(const qml_seg_key_t & a, const qml_seg_key_t & b)
{
    return a.owner_hash != b.owner_hash ? a.owner_hash < b.owner_hash : a.seg_id < b.seg_id;
}

int64_t sweep_locked(qml_store_t * s);

//------------------------------------------------------------
//Func : f_sweep
//sweep grace: STALE rows and WRITING rows older than the grace period go with their
//payloads; then payloads with no live row (crashed writers, deleted rows); last, outside the store lock, the
//blob files that are mostly free space after that are rewritten smaller (blob compact)
//  in: s — store
// out: rows + payloads removed, or a negative qml_status_t
//------------------------------------------------------------
int64_t f_sweep(qml_store_t * s)
{
    const int64_t n = sweep_locked(s);
    if (n >= 0 && B(s)->ops->compact)
    {
        const int64_t freed = B(s)->ops->compact(B(s));
        if (freed > 0)
            s->compacted_bytes += QML_CAST(uint64_t, freed);
    }
    return n;
}

//------------------------------------------------------------
//Func : sweep_locked
//the sweep's row and payload removal, under the store lock
//  in: s — store
// out: rows + payloads removed, or a negative qml_status_t
//------------------------------------------------------------
int64_t sweep_locked(qml_store_t * s)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    qml_seg_key_t * dead = nullptr;
    size_t nd = 0;
    int64_t removed = 0;
    if (M(s)->ops->seg_list_dead(M(s), s->params.sweep_grace_ms, &dead, &nd) == QML_OK)
    {
        for (size_t i = 0; i < nd; i++)
            if (tx(s, [&] { return M(s)->ops->seg_delete(M(s), &dead[i]); }) == QML_OK)
            {
                B(s)->ops->del(B(s), &dead[i]);
                removed++;
            }
    }
    free(dead);
    qml_seg_key_t * live = nullptr;
    size_t nl = 0;
    qml_status_t r = M(s)->ops->seg_list_live(M(s), s->params.sweep_grace_ms, &live, &nl);
    if (r != QML_OK)
        return r;
    std::sort(live, live + nl, key_less);
    int64_t orphans = B(s)->ops->sweep(B(s), live, nl);
    free(live);
    return orphans < 0 ? orphans : removed + orphans;
}

//------------------------------------------------------------
//Func : f_tenant_get
//  in: s — store; tenant_id; out (out) — policy
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_tenant_get(qml_store_t * s, const char * tenant_id, qml_tenant_policy_t * out)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->tenant_get(M(s), tenant_id, out);
}

//------------------------------------------------------------
//Func : f_tenant_put
//  in: s — store; policy — row
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_tenant_put(qml_store_t * s, const qml_tenant_policy_t * policy)
{
    return write_tx(s, [&] { return M(s)->ops->tenant_put(M(s), policy); });
}

//------------------------------------------------------------
//Func : f_key_get
//  in: s — store; owner_hash — session; out (out) — key row
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_key_get(qml_store_t * s, uint64_t owner_hash, qml_session_key_t * out)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->key_get(M(s), owner_hash, out);
}

//------------------------------------------------------------
//Func : f_key_put
//  in: s — store; key — row
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_key_put(qml_store_t * s, const qml_session_key_t * key)
{
    return write_tx(s, [&] { return M(s)->ops->key_put(M(s), key); });
}

//------------------------------------------------------------
//Func : f_audit_append
//  in: s — store; rec — record (seq / prev_hash / hash filled)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_audit_append(qml_store_t * s, qml_audit_rec_t * rec)
{
    return write_tx(s, [&] { return M(s)->ops->audit_append(M(s), rec); });
}

//------------------------------------------------------------
//Func : f_audit_verify
//  in: s — store; out_n (out) — records checked
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t f_audit_verify(qml_store_t * s, int64_t * out_n)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->audit_verify(M(s), out_n);
}

//------------------------------------------------------------
//Func : f_control_post
//  in: s — store; cmd — command (cmd_id filled)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_control_post(qml_store_t * s, qml_control_cmd_t * cmd)
{
    return write_tx(s, [&] { return M(s)->ops->control_post(M(s), cmd); });
}

//------------------------------------------------------------
//Func : tx_relaxed
//a transaction whose commit does not wait for the disk: a question's claim and an answer's row. The turn itself is in the token
//log by a commit that waits, and that one takes the earlier commits of the log file with it
//  in: s — store (its mutex held); body
// out: as tx
//------------------------------------------------------------
qml_status_t tx_relaxed(qml_store_t * s, const std::function<qml_status_t()> & body)
{
    const bool change = s->params.sqlite.durable && M(s)->ops->sync_full;
    if (change)
        M(s)->ops->sync_full(M(s), 0);
    const qml_status_t r = tx(s, body);
    if (change && M(s)->ops->sync_full(M(s), 1) != QML_OK)
        qml_log(QML_LOG_WARN, "store", "synchronous commits not turned on again: %s", qml_last_error_detail());
    return r;
}

//------------------------------------------------------------
//Func : f_control_claim
//  in: s — store; pid — claimer (node from the store parameters); out (out) — command
// out: QML_OK, QML_EMPTY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_control_claim(qml_store_t * s, int32_t pid, qml_control_cmd_t * out)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    qml_status_t claimed = QML_EMPTY;
    qml_status_t r = tx(s, [&] {
        claimed = M(s)->ops->control_claim(M(s), s->params.node_id, pid, out);
        return claimed == QML_EMPTY ? QML_OK : claimed;
    });
    return r != QML_OK ? r : claimed;
}

//------------------------------------------------------------
//Func : f_control_finish
//  in: s — store; cmd_id; result — execution status
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_control_finish(qml_store_t * s, int64_t cmd_id, int32_t result)
{
    return write_tx(s, [&] { return M(s)->ops->control_finish(M(s), cmd_id, result); });
}

//------------------------------------------------------------
//Func : f_control_get
//  in: s — store; cmd_id; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_control_get(qml_store_t * s, int64_t cmd_id, qml_control_cmd_t * out)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->control_get(M(s), cmd_id, out);
}

//------------------------------------------------------------
//Func : f_session_ensure
//  in: s — store; id — session
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_session_ensure(qml_store_t * s, const qml_identity_t * id)
{
    return write_tx(s, [&] { return M(s)->ops->session_ensure(M(s), id); });
}

//------------------------------------------------------------
//Func : f_archive_read
//  in: s — store; id — session; out (out), out_n (out)
// out: QML_OK, QML_ERR_INTEGRITY, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t f_archive_read(qml_store_t * s, const qml_identity_t * id, qml_token_rec_t ** out, size_t * out_n)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t r = key_of(s, id->hash, dek, &encrypted);
    if (r != QML_OK)
        return r;
    if (!encrypted)
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        return M(s)->ops->archive_read(M(s), id->hash, out, out_n);
    }
    block_copy_t c;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = M(s)->ops->block_list(M(s), id->hash, 1, block_collect, &c);
    }
    std::vector<qml_token_rec_t> rows;
    if (r == QML_OK)
        r = blocks_open(dek, id->hash, 1, c, rows);
    qml_secret_cleanse(dek, sizeof dek);
    *out_n = 0;
    *out = r == QML_OK ? QML_PTR_CAST(qml_token_rec_t *, malloc(sizeof(qml_token_rec_t) * (rows.size() ? rows.size() : 1))) : nullptr;
    if (r == QML_OK && !*out)
        r = QML_ERR_NO_MEMORY;
    if (r == QML_OK)
    {
        if (!rows.empty())
            memcpy(*out, rows.data(), sizeof(qml_token_rec_t) * rows.size());
        *out_n = rows.size();
    }
    return r;
}

//------------------------------------------------------------
//Func : f_turn_rows
//rows of turns [lo, hi] of the log (kind 0) or the archive (kind 1); encrypted sessions: their blocks read and decrypted
//whole, then filtered (their blocks carry no turn range yet)
//  in: s; id; kind; lo, hi; out (out), out_n (out)
// out: QML_OK, QML_ERR_INTEGRITY, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t f_turn_rows(qml_store_t * s, const qml_identity_t * id, int kind, int64_t lo, int64_t hi, qml_token_rec_t ** out,
                         size_t * out_n)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t r = key_of(s, id->hash, dek, &encrypted);
    qml_secret_cleanse(dek, sizeof dek);
    if (r != QML_OK)
        return r;
    if (!encrypted)
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        return M(s)->ops->turn_rows(M(s), id->hash, kind, lo, hi, out, out_n);
    }
    qml_token_rec_t * all = nullptr;
    size_t n = 0;
    r = kind ? f_archive_read(s, id, &all, &n) : f_log_read(s, id, &all, &n);
    if (r != QML_OK)
        return r;
    size_t k = 0;
    for (size_t i = 0; i < n; i++)
        if (all[i].turn_no >= lo && all[i].turn_no <= hi)
            all[k++] = all[i];
    *out = all;
    *out_n = k;
    return QML_OK;
}

//------------------------------------------------------------
//Func : f_turn_near
//  in: s; id; kind; turn; dir; found (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_turn_near(qml_store_t * s, const qml_identity_t * id, int kind, int64_t turn, int dir, int64_t * found)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t r = key_of(s, id->hash, dek, &encrypted);
    qml_secret_cleanse(dek, sizeof dek);
    if (r != QML_OK)
        return r;
    if (!encrypted)
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        return M(s)->ops->turn_near(M(s), id->hash, kind, turn, dir, found);
    }
    qml_token_rec_t * all = nullptr;
    size_t n = 0;
    r = kind ? f_archive_read(s, id, &all, &n) : f_log_read(s, id, &all, &n);
    if (r != QML_OK)
        return r;
    r = QML_ERR_NOT_FOUND;
    for (size_t i = 0; i < n; i++)
    {
        const int64_t t = all[i].turn_no;
        if (dir > 0 ? t > turn && (r != QML_OK || t < *found) : t < turn && (r != QML_OK || t > *found))
        {
            *found = t;
            r = QML_OK;
        }
    }
    free(all);
    return r;
}

//------------------------------------------------------------
//Func : f_turn_span
//  in: s; id; kind; first (out); last (out)
// out: QML_OK, QML_ERR_NOT_FOUND (no rows)
//------------------------------------------------------------
qml_status_t f_turn_span(qml_store_t * s, const qml_identity_t * id, int kind, int64_t * first, int64_t * last)
{
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t r = key_of(s, id->hash, dek, &encrypted);
    qml_secret_cleanse(dek, sizeof dek);
    if (r != QML_OK)
        return r;
    if (!encrypted)
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        return M(s)->ops->turn_span(M(s), id->hash, kind, first, last);
    }
    qml_token_rec_t * all = nullptr;
    size_t n = 0;
    r = kind ? f_archive_read(s, id, &all, &n) : f_log_read(s, id, &all, &n);
    if (r == QML_OK && !n)
        r = QML_ERR_NOT_FOUND;
    if (r == QML_OK)
    {
        *first = all[0].turn_no;
        *last = all[n - 1].turn_no;
    }
    free(all);
    return r;
}

//------------------------------------------------------------
//Func : f_archive_append
//  in: s — store; id; epoch; recs, n
// out: QML_OK, QML_ERR_BUSY, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_archive_append(qml_store_t * s, const qml_identity_t * id, int64_t epoch, const qml_token_rec_t * recs,
                              size_t n)
{
    if (!n)
        return QML_OK;
    uint8_t dek[QML_DEK_BYTES];
    bool encrypted = false;
    qml_status_t r = key_of(s, id->hash, dek, &encrypted);
    if (r != QML_OK)
        return r;
    std::vector<uint8_t> body;
    if (encrypted)
    {
        r = block_seal(dek, id->hash, 1, recs[0].pos, recs, n, body, 4);
        qml_secret_cleanse(dek, sizeof dek);
        if (r != QML_OK)
            return r;
    }
    return write_tx(s, [&] {
        qml_status_t f = M(s)->ops->fence(M(s), id->hash, epoch);
        if (f != QML_OK)
            return f;
        return encrypted ? M(s)->ops->block_append(M(s), id, 1, recs[0].pos, QML_CAST(uint32_t, n), body.data(), body.size())
                         : M(s)->ops->archive_append(M(s), id->hash, recs, n);
    });
}

//------------------------------------------------------------
//Func : f_session_dek
//  in: s — store; owner_hash; dek (out); encrypted (out)
// out: QML_OK, keyring errors
//------------------------------------------------------------
qml_status_t f_session_dek(qml_store_t * s, uint64_t owner_hash, uint8_t dek[32], int * encrypted)
{
    bool enc = false;
    qml_status_t r = key_of(s, owner_hash, dek, &enc);
    *encrypted = enc ? 1 : 0;
    return r;
}

//------------------------------------------------------------
//Func : f_key_unwrap
//  in: s — store; key — row; dek (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (no keyring), keyring errors
//------------------------------------------------------------
qml_status_t f_key_unwrap(qml_store_t * s, const qml_session_key_t * key, uint8_t dek[32])
{
    if (!SS(s)->kr)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "no keyring (KEK) is set");
    return qml_keyring_unwrap(SS(s)->kr, key, dek);
}

//------------------------------------------------------------
//Func : f_key_rewrap
//  in: s — store; out_done, out_failed (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (no keyring), store errors
//------------------------------------------------------------
qml_status_t f_key_rewrap(qml_store_t * s, uint64_t * out_done, uint64_t * out_failed)
{
    *out_done = 0;
    *out_failed = 0;
    if (!SS(s)->kr)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "no keyring (KEK) is set");
    uint64_t * owners = nullptr;
    size_t n = 0;
    qml_status_t r;
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        r = M(s)->ops->key_owners(M(s), &owners, &n);
    }
    for (size_t i = 0; r == QML_OK && i < n; i++)
    {
        qml_session_key_t k;
        if (f_key_get(s, owners[i], &k) != QML_OK || k.revoked_at)
            continue;
        int changed = 0;
        if (qml_keyring_rewrap_key(SS(s)->kr, &k, &changed) != QML_OK)
        {
            (*out_failed)++;
            continue;
        }
        if (!changed)
            continue;
        if (f_key_put(s, &k) == QML_OK)
            (*out_done)++;
        else
            (*out_failed)++;
    }
    free(owners);
    return r;
}

//------------------------------------------------------------
//Func : f_wait_control
//  in: s — store; timeout_ms — limit
// out: QML_OK (woken), QML_TIMEOUT
//------------------------------------------------------------
qml_status_t f_wait_control(qml_store_t * s, int32_t timeout_ms)
{
    return M(s)->ops->wait_control(M(s), timeout_ms);       // no mutex: the poll does not touch the connection
}

//------------------------------------------------------------
//Func : f_stats
//  in: s — store; out (out) — counters
// out: none
//------------------------------------------------------------
void f_stats(qml_store_t * s, qml_store_stats_t * out)
{
    memset(out, 0, sizeof *out);
    {
        std::lock_guard<std::mutex> g(SS(s)->mu);
        M(s)->ops->stats(M(s), out);
    }
    B(s)->ops->wa_counters(B(s), &out->blob_written, &out->blob_skipped);
    out->evicted_segments = s->evicted_segments;
    out->log_only_fallbacks = s->log_only_fallbacks;
    out->compacted_bytes = s->compacted_bytes;
    out->pruned_segments = s->pruned_segments;
    out->mac_verified = SS(s)->mac_verified.load();
    out->mac_absent = SS(s)->mac_absent.load();
    store_t * f = SS(s);
    std::lock_guard<std::mutex> g(f->amu);
    out->anchor_state = f->astate;
    out->anchor_audit_back = f->aaudit_back;
    out->anchor_rolled_back = f->arolled;
    out->anchor_missing = f->amissing;
    out->anchor_refused = f->arefused.load();
}

//------------------------------------------------------------
//Func : f_rig_put
//fenced RIG row of a turn pair
//  in: s — store; id — session; epoch; turn_no, created_us; text, lex; vec, dim
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_put(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int64_t turn_no, int64_t created_us,
                          const char * text, const char * lex, const float * vec, uint32_t dim)
{
    const uint64_t scope = qml_identity_scope_hash(id);
    static const bool trace = qml_env_flag(QML_ENV_RIG_TRACE, 0) != 0;
    const auto t0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t1 = t0, t2 = t0;
    const qml_status_t st = write_tx(s, [&] {
        t1 = std::chrono::steady_clock::now();
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        r = r == QML_OK ? M(s)->ops->rig_put(M(s), scope, id->hash, turn_no, created_us, text, lex, vec, dim) : r;
        t2 = std::chrono::steady_clock::now();
        return r;
    });
    if (trace)
    {
        auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        fprintf(stderr, "[rig] put: wait %.2f ms, write %.2f ms, commit %.2f ms\n", ms(t0, t1), ms(t1, t2), ms(t2, std::chrono::steady_clock::now()));
    }
    return st;
}

//------------------------------------------------------------
//Func : f_images
//  in: s — store; owner_hash; max; turn_no, row0, n_rows, nx, ny, attach_ids, n (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_images(qml_store_t * s, uint64_t owner_hash, int max, int64_t * turn_no, int64_t * row0, uint32_t * n_rows, uint32_t * nx,
                      uint32_t * ny, char ** attach_ids, int * n)
{
    *n = 0;
    if (!M(s)->ops->images)
        return QML_ERR_UNSUPPORTED;
    return M(s)->ops->images(M(s), owner_hash, max, turn_no, row0, n_rows, nx, ny, attach_ids, n);
}

//------------------------------------------------------------
//Func : f_image_put
//fenced image of a turn
//  in: s — store; id — session; epoch; turn_no, row0, n_rows, nx, ny, attach_id
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_image_put(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int64_t turn_no, int64_t row0, uint32_t n_rows, uint32_t nx,
                         uint32_t ny, const char * attach_id)
{
    if (!M(s)->ops->image_put)
        return QML_ERR_UNSUPPORTED;
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        return r == QML_OK ? M(s)->ops->image_put(M(s), id->hash, turn_no, row0, n_rows, nx, ny, attach_id) : r;
    });
}

//------------------------------------------------------------
//Func : f_rig_vec_put
//the vector of a RIG row put without one (not fenced: it follows from the row's text alone)
//  in: s — store; mem_id; vec, dim
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_vec_put(qml_store_t * s, int64_t mem_id, const float * vec, uint32_t dim)
{
    if (!vec || !dim)
        return QML_ERR_INVALID_ARG;
    if (!M(s)->ops->rig_vec_put)
        return QML_ERR_UNSUPPORTED;
    return write_tx(s, [&] { return M(s)->ops->rig_vec_put(M(s), mem_id, vec, dim); });
}

//------------------------------------------------------------
//Func : f_rig_segment_put
//fenced segment start of a turn
//  in: s — store; id — session; epoch; label, value; turn_no, created_us
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_segment_put(qml_store_t * s, const qml_identity_t * id, int64_t epoch, const char * label, const char * value,
                               int64_t turn_no, int64_t created_us)
{
    if (!M(s)->ops->rig_segment_put)
        return QML_ERR_UNSUPPORTED;
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        return r == QML_OK ? M(s)->ops->rig_segment_put(M(s), id->hash, label, value, turn_no, created_us) : r;
    });
}

//------------------------------------------------------------
//Func : f_rig_scan
//  in: s — store; scope_hash; dim; after_id — 0 = all; rows (out), vecs (out), out_n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_scan(qml_store_t * s, uint64_t scope_hash, uint32_t dim, int64_t after_id, qml_rig_row_t ** rows,
                           float ** vecs, size_t * out_n)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->rig_scan(M(s), scope_hash, dim, after_id, rows, vecs, out_n);
}

//------------------------------------------------------------
//Func : f_rig_count
//  in: s — store; scope_hash; dim; out_n (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_count(qml_store_t * s, uint64_t scope_hash, uint32_t dim, int64_t * out_n)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->rig_count(M(s), scope_hash, dim, out_n);
}

//------------------------------------------------------------
//Func : f_conv_put
//fenced: the session's current message hash
//  in: s — store; id — session; epoch; conv_key
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_conv_put(qml_store_t * s, const qml_identity_t * id, int64_t epoch, uint64_t conv_key)
{
    return write_tx(s, [&] {
        qml_status_t r = M(s)->ops->fence(M(s), id->hash, epoch);
        return r == QML_OK ? M(s)->ops->conv_put(M(s), id, conv_key) : r;
    });
}

//------------------------------------------------------------
//Func : f_conv_find
//  in: s — store; scope_hash; conv_key; session_id (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_conv_find(qml_store_t * s, uint64_t scope_hash, uint64_t conv_key, char session_id[QML_SESSION_ID_MAX])
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->conv_find(M(s), scope_hash, conv_key, session_id);
}

//------------------------------------------------------------
//Func : f_rig_lex
//  in: s — store; scope_hash; fts_query; k; out_ids (out), out_n (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_lex(qml_store_t * s, uint64_t scope_hash, const char * fts_query, int k, int64_t * out_ids,
                          int * out_n)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->rig_lex(M(s), scope_hash, fts_query, k, out_ids, out_n);
}

//------------------------------------------------------------
//Func : f_rig_lex_in
//the word search of one session (owner_hash; 0 = the whole scope, as f_rig_lex)
//  in: s — store; scope_hash; owner_hash; fts_query; k; out_ids (out), out_n (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_lex_in(qml_store_t * s, uint64_t scope_hash, uint64_t owner_hash, const char * fts_query, int k,
                          int64_t * out_ids, int * out_n)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->rig_lex_in(M(s), scope_hash, owner_hash, fts_query, k, out_ids, out_n);
}

//------------------------------------------------------------
//Func : f_rig_text
//  in: s — store; mem_id; out (out) — malloc'd
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t f_rig_text(qml_store_t * s, int64_t mem_id, char ** out)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->rig_text(M(s), mem_id, out);
}

//------------------------------------------------------------
//Func : f_rig_texts
//  in: s — store; scope_hash; after_id — 0 = all; ids (out), texts (out), out_n (out) — malloc'd
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t f_rig_texts(qml_store_t * s, uint64_t scope_hash, int64_t after_id, int64_t ** ids, char ** texts, size_t * out_n)
{
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->rig_texts(M(s), scope_hash, after_id, ids, texts, out_n);
}

//------------------------------------------------------------
//Facade operations that change a session's state record it in the state anchor afterwards
//------------------------------------------------------------
qml_status_t a_session_alloc(qml_store_t * s, const char * t, const char * u, const char * a, qml_identity_t * out)
{
    qml_status_t r = f_session_alloc(s, t, u, a, out);
    if (r == QML_OK)
        anchor_note(s, out->hash, false);
    return r;
}

//------------------------------------------------------------
//Func : a_session_put
//  in, out: as f_session_put
//------------------------------------------------------------
qml_status_t a_session_put(qml_store_t * s, const qml_session_meta_t * meta, int64_t epoch)
{
    qml_status_t r = f_session_put(s, meta, epoch);
    if (r == QML_OK)
        anchor_note(s, meta->id.hash, false);
    return r;
}

//------------------------------------------------------------
//Func : a_session_del
//  in, out: as f_session_del
//------------------------------------------------------------
qml_status_t a_session_del(qml_store_t * s, const qml_identity_t * id, int64_t epoch)
{
    qml_status_t r = f_session_del(s, id, epoch);
    if (r == QML_OK)
        anchor_note(s, id->hash, true);
    return r;
}

//------------------------------------------------------------
//Func : a_session_lock
//as f_session_lock, then the anchor check (a session older than its anchor is refused)
//  in, out: as f_session_lock; QML_ERR_INTEGRITY (rolled back)
//------------------------------------------------------------
qml_status_t a_session_lock(qml_store_t * s, const qml_identity_t * id, uint64_t node_id, int32_t pid, int64_t * out_epoch)
{
    qml_status_t r = f_session_lock(s, id, node_id, pid, out_epoch);
    return r == QML_OK ? anchor_check(s, id, *out_epoch) : r;
}

//------------------------------------------------------------
//Func : a_log_append
//  in, out: as f_log_append
//------------------------------------------------------------
qml_status_t a_log_append(qml_store_t * s, const qml_identity_t * id, int64_t epoch, const qml_token_rec_t * recs, size_t n)
{
    qml_status_t r = f_log_append(s, id, epoch, recs, n);
    store_t * f = SS(s);
    if (r != QML_OK || !n || !f->aon)
        return r;
    {
        // the hot path: an append does not change the version, and the rows give the token count (no row read
        // competing with the group commit)
        std::lock_guard<std::mutex> g(f->amu);
        auto it = f->amap.find(id->hash);
        if (it != f->amap.end() && !(it->second.flags & 1))
        {
            it->second.n_tokens = std::max<int64_t>(it->second.n_tokens, QML_CAST(int64_t, recs[n - 1].pos) + 1);
            it->second.stamp_us = wall_us();
            f->adirty = true;
            return r;
        }
    }
    anchor_note(s, id->hash, false);
    return r;
}

//------------------------------------------------------------
//Func : prune_stale
//prune_stale: the session's superseded segments (STALE) go now with their payloads. A session that keeps cutting
//(TAWT) writes a new CHECKPOINT every few turns; left for the sweep (every 5 minutes) the old ones grew its file by
//its whole KV each time (web UI run: 25 GB for one session over 1,000 turns). Only the owner writes a
//session's segments and its restores do not overlap its captures, so nothing reads them; a reader that did would
//find the row gone and compute the KV instead. Other sessions' rows stay for the sweep
//  in: s — store; owner — session
// out: none
//------------------------------------------------------------
void prune_stale(qml_store_t * s, uint64_t owner)
{
    if (!s->params.prune_stale)
        return;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    qml_seg_key_t * dead = nullptr;
    size_t nd = 0;
    if (M(s)->ops->seg_list_dead(M(s), s->params.sweep_grace_ms, &dead, &nd) != QML_OK)
        return;
    for (size_t i = 0; i < nd; i++)
        if (dead[i].owner_hash == owner && tx(s, [&] { return M(s)->ops->seg_delete(M(s), &dead[i]); }) == QML_OK)
        {
            B(s)->ops->del(B(s), &dead[i]);
            s->pruned_segments++;
        }
    free(dead);
}

//------------------------------------------------------------
//Func : a_log_trim
//  in, out: as f_log_trim
//------------------------------------------------------------
qml_status_t a_log_trim(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int32_t keep_from_pos, const char * text)
{
    qml_status_t r = f_log_trim(s, id, epoch, keep_from_pos, text);
    if (r == QML_OK)
    {
        anchor_note(s, id->hash, false);
        prune_stale(s, id->hash);
    }
    return r;
}

//------------------------------------------------------------
//Func : a_seg_put
//  in, out: as f_seg_put
//------------------------------------------------------------
qml_status_t a_seg_put(qml_store_t * s, int64_t epoch, qml_iskv_segment_t * seg, const void * payload)
{
    qml_status_t r = f_seg_put(s, epoch, seg, payload);
    if (r == QML_OK)
    {
        anchor_note(s, seg->key.owner_hash, false);
        if (seg->kind == QML_SEG_CHECKPOINT)
            prune_stale(s, seg->key.owner_hash);              // the segments it covers became STALE
    }
    return r;
}

//------------------------------------------------------------
//Func : a_seg_mark_stale
//  in, out: as f_seg_mark_stale
//------------------------------------------------------------
qml_status_t a_seg_mark_stale(qml_store_t * s, uint64_t owner_hash, int64_t epoch, int32_t from_pos)
{
    qml_status_t r = f_seg_mark_stale(s, owner_hash, epoch, from_pos);
    if (r == QML_OK)
    {
        anchor_note(s, owner_hash, false);
        prune_stale(s, owner_hash);
    }
    return r;
}

//------------------------------------------------------------
//Func : a_session_ensure
//  in, out: as f_session_ensure
//------------------------------------------------------------
qml_status_t a_session_ensure(qml_store_t * s, const qml_identity_t * id)
{
    qml_status_t r = f_session_ensure(s, id);
    if (r == QML_OK)
        anchor_note(s, id->hash, false);
    return r;
}

//------------------------------------------------------------
//Func : a_log_rewind
//  in, out: as f_log_rewind
//------------------------------------------------------------
qml_status_t a_log_rewind(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int32_t from_pos)
{
    qml_status_t r = f_log_rewind(s, id, epoch, from_pos);
    if (r == QML_OK)
    {
        anchor_note(s, id->hash, false);
        prune_stale(s, id->hash);
    }
    return r;
}

//------------------------------------------------------------
//Func : a_log_forget
//  in, out: as f_log_forget
//------------------------------------------------------------
qml_status_t a_log_forget(qml_store_t * s, const qml_identity_t * id, int64_t epoch, const int64_t * turns, size_t n,
                          qml_forget_text_fn text_fn, void * user, int32_t * out_from_pos)
{
    qml_status_t r = f_log_forget(s, id, epoch, turns, n, text_fn, user, out_from_pos);
    if (r == QML_OK)
    {
        anchor_note(s, id->hash, false);
        prune_stale(s, id->hash);
    }
    return r;
}

//------------------------------------------------------------
//Func : seal_hex
//  in: b, n — bytes
// out: lower-case hex text
//------------------------------------------------------------
std::string seal_hex(const uint8_t * b, size_t n)
{
    static const char k_digits[] = "0123456789abcdef";
    std::string o(n * 2, '0');
    for (size_t i = 0; i < n; i++)
    {
        o[2 * i] = k_digits[b[i] >> 4];
        o[2 * i + 1] = k_digits[b[i] & 15];
    }
    return o;
}

//------------------------------------------------------------
//Func : seal_unhex
//  in: t — hex text; out (out) — its bytes
// out: false when t is not hex of whole bytes
//------------------------------------------------------------
bool seal_unhex(const std::string & t, std::vector<uint8_t> * out)
{
    if (t.size() % 2)
        return false;
    auto dig = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
    out->assign(t.size() / 2, 0);
    for (size_t i = 0; i < out->size(); i++)
    {
        const int hi = dig(t[2 * i]), lo = dig(t[2 * i + 1]);
        if (hi < 0 || lo < 0)
            return false;
        (*out)[i] = QML_CAST(uint8_t, hi * 16 + lo);
    }
    return true;
}

//------------------------------------------------------------
//Func : f_seal
//a small secret sealed by a key derived from the current KEK and the purpose (HKDF salt "qml-seal-v1:" purpose)
//  in: s — store; purpose; plain (at most QML_ENC_PLAIN_CHUNK bytes); out (out) — "v1:<kek id hex>:<chunk hex>", malloc'd
// out: QML_OK, QML_ERR_UNSUPPORTED (no keyring), QML_ERR_INVALID_ARG (too long), keyring errors
//------------------------------------------------------------
qml_status_t f_seal(qml_store_t * s, const char * purpose, const char * plain, char ** out)
{
    *out = nullptr;
    store_t * f = SS(s);
    const size_t n = strlen(plain);
    if (n > QML_ENC_PLAIN_CHUNK)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INVALID_ARG), "seal: the secret is too long");
    uint8_t key[32], kid[16];
    {
        std::lock_guard<std::mutex> g(f->kmu);
        if (!f->kr)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "no keyring (KEK) is set");
        const qml_status_t r = qml_keyring_derive(f->kr, (std::string("qml-seal-v1:") + purpose).c_str(), nullptr, key, kid);
        if (r != QML_OK)
            return r;
    }
    qml_aead_ad_t ad;
    memset(&ad, 0, sizeof ad);
    std::vector<uint8_t> enc(qml_enc_size(n));
    const qml_status_t r = qml_encrypt_payload(key, &ad, plain, n, enc.data(), enc.size(), 1);
    OPENSSL_cleanse(key, sizeof key);
    if (r != QML_OK)
        return r;
    const std::string t = "v1:" + seal_hex(kid, sizeof kid) + ":" + seal_hex(enc.data(), enc.size());
    *out = strdup(t.c_str());
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : f_unseal
//  in: s — store; purpose — as sealed; sealed — f_seal's text; out (out) — the secret, malloc'd
// out: QML_OK, QML_ERR_UNSUPPORTED (no keyring), QML_ERR_INTEGRITY (another purpose, an altered text, a KEK not kept)
//------------------------------------------------------------
qml_status_t f_unseal(qml_store_t * s, const char * purpose, const char * sealed, char ** out)
{
    *out = nullptr;
    store_t * f = SS(s);
    const std::string t = sealed ? sealed : "";
    const size_t c = t.find(':', 3);
    std::vector<uint8_t> kid, enc;
    if (t.compare(0, 3, "v1:") != 0 || c == std::string::npos || !seal_unhex(t.substr(3, c - 3), &kid) || kid.size() != 16 ||
        !seal_unhex(t.substr(c + 1), &enc) || enc.size() < QML_ENC_OVERHEAD || enc.size() > QML_ENC_CHUNK_BYTES)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "unseal: not a sealed text");
    uint8_t key[32];
    {
        std::lock_guard<std::mutex> g(f->kmu);
        if (!f->kr)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "no keyring (KEK) is set");
        const qml_status_t r = qml_keyring_derive(f->kr, (std::string("qml-seal-v1:") + purpose).c_str(), kid.data(), key, nullptr);
        if (r != QML_OK)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "unseal: its KEK is not available");
    }
    qml_aead_ad_t ad;
    memset(&ad, 0, sizeof ad);
    std::string plain(enc.size() - QML_ENC_OVERHEAD, '\0');
    const qml_status_t r = qml_decrypt_chunk(key, &ad, enc.data(), enc.size(), plain.empty() ? nullptr : &plain[0], plain.size());
    OPENSSL_cleanse(key, sizeof key);
    if (r != QML_OK)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "unseal: the text does not open for this purpose");
    *out = strdup(plain.c_str());
    OPENSSL_cleanse(&plain[0], plain.size());
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : f_request_claim
//  in: s — store; pid — claimer; max; rows, text, n (out) — the questions, their texts malloc'd
// out: QML_OK, QML_EMPTY (none), QML_ERR_IO, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_request_claim(qml_store_t * s, int32_t pid, size_t max, qml_request_row_t * rows, char ** text, size_t * n)
{
    *n = 0;
    if (!M(s)->ops->request_claim)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    if (M(s)->ops->request_pending(M(s), s->params.node_id, pid) != QML_OK)
        return QML_EMPTY;                                   // no write transaction for a look that finds nothing
    const qml_status_t r = tx_relaxed(s, [&] { return M(s)->ops->request_claim(M(s), s->params.node_id, pid, max, rows, text, n); });
    if (r != QML_OK)
    {
        for (size_t k = 0; k < *n; k++)
            free(text[k]);
        *n = 0;
        return r;
    }
    return *n ? QML_OK : QML_EMPTY;
}

//------------------------------------------------------------
//Func : f_request_put
//  in: s — store; rows, reply, error — n answers (error "" when none)
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_request_put(qml_store_t * s, const qml_request_row_t * const * rows, const char * const * reply, const char * const * error, size_t n)
{
    if (!M(s)->ops->request_put)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return tx_relaxed(s, [&] {
        qml_status_t r = QML_OK;
        for (size_t k = 0; k < n && r == QML_OK; k++)
            r = M(s)->ops->request_put(M(s), rows[k], reply[k], error[k]);
        return r;
    });
}

//------------------------------------------------------------
//Func : f_request_wanted
//  in: s — store; cmd_id — a claimed question
// out: QML_OK, QML_ERR_NOT_FOUND (its row was removed), QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_request_wanted(qml_store_t * s, int64_t cmd_id)
{
    if (!M(s)->ops->request_wanted)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return M(s)->ops->request_wanted(M(s), cmd_id);
}

//------------------------------------------------------------
//Func : f_request_recover
//  in: s — store; pid — this process; first — 1 = its own claims are of an earlier process with the same number
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_request_recover(qml_store_t * s, int32_t pid, int first)
{
    if (!M(s)->ops->request_recover)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return tx(s, [&] { return M(s)->ops->request_recover(M(s), pid, first); });
}

//------------------------------------------------------------
//Func : f_request_parts
//  in: s — store; cmd_id, seq, text — n pieces of running answers
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_request_parts(qml_store_t * s, const int64_t * cmd_id, const int64_t * seq, const char * const * text, size_t n)
{
    if (!M(s)->ops->request_part)
        return QML_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> g(SS(s)->mu);
    return tx_relaxed(s, [&] {
        qml_status_t r = QML_OK;
        for (size_t k = 0; k < n && r == QML_OK; k++)
            r = M(s)->ops->request_part(M(s), cmd_id[k], seq[k], text[k]);
        return r;
    });
}

//------------------------------------------------------------
//Func : f_request_wait
//  in: s — store; timeout_ms — limit
// out: QML_OK (woken), QML_TIMEOUT, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t f_request_wait(qml_store_t * s, int32_t timeout_ms)
{
    return M(s)->ops->request_wait ? M(s)->ops->request_wait(M(s), timeout_ms) : QML_ERR_UNSUPPORTED;   // no mutex: as f_wait_control
}

const qml_store_ops_t k_store_ops = {
    a_session_alloc, f_session_get, a_session_put, a_session_del, a_session_lock, f_session_renew, f_session_unlock,
    f_session_set_date,
    a_log_append, f_log_read, a_log_trim, f_archive_search, a_seg_put, f_seg_get, f_seg_read, f_seg_chain, a_seg_mark_stale,
    f_seg_del, f_sweep, f_tenant_get, f_tenant_put, f_key_get, f_key_put, f_audit_append, f_audit_verify,
    f_control_post, f_control_claim, f_control_finish, f_wait_control, f_stats,
    f_rig_put, f_rig_scan, f_rig_count, f_rig_lex, f_rig_text, f_conv_put, f_conv_find,
    f_session_encrypt, f_control_get, a_session_ensure, f_archive_read, f_archive_append, f_session_dek, f_key_unwrap,
    f_session_list, f_session_title, f_tenant_doc_get, f_tenant_doc_put, f_tenant_usage, f_rig_row, a_log_rewind,
    f_seg_read_crc, a_log_forget, f_turn_span, f_turn_rows, f_turn_near, f_rig_lex_in, f_session_set_vocab,
    f_rig_time_rows,
    f_rig_segments,
    f_rig_segment_put,
    f_images,
    f_image_put,
    f_rig_vec_put,
    f_key_rewrap,
    f_seal,
    f_unseal,
    f_request_claim,
    f_request_put,
    f_request_wanted,
    f_request_recover,
    f_request_parts,
    f_request_wait,
    f_rig_texts,
};
} // namespace

//------------------------------------------------------------
//Func : qml_store_params_default
//fills LOCAL profile defaults (SQLite + LMDB under dir)
//  in: p (out) — parameters
//  in: dir — store directory (local disk: SQLite and LMDB must not live on NFS)
// out: none
//------------------------------------------------------------
extern "C" void qml_store_params_default(qml_store_params_t * p, const char * dir)
{
    memset(p, 0, sizeof *p);
    p->profile = QML_STORE_LOCAL;
    p->meta_kind = QML_META_SQLITE;
    p->blob_kind = QML_BLOB_LMDB;
    p->lease_ms = 30000;
    p->sweep_grace_ms = 600000;
    p->group_commit = 1;                       // concurrent writers share one fsync
    p->prune_stale = 1;
    char host[256] = "";
    gethostname(host, sizeof host - 1);
    p->node_id = qml_fnv1a64(QML_FNV1A64_INIT, host, strlen(host));
    p->sqlite.busy_ms = 30000;
    p->sqlite.wal = 1;
    p->sqlite.durable = 1;
    snprintf(p->sqlite.path, sizeof p->sqlite.path, "%s/qml.db", dir);
    p->lmdb.map_bytes = 64ull << 30;
    snprintf(p->lmdb.path, sizeof p->lmdb.path, "%s/blob", dir);
    // QML_STORE_PG=SOCKET_DIR:DATABASE: meta in PostgreSQL (profile PG_IPC), payload in LMDB under dir as before. The
    // meta of a store directory lives in its own schema (qml_ + hash of dir), as the SQLite file lives in the directory:
    // processes sharing a store share its schema, other stores in the same database never mix
    if (const char * pg = qml_env_get(QML_ENV_STORE_PG))
    {
        const char * c = strchr(pg, ':');
        if (c && c > pg && c[1])
        {
            p->profile = QML_STORE_PG_IPC;
            p->meta_kind = QML_META_POSTGRES;
            snprintf(p->pg.host, sizeof p->pg.host, "%.*s", QML_CAST(int, c - pg), pg);
            snprintf(p->pg.dbname, sizeof p->pg.dbname, "%s", c + 1);
            snprintf(p->pg.schema, sizeof p->pg.schema, "qml_%016llx", QML_CAST(unsigned long long, qml_fnv1a64(QML_FNV1A64_INIT, dir, strlen(dir))));
        }
    }
}

// Store kinds: each kind is its own library (libqml_store_sqlite.so, libqml_store_lmdb.so,
// libqml_store_pg.so) with its create / free functions. A binary that links a kind's objects (the tests) calls them
// directly: the references are weak and so NULL in libqml_store.so, which loads the kind's library from its own folder
// (else the loader's search path) the first time a store opens with that kind. Kind libraries stay loaded.
#pragma weak qml_sqlite_meta_create
#pragma weak qml_sqlite_meta_free
#pragma weak qml_pg_meta_create
#pragma weak qml_pg_meta_free
#pragma weak qml_lmdb_blob_create

typedef qml_status_t (*meta_create_fn)(qml_meta_backend_t **);
typedef void (*meta_free_fn)(qml_meta_backend_t *);
typedef qml_status_t (*blob_create_fn)(qml_blob_backend_t **);

//------------------------------------------------------------
//Func : kind_open
//loads a kind library once: from the folder of libqml_store.so, else by name through the loader's search path
//  in: lib — file name (libqml_store_sqlite.so); err (out) — dlerror text when it fails
// out: handle, NULL when the library cannot be loaded
//------------------------------------------------------------
static void * kind_open(const char * lib, std::string * err)
{
    static std::mutex mu;
    static std::unordered_map<std::string, void *> open;
    std::lock_guard<std::mutex> g(mu);
    auto it = open.find(lib);
    if (it != open.end())
        return it->second;
    void * h = nullptr;
    Dl_info info;
    if (dladdr(QML_PTR_CAST(void *, &kind_open), &info) && info.dli_fname)
    {
        std::string dir = info.dli_fname;
        size_t slash = dir.rfind('/');
        if (slash != std::string::npos)
            h = dlopen((dir.substr(0, slash + 1) + lib).c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!h)
        h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h)
    {
        const char * e = dlerror();
        *err = e ? e : lib;
        return nullptr;
    }
    open[lib] = h;
    return h;
}

//------------------------------------------------------------
//Func : kind_fn
//one function of a kind: the linked one when the binary has it, else the one of the kind library
//  in: linked — weak reference; lib — kind library; name — function name; out (out) — function
// out: QML_OK, QML_ERR_UNSUPPORTED (library or function missing)
//------------------------------------------------------------
static qml_status_t kind_fn(void * linked, const char * lib, const char * name, void ** out)
{
    *out = linked;
    if (linked)
        return QML_OK;
    std::string err;
    void * h = kind_open(lib, &err);
    if (h)
        *out = dlsym(h, name);
    if (!*out)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "store kind %s: %s", lib,
                             h ? "create function missing" : err.c_str());
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_store_open
//opens the backends selected by p->profile, creates or migrates the schema
//  in: p — parameters
//  in: out (out) — store handle
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED (PostgreSQL backends not built in phase 1)
//------------------------------------------------------------
extern "C" qml_status_t qml_store_open(const qml_store_params_t * p, qml_store_t ** out)
{
    *out = nullptr;
    // LOCAL: SQLite + LMDB; PG_IPC: PostgreSQL meta (Unix socket) + LMDB; PG_TCP not yet
    if (p->profile != QML_STORE_LOCAL && p->profile != QML_STORE_PG_IPC)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "store profile %u not built (LOCAL, PG_IPC)",
                             p->profile);
    store_t * s = new store_t;
    memset(&s->pub, 0, sizeof s->pub);
    s->pub.ops = &k_store_ops;
    s->pub.params = *p;
    if (!s->pub.params.lease_ms)
        s->pub.params.lease_ms = 30000;
    if (!s->pub.params.sweep_grace_ms)
        s->pub.params.sweep_grace_ms = 600000;
    const bool pg = p->profile == QML_STORE_PG_IPC;
    void * meta_create = nullptr;
    void * blob_create = nullptr;
    qml_status_t r = pg ? kind_fn(QML_PTR_CAST(void *, &qml_pg_meta_create), "libqml_store_pg.so", "qml_pg_meta_create", &meta_create)
                        : kind_fn(QML_PTR_CAST(void *, &qml_sqlite_meta_create), "libqml_store_sqlite.so", "qml_sqlite_meta_create", &meta_create);
    if (r == QML_OK)
        r = (QML_PTR_CAST(meta_create_fn, meta_create))(&s->pub.meta);
    if (r == QML_OK)
        r = s->pub.meta->ops->open(s->pub.meta, p);
    if (r == QML_OK)
        r = kind_fn(QML_PTR_CAST(void *, &qml_lmdb_blob_create), "libqml_store_lmdb.so", "qml_lmdb_blob_create", &blob_create);
    if (r == QML_OK)
        r = (QML_PTR_CAST(blob_create_fn, blob_create))(&s->pub.blob);
    if (r == QML_OK)
        r = s->pub.blob->ops->open(s->pub.blob, p);
    if (r != QML_OK)
    {
        qml_store_close(&s->pub);
        return r;
    }
    *out = &s->pub;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_store_set_keyring
//  in: s — store; k — keyring (not owned, NULL = none)
// out: none
//------------------------------------------------------------
extern "C" void qml_store_set_keyring(qml_store_t * s, struct qml_keyring * k)
{
    store_t * f = SS(s);
    std::lock_guard<std::mutex> g(f->kmu);
    f->kr = k;
    // session MAC key of the current KEK (segments of sessions without the encryption option)
    f->mac_on = k && qml_keyring_mac_key(k, nullptr, f->mac_key, f->mac_kek_id) == QML_OK;
    if (!f->mac_on)
        qml_secret_cleanse(f->mac_key, sizeof f->mac_key);
    for (auto & kv : f->deks)                           // decisions made without a keyring are redone
        if (!kv.second.empty())
            qml_secret_cleanse(kv.second.data(), kv.second.size());
    f->deks.clear();
}

namespace
{
//------------------------------------------------------------
//Func : anchor_stop
//stops the anchor writer and writes the anchor a last time
//  in: s — store
// out: none
//------------------------------------------------------------
void anchor_stop(qml_store_t * s)
{
    store_t * f = SS(s);
    {
        std::lock_guard<std::mutex> g(f->amu);
        if (!f->aon)
            return;
        f->astop = true;
    }
    f->acv.notify_all();
    if (f->aflush.joinable())
        f->aflush.join();
    anchor_flush(s);
    std::lock_guard<std::mutex> g(f->amu);
    f->aon = false;
    qml_secret_cleanse(f->akey, sizeof f->akey);
}
} // namespace

//------------------------------------------------------------
//Func : qml_store_set_anchor
//  in: s — store (keyring set); path — anchor file, NULL / "" = off
// out: QML_OK, QML_ERR_UNSUPPORTED (no keyring), QML_ERR_IO
//------------------------------------------------------------
extern "C" qml_status_t qml_store_set_anchor(qml_store_t * s, const char * path)
{
    store_t * f = SS(s);
    anchor_stop(s);
    if (!path || !*path)
        return QML_OK;
    {
        std::lock_guard<std::mutex> g(f->kmu);
        if (!f->kr)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "state anchor: no keyring (KEK)");
        qml_status_t r = qml_keyring_derive(f->kr, "qml-state-anchor-v1", nullptr, f->akey, f->akek_id);
        if (r != QML_OK)
            return r;
    }
    f->apath = path;
    anchor_file_t a;
    const int rd = anchor_read(f->apath, f->akey, &a);
    qml_store_stats_t st;
    memset(&st, 0, sizeof st);
    {
        std::lock_guard<std::mutex> g(f->mu);
        M(s)->ops->stats(M(s), &st);
    }
    uint32_t state = 1, audit_back = 0, rolled = 0, missing = 0;
    if (rd == 2)
    {
        state = 2;                                            // keep the evidence, start a new anchor
        rename(f->apath.c_str(), (f->apath + ".bad").c_str());
        qml_log(QML_LOG_ERROR, "store", "state anchor %s fails its check (changed, or another KEK): kept as .bad", path);
        anchor_audit(s, 0);
        a = anchor_file_t();
    }
    else if (rd == 1 && st.sessions)
    {
        state = 3;                                            // first anchor of an existing store, or the file was removed
        qml_log(QML_LOG_WARN, "store", "state anchor %s missing for a store with %u sessions: a new one is started", path,
                st.sessions);
        anchor_audit(s, 0);
    }
    if (rd == 0 && a.audit_seq > 0)
    {
        int64_t seq = 0;
        uint8_t h[32];
        qml_status_t ar;
        {
            std::lock_guard<std::mutex> g(f->mu);
            ar = M(s)->ops->audit_head(M(s), a.audit_seq, &seq, h);
        }
        if (ar != QML_OK || memcmp(h, a.audit_hash, 32) != 0)
        {
            audit_back = 1;
            qml_log(QML_LOG_ERROR, "store", "audit chain %s at seq %lld: rolled back or cut", ar != QML_OK ? "ends" : "differs",
                    QML_CAST(long long, a.audit_seq));
        }
    }
    for (const auto & kv : a.map)
    {
        qml_identity_t id;
        memset(&id, 0, sizeof id);
        id.hash = kv.first;
        qml_session_meta_t m;
        qml_status_t gr;
        {
            std::lock_guard<std::mutex> g(f->mu);
            gr = M(s)->ops->session_get(M(s), &id, &m);
        }
        if (gr != QML_OK)
            missing += (kv.second.flags & 1) ? 0 : 1;
        else if (anchor_older(m, kv.second))
            rolled++;
    }
    if (audit_back)
        anchor_audit(s, 0);
    if (rolled || missing)
        qml_log(QML_LOG_ERROR, "store", "state anchor: %u sessions older than anchored, %u anchored sessions missing", rolled,
                missing);
    {
        std::lock_guard<std::mutex> g(f->amu);
        f->amap = std::move(a.map);
        f->astate = state;
        f->aaudit_back = audit_back;
        f->arolled = rolled;
        f->amissing = missing;
        f->astop = false;
        f->adirty = true;                                     // the file (and the audit link) written at once
        f->aon = true;
    }
    f->aflush = std::thread(anchor_main, s);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_store_close
//closes the backends and frees the handle
//  in: s — store (NULL is a no-op)
// out: none
//------------------------------------------------------------
extern "C" void qml_store_close(qml_store_t * s)
{
    if (!s)
        return;
    anchor_stop(s);
    for (auto & kv : SS(s)->deks)
        if (!kv.second.empty())
            qml_secret_cleanse(kv.second.data(), kv.second.size());
    if (s->meta)
    {
        s->meta->ops->close(s->meta);
        // the kind's library is loaded: its create function made this backend
        void * meta_free = nullptr;
        const bool pg = s->meta->kind == QML_META_POSTGRES;
        if ((pg ? kind_fn(QML_PTR_CAST(void *, &qml_pg_meta_free), "libqml_store_pg.so", "qml_pg_meta_free", &meta_free)
                : kind_fn(QML_PTR_CAST(void *, &qml_sqlite_meta_free), "libqml_store_sqlite.so", "qml_sqlite_meta_free", &meta_free)) == QML_OK)
            (QML_PTR_CAST(meta_free_fn, meta_free))(s->meta);
    }
    if (s->blob)
    {
        s->blob->ops->close(s->blob);
        free(s->blob);
    }
    delete SS(s);
}
