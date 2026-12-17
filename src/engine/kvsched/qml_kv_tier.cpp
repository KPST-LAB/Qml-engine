// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/kvsched/qml_kv_tier.cpp — L2 host tier (see qml_kv_tier.h)

#include "engine/kvsched/qml_kv_tier.h"
#include "security/qml_secret.h"

#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

namespace
{
//------------------------------------------------------------
//Type : image_t — one held QKVF image (freed when the last reader lets go)
//------------------------------------------------------------
struct image_t
{
    void *   buf = nullptr;
    uint64_t bytes = 0;

    //------------------------------------------------------------
    //Func : image_t::~image_t
    //------------------------------------------------------------
    ~image_t()
    {
        qml_free_nodump(buf);                   // a capture's buffer kept for the next one (qml_secret.h)
    }
};

__extension__ typedef unsigned __int128 u128_t;       // map key: 64-bit owner hash and 32-bit segment id (a GCC type)

//------------------------------------------------------------
//Func : key_of
//  in: k — segment key
// out: map key (owner hash mixed with the segment id)
//------------------------------------------------------------
inline u128_t key_of(const qml_seg_key_t * k)
{
    return (QML_CAST(u128_t, k->owner_hash) << 32) | k->seg_id;
}

//------------------------------------------------------------
//Type : key_hash_t
//------------------------------------------------------------
struct key_hash_t
{
    //------------------------------------------------------------
    //Func : key_hash_t::operator()
    //  in: k — map key
    // out: hash
    //------------------------------------------------------------
    size_t operator()(u128_t k) const
    {
        const uint64_t a = QML_CAST(uint64_t, k), b = QML_CAST(uint64_t, k >> 64);
        return QML_CAST(size_t, a * 0x9E3779B97F4A7C15ull ^ b);
    }
};

//------------------------------------------------------------
//Type : entry_t
//------------------------------------------------------------
struct entry_t
{
    std::shared_ptr<image_t>              img;
    std::list<u128_t>::iterator lru;   // position in the LRU list (front = newest)
    uint64_t                              owner;
};
} // namespace

//------------------------------------------------------------
//Type : qml_kv_l2
//------------------------------------------------------------
struct qml_kv_l2
{
    std::mutex                                                   mu;
    uint64_t                                                     budget = 0;
    qml_kv_l2_stats_t                                            st;
    std::list<u128_t>                                 lru;
    std::unordered_map<u128_t, entry_t, key_hash_t>   map;
};

namespace
{
//------------------------------------------------------------
//Func : erase
//  in: l2 (mu held); it — entry
// out: none
//------------------------------------------------------------
void erase(qml_kv_l2 * l2, std::unordered_map<u128_t, entry_t, key_hash_t>::iterator it)
{
    l2->st.bytes -= it->second.img->bytes;
    l2->lru.erase(it->second.lru);
    l2->map.erase(it);
}
} // namespace

//------------------------------------------------------------
//Func : qml_kv_l2_create
//  in: budget_bytes; out (out)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_kv_l2_create(uint64_t budget_bytes, qml_kv_l2_t ** out)
{
    qml_kv_l2 * l2 = new (std::nothrow) qml_kv_l2;
    if (!l2)
        return QML_ERR_NO_MEMORY;
    memset(&l2->st, 0, sizeof l2->st);
    l2->budget = budget_bytes;
    l2->st.budget = budget_bytes;
    *out = l2;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_l2_destroy
//  in: l2 (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_kv_l2_destroy(qml_kv_l2_t * l2)
{
    delete l2;
}

//------------------------------------------------------------
//Func : qml_kv_l2_put
//  in: l2; key; buf, bytes
// out: QML_OK, QML_EMPTY
//------------------------------------------------------------
qml_status_t qml_kv_l2_put(qml_kv_l2_t * l2, const qml_seg_key_t * key, void * buf, uint64_t bytes)
{
    if (!l2 || bytes > l2->budget)
    {
        qml_free_nodump(buf);
        return QML_EMPTY;
    }
    std::shared_ptr<image_t> img = std::make_shared<image_t>();
    img->buf = buf;
    img->bytes = bytes;
    const u128_t k = key_of(key);
    std::lock_guard<std::mutex> g(l2->mu);
    auto old = l2->map.find(k);
    if (old != l2->map.end())
        erase(l2, old);
    while (l2->st.bytes + bytes > l2->budget && !l2->lru.empty())
    {
        erase(l2, l2->map.find(l2->lru.back()));
        l2->st.evicted++;
    }
    l2->lru.push_front(k);
    l2->map[k] = { img, l2->lru.begin(), key->owner_hash };
    l2->st.bytes += bytes;
    l2->st.puts++;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kv_l2_read
//  in: l2; key; sink, user
// out: QML_OK, QML_EMPTY, the sink's error
//------------------------------------------------------------
qml_status_t qml_kv_l2_read(qml_kv_l2_t * l2, const qml_seg_key_t * key, qml_seg_sink_fn sink, void * user)
{
    if (!l2)
        return QML_EMPTY;
    std::shared_ptr<image_t> img;
    {
        std::lock_guard<std::mutex> g(l2->mu);
        auto it = l2->map.find(key_of(key));
        if (it == l2->map.end())
        {
            l2->st.misses++;
            return QML_EMPTY;
        }
        img = it->second.img;                     // kept alive while the sink runs, also if evicted meanwhile
        l2->lru.splice(l2->lru.begin(), l2->lru, it->second.lru);
        l2->st.hits++;
    }
    return sink(user, img->buf, img->bytes, 0);
}

//------------------------------------------------------------
//Func : qml_kv_l2_drop
//  in: l2; owner_hash
// out: none
//------------------------------------------------------------
void qml_kv_l2_drop(qml_kv_l2_t * l2, uint64_t owner_hash)
{
    if (!l2)
        return;
    std::lock_guard<std::mutex> g(l2->mu);
    for (auto it = l2->map.begin(); it != l2->map.end();)
    {
        auto next = std::next(it);
        if (it->second.owner == owner_hash)
            erase(l2, it);
        it = next;
    }
}

//------------------------------------------------------------
//Func : qml_kv_l2_stats
//  in: l2; out (out)
// out: none
//------------------------------------------------------------
void qml_kv_l2_stats(qml_kv_l2_t * l2, qml_kv_l2_stats_t * out)
{
    memset(out, 0, sizeof *out);
    if (!l2)
        return;
    std::lock_guard<std::mutex> g(l2->mu);
    *out = l2->st;
    out->entries = l2->map.size();
}
