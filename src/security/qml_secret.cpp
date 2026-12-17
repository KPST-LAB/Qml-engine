// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// security/qml_secret.cpp — memory left out of core dumps (see qml_secret.h)

#include "security/qml_secret.h"

#include <openssl/core_names.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <mutex>
#include <unordered_map>
#include <vector>

namespace
{
const size_t k_slot = 32;
const size_t k_slab = 64 * 1024;          // slots are taken from 64 KiB slabs, never returned to the system

//------------------------------------------------------------
//Type : slots_t — free secret slots
//------------------------------------------------------------
struct slots_t
{
    std::mutex             mu;
    std::vector<uint8_t *> free_;
};

//------------------------------------------------------------
//Func : slots
// out: the process' slot pool
//------------------------------------------------------------
slots_t & slots()
{
    static slots_t * s = new slots_t;          // never destroyed: slots may be released during exit
    return *s;
}

// large buffers kept by qml_free_nodump: a fresh one's pages are zeroed by the kernel on first touch, which cost more than
// the copy into it (KV capture of 118 MB: first copy 29-33 ms against 9.4 ms into a used buffer on the i7-5820K, 20-25 ms
// against 9.1 on the Xeon 8570)
const size_t k_keep_bytes = QML_CAST(size_t, 1) << 30;

//------------------------------------------------------------
//Type : kept_t — large buffers handed out (their lengths) and kept for reuse
//------------------------------------------------------------
struct kept_t
{
    std::mutex                          mu;
    std::unordered_map<void *, size_t>  out;     // handed out by qml_alloc_nodump: length
    std::vector<std::pair<void *, size_t>> idle; // kept: pointer, length
    size_t                              idle_bytes = 0;
};

//------------------------------------------------------------
//Func : kept
// out: the process' kept buffers
//------------------------------------------------------------
kept_t & kept()
{
    static kept_t * k = new kept_t;          // never destroyed: buffers may be given back during exit
    return *k;
}

//------------------------------------------------------------
//Func : page
// out: page size
//------------------------------------------------------------
size_t page()
{
    static const size_t p = QML_CAST(size_t, sysconf(_SC_PAGESIZE));
    return p;
}

//------------------------------------------------------------
//Func : huge_no_stall
//whether a 2 MiB page fault in a MADV_HUGEPAGE range never compacts memory in place: THP defrag "defer" or "never" (the
//fault takes a small page when no huge one is free). With "madvise" (the usual default), "defer+madvise" or "always" it
//compacts first, and on a host whose memory is mostly pinned that failed again and again (RTX 4070 Laptop, 31 GB, 22.4 GB
//of pinned experts: a 109 MB KV capture took 8.1 s of kernel time and the next request waited; with 4 KiB pages 30 ms; with
//huge pages only while enough free 2 MiB blocks were listed still 0.6-3.7 s, the free memory being near the watermarks)
//  in: none
// out: true when huge pages may be asked for
//------------------------------------------------------------
bool huge_no_stall()
{
    static const bool ok = [] {
        FILE * f = fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r");
        if (!f)
            return false;
        char line[256] = { 0 };
        const bool got = fgets(line, sizeof line, f) != nullptr;
        fclose(f);
        // the chosen mode is the one in brackets: "always defer defer+madvise [madvise] never"
        return got && (strstr(line, "[defer]") || strstr(line, "[never]"));
    }();
    return ok;
}
} // namespace

//------------------------------------------------------------
//Func : qml_alloc_nodump
//  in: n — bytes
// out: buffer or NULL
//------------------------------------------------------------
void * qml_alloc_nodump(size_t n)
{
    // a large buffer (a KV capture or restore image: 2.2 GB for a 23K-token Qwen3-30B-A3B session) in 2 MiB pages where the
    // kernel offers them (transparent huge pages, madvise): filling it took ~550,000 page faults, about 0.3 s
    const size_t huge = QML_CAST(size_t, 2) << 20, big = QML_CAST(size_t, 32) << 20;
    const size_t pg = n >= big ? huge : page(), len = (n + pg - 1) / pg * pg;
    if (n >= big)
    {
        // a kept buffer of 100-125% of the length (the smallest that fits)
        kept_t & k = kept();
        std::lock_guard<std::mutex> g(k.mu);
        size_t best = k.idle.size();
        for (size_t i = 0; i < k.idle.size(); i++)
            if (k.idle[i].second >= len && k.idle[i].second <= len + len / 4 && (best == k.idle.size() || k.idle[i].second < k.idle[best].second))
                best = i;
        if (best < k.idle.size())
        {
            void * p = k.idle[best].first;
            k.out[p] = k.idle[best].second;
            k.idle_bytes -= k.idle[best].second;
            k.idle[best] = k.idle.back();
            k.idle.pop_back();
            return p;
        }
    }
    void * p = nullptr;
    if (posix_memalign(&p, pg, len ? len : pg) != 0)
        return nullptr;
    madvise(p, len ? len : pg, MADV_DONTDUMP);
#ifdef MADV_HUGEPAGE
    // 2 MiB pages only where a fault never stalls to compact memory (huge_no_stall); the kept buffers above spare the page
    // faults of a buffer used again either way
    if (n >= big && huge_no_stall())
        madvise(p, len, MADV_HUGEPAGE);
#endif
    if (n >= big)
    {
        kept_t & k = kept();
        std::lock_guard<std::mutex> g(k.mu);
        k.out[p] = len;
    }
    return p;
}

//------------------------------------------------------------
//Func : qml_free_nodump
//  in: p — or NULL
// out: none
//------------------------------------------------------------
void qml_free_nodump(void * p)
{
    if (!p)
        return;
    {
        kept_t & k = kept();
        std::lock_guard<std::mutex> g(k.mu);
        auto it = k.out.find(p);
        if (it != k.out.end())
        {
            const size_t len = it->second;
            k.out.erase(it);
            if (k.idle_bytes + len <= k_keep_bytes)
            {
                k.idle.emplace_back(p, len);
                k.idle_bytes += len;
                return;
            }
        }
    }
    free(p);
}

//------------------------------------------------------------
//Func : qml_mem_nodump
//  in: p, n
// out: none
//------------------------------------------------------------
void qml_mem_nodump(void * p, size_t n)
{
    const uintptr_t pg = page(), a = (QML_PTR_CAST(uintptr_t, p) + pg - 1) & ~(pg - 1), b = (QML_PTR_CAST(uintptr_t, p) + n) & ~(pg - 1);
    if (b > a)
        madvise(QML_PTR_CAST(void *, a), b - a, MADV_DONTDUMP);
}

//------------------------------------------------------------
//Func : qml_secret_slot_get
// out: slot or NULL
//------------------------------------------------------------
uint8_t * qml_secret_slot_get()
{
    slots_t & s = slots();
    std::lock_guard<std::mutex> g(s.mu);
    if (s.free_.empty())
    {
        void * m = mmap(nullptr, k_slab, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED)
            return nullptr;
        madvise(m, k_slab, MADV_DONTDUMP);
        mlock(m, k_slab);                         // best effort: not swapped out when the limit allows it
        for (size_t i = k_slab / k_slot; i-- > 0;)
            s.free_.push_back(QML_PTR_CAST(uint8_t *, m) + i * k_slot);
    }
    uint8_t * p = s.free_.back();
    s.free_.pop_back();
    return p;
}

//------------------------------------------------------------
//Func : qml_secret_slot_put
//  in: p — slot (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_secret_slot_put(uint8_t * p)
{
    if (!p)
        return;
    OPENSSL_cleanse(p, k_slot);
    slots_t & s = slots();
    std::lock_guard<std::mutex> g(s.mu);
    s.free_.push_back(p);
}

//------------------------------------------------------------
//Func : qml_secret_cleanse
//  in: p, n
// out: none
//------------------------------------------------------------
void qml_secret_cleanse(void * p, size_t n)
{
    OPENSSL_cleanse(p, n);
}

//------------------------------------------------------------
//Func : qml_secret_hmac
//  in: key, key_n; data, n; out — 32 bytes
// out: true on success
//------------------------------------------------------------
bool qml_secret_hmac(const void * key, size_t key_n, const void * data, size_t n, uint8_t * out)
{
    EVP_MAC * mac = EVP_MAC_fetch(nullptr, "HMAC", nullptr);
    EVP_MAC_CTX * c = mac ? EVP_MAC_CTX_new(mac) : nullptr;
    char dig[] = "SHA256";
    OSSL_PARAM p[] = { OSSL_PARAM_construct_utf8_string(OSSL_MAC_PARAM_DIGEST, dig, 0), OSSL_PARAM_construct_end() };
    size_t len = 0;
    const bool ok = c && EVP_MAC_init(c, QML_PTR_CAST(const unsigned char *, key), key_n, p) &&
                    EVP_MAC_update(c, QML_PTR_CAST(const unsigned char *, data), n) && EVP_MAC_final(c, out, &len, 32) && len == 32;
    EVP_MAC_CTX_free(c);
    EVP_MAC_free(mac);
    return ok;
}

//------------------------------------------------------------
//Func : qml_secret_random
//  in: p, n
// out: true on success
//------------------------------------------------------------
bool qml_secret_random(void * p, size_t n)
{
    return n <= (size_t) INT32_MAX && RAND_bytes(QML_PTR_CAST(unsigned char *, p), QML_CAST(int, n)) == 1;
}
