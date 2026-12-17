// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// security/qml_secret.h — host memory that holds plaintext a core dump must not carry:
// KV images (captures, the L2 host tier, decrypted segments), restore staging, session DEKs.
//   qml_alloc_nodump : page-aligned buffer marked MADV_DONTDUMP, released with free() like malloc's, or with
//   qml_free_nodump  : which keeps large ones (up to 1 GiB) for the next qml_alloc_nodump of their size class
//   qml_mem_nodump   : the whole pages of an existing buffer marked the same way
//   secret slots     : 32-byte slots (DEKs) in pages marked MADV_DONTDUMP and locked in RAM (mlock, best
//                      effort: RLIMIT_MEMLOCK), cleansed when given back
//   qml_secret_alloc : std allocator over the two (std::vector of a DEK)
//   qml_secret_hmac  : HMAC-SHA-256; qml_secret_random: bytes from the cryptographic generator (the one place outside
//                      security/ that calls OpenSSL for these)

#ifndef QML_SECRET_H
#define QML_SECRET_H

#include "qml/qml_platform.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

//------------------------------------------------------------
//Func : qml_alloc_nodump
//  in: n — bytes
// out: page-aligned buffer (rounded up to pages) left out of core dumps, NULL when out of memory; free() or
//      qml_free_nodump releases
//------------------------------------------------------------
QML_API void * qml_alloc_nodump(size_t n);

//------------------------------------------------------------
//Func : qml_free_nodump
//gives back a buffer: one of 32 MiB and more from qml_alloc_nodump is kept (its pages already in RAM) while the kept
//buffers stay within 1 GiB, and handed out again by qml_alloc_nodump for a request of 80-100% of its size; any other
//pointer (or past the bound) is released with free(). A kept buffer still holds its contents: cleanse what must not
//outlive its use before
//  in: p — or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_free_nodump(void * p);

//------------------------------------------------------------
//Func : qml_mem_nodump
//  in: p, n — buffer (its whole pages are marked; a partial page at either end is not)
// out: none
//------------------------------------------------------------
QML_API void qml_mem_nodump(void * p, size_t n);

//------------------------------------------------------------
//Func : qml_secret_slot_get
// out: 32 zeroed bytes in dump-excluded, locked pages; NULL when out of memory
//------------------------------------------------------------
QML_API uint8_t * qml_secret_slot_get();

//------------------------------------------------------------
//Func : qml_secret_slot_put
//  in: s — slot from qml_secret_slot_get (NULL is a no-op): cleansed and given back
// out: none
//------------------------------------------------------------
QML_API void qml_secret_slot_put(uint8_t * s);

//------------------------------------------------------------
//Func : qml_secret_cleanse
//  in: p, n — bytes overwritten with zeros (not optimized away)
// out: none
//------------------------------------------------------------
QML_API void qml_secret_cleanse(void * p, size_t n);

//------------------------------------------------------------
//Func : qml_secret_hmac
//  in: key, key_n; data, n; out — 32 bytes (HMAC-SHA-256)
// out: true on success
//------------------------------------------------------------
QML_API bool qml_secret_hmac(const void * key, size_t key_n, const void * data, size_t n, uint8_t * out);

//------------------------------------------------------------
//Func : qml_secret_random
//  in: p, n — filled with bytes from the cryptographic generator
// out: true on success
//------------------------------------------------------------
QML_API bool qml_secret_random(void * p, size_t n);

//------------------------------------------------------------
//Type : qml_secret_alloc — std allocator: up to 32 bytes from a secret slot, more from qml_alloc_nodump; cleansed on
//       release
//------------------------------------------------------------
template <typename T>
struct qml_secret_alloc
{
    typedef T value_type;
    qml_secret_alloc() = default;
    template <typename U>
    qml_secret_alloc(const qml_secret_alloc<U> &) {}

    //------------------------------------------------------------
    //Func : qml_secret_alloc::allocate
    //  in: n — elements
    // out: storage (throws std::bad_alloc when out of memory)
    //------------------------------------------------------------
    T * allocate(size_t n)
    {
        void * p = n * sizeof(T) <= 32 ? QML_PTR_CAST(void *, qml_secret_slot_get()) : qml_alloc_nodump(n * sizeof(T));
        if (!p)
            throw std::bad_alloc();
        return QML_PTR_CAST(T *, p);
    }

    //------------------------------------------------------------
    //Func : qml_secret_alloc::deallocate
    //  in: p, n — storage from allocate
    // out: none
    //------------------------------------------------------------
    void deallocate(T * p, size_t n)
    {
        if (n * sizeof(T) <= 32)
            qml_secret_slot_put(QML_PTR_CAST(uint8_t *, p));
        else
        {
            qml_secret_cleanse(p, n * sizeof(T));
            free(p);
        }
    }
};

template <typename T, typename U>
bool operator==(const qml_secret_alloc<T> &, const qml_secret_alloc<U> &) { return true; }
template <typename T, typename U>
bool operator!=(const qml_secret_alloc<T> &, const qml_secret_alloc<U> &) { return false; }

#endif // QML_SECRET_H
