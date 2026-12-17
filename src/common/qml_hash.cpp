// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_hash.cpp — FNV-1a 64, CRC-32C (kernels in common/cpu), SHA-256 (OpenSSL).

#include "common/qml_common.h"

#include <openssl/evp.h>
#include <cstring>

#include "common/cpu/qml_cpu.h"

//------------------------------------------------------------
//Func : qml_fnv1a64
//64-bit FNV-1a over a byte range
//  in: seed — QML_FNV1A64_INIT or a previous hash (chaining)
//  in: data, n — bytes
// out: hash
//------------------------------------------------------------
extern "C" uint64_t qml_fnv1a64(uint64_t seed, const void * data, size_t n)
{
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, data);
    uint64_t h = seed;
    for (size_t i = 0; i < n; i++)
    {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

//------------------------------------------------------------
//Func : qml_crc32c
//CRC-32C through the CPU tier table (common/cpu: scalar / SSE4.2 / AVX2 / AVX-512)
//  in: seed — 0 to start or a previous result (chaining)
//  in: data, n — bytes
// out: crc
//------------------------------------------------------------
extern "C" uint32_t qml_crc32c(uint32_t seed, const void * data, size_t n)
{
    return ~qml_cpu_ops()->crc32c(~seed, data, n);
}

//------------------------------------------------------------
// SHA-256 (OpenSSL EVP: uses SHA-NI / ARMv8 SHA2 when present)
//------------------------------------------------------------
struct qml_sha256_state
{
    EVP_MD_CTX * ctx;
};

//------------------------------------------------------------
//Func : qml_sha256_new
//starts an incremental SHA-256 (OpenSSL EVP: SHA-NI / ARMv8 SHA2 when present)
//  in: (none)
// out: state; finish with qml_sha256_final
//------------------------------------------------------------
extern "C" qml_sha256_t * qml_sha256_new(void)
{
    qml_sha256_t * h = new struct qml_sha256_state;
    h->ctx = EVP_MD_CTX_new();
    EVP_DigestInit_ex(h->ctx, EVP_sha256(), nullptr);
    return h;
}

//------------------------------------------------------------
//Func : qml_sha256_update
//adds bytes to the hash
//  in: h — state
//  in: data, n — bytes
// out: none
//------------------------------------------------------------
extern "C" void qml_sha256_update(qml_sha256_t * h, const void * data, size_t n)
{
    EVP_DigestUpdate(h->ctx, data, n);
}

//------------------------------------------------------------
//Func : qml_sha256_final
//writes the digest and frees the state
//  in: h — state (invalid afterwards)
//  in: out (out) — 32 bytes
// out: none
//------------------------------------------------------------
extern "C" void qml_sha256_final(qml_sha256_t * h, uint8_t out[32])
{
    unsigned int len = 32;
    EVP_DigestFinal_ex(h->ctx, out, &len);
    EVP_MD_CTX_free(h->ctx);
    delete h;
}

//------------------------------------------------------------
//Func : qml_sha256
//one-shot SHA-256
//  in: data, n — bytes
//  in: out (out) — 32 bytes
// out: none
//------------------------------------------------------------
extern "C" void qml_sha256(const void * data, size_t n, uint8_t out[32])
{
    qml_sha256_t * h = qml_sha256_new();
    qml_sha256_update(h, data, n);
    qml_sha256_final(h, out);
}

//------------------------------------------------------------
//Func : qml_hex
//lower-case hex encoding
//  in: data, n — bytes
//  in: out (out) — 2n+1 bytes, NUL-terminated
// out: none
//------------------------------------------------------------
extern "C" void qml_hex(const uint8_t * data, size_t n, char * out)
{
    static const char d[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++)
    {
        out[2 * i]     = d[data[i] >> 4];
        out[2 * i + 1] = d[data[i] & 15];
    }
    out[2 * n] = '\0';
}
