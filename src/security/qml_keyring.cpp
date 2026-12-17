// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// security/qml_keyring.cpp — KEK / DEK and AES-256-GCM chunks (see qml_keyring.h)

#include "security/qml_keyring.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <openssl/crypto.h>
#include <openssl/core_names.h>
#include <openssl/evp.h>
#include <openssl/kdf.h>
#include <openssl/params.h>
#include <openssl/rand.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

//------------------------------------------------------------
//Type : qml_keyring — the KEK source
//------------------------------------------------------------
struct qml_keyring
{
    qml_kek_source_t src;
};

namespace
{
//------------------------------------------------------------
//Type : file_kek_t — KEK read from a file
//------------------------------------------------------------
struct file_kek_t
{
    uint8_t kek[QML_KEK_BYTES];
    uint8_t id[16];
};

//------------------------------------------------------------
//Func : file_get
//  in: user — file_kek_t; kek_id — wanted (all zero = current); kek (out); kek_id_out (out, may be NULL)
// out: QML_OK, QML_ERR_DENIED (another KEK wrapped this key)
//------------------------------------------------------------
qml_status_t file_get(void * user, const uint8_t kek_id[16], uint8_t kek[QML_KEK_BYTES], uint8_t kek_id_out[16])
{
    const file_kek_t * f = QML_PTR_CAST(const file_kek_t *, user);
    static const uint8_t zero[16] = { 0 };
    if (kek_id && memcmp(kek_id, zero, 16) != 0 && memcmp(kek_id, f->id, 16) != 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_DENIED), "key wrapped by another KEK");
    memcpy(kek, f->kek, QML_KEK_BYTES);
    if (kek_id_out)
        memcpy(kek_id_out, f->id, 16);
    return QML_OK;
}

//------------------------------------------------------------
//Func : file_close
//  in: user — file_kek_t (wiped and freed)
// out: none
//------------------------------------------------------------
void file_close(void * user)
{
    OPENSSL_cleanse(user, sizeof(file_kek_t));
    delete QML_PTR_CAST(file_kek_t *, user);
}

//------------------------------------------------------------
//Func : gcm
//one AES-256-GCM pass
//  in: enc — 1 encrypt / 0 decrypt; key; nonce (12); ad, n_ad; src, n; dst (n bytes); tag (16: out / in)
// out: true on success (decrypt: tag matched)
//------------------------------------------------------------
bool gcm(int enc, const uint8_t * key, const uint8_t * nonce, const void * ad, int n_ad, const uint8_t * src, size_t n,
         uint8_t * dst, uint8_t * tag)
{
    EVP_CIPHER_CTX * c = EVP_CIPHER_CTX_new();
    if (!c)
        return false;
    int len = 0;
    bool ok = EVP_CipherInit_ex(c, EVP_aes_256_gcm(), nullptr, key, nonce, enc) == 1 &&
              EVP_CipherUpdate(c, nullptr, &len, QML_PTR_CAST(const uint8_t *, ad), n_ad) == 1;
    // EVP lengths are int: feed the chunk in pieces below 1 GiB (chunks are 4 MiB anyway)
    for (size_t off = 0; ok && off < n;)
    {
        const int take = QML_CAST(int, std::min<size_t>(n - off, 1u << 30));
        ok = EVP_CipherUpdate(c, dst + off, &len, src + off, take) == 1;
        off += QML_CAST(size_t, take);
    }
    if (ok && !enc)
        ok = EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_TAG, QML_AEAD_TAG_BYTES, tag) == 1;
    ok = ok && EVP_CipherFinal_ex(c, dst + n, &len) == 1;
    if (ok && enc)
        ok = EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_GET_TAG, QML_AEAD_TAG_BYTES, tag) == 1;
    EVP_CIPHER_CTX_free(c);
    return ok;
}

//------------------------------------------------------------
//Func : parallel
//runs fn(i) for i in [0, n) on up to `threads` threads
//  in: n; threads; fn — returns false on failure
// out: true when every call succeeded
//------------------------------------------------------------
template <typename F>
bool parallel(uint32_t n, int threads, F fn)
{
    const uint32_t t = QML_CAST(uint32_t, std::max(1, std::min<int>(threads, QML_CAST(int, n))));
    if (t <= 1)
    {
        bool ok = true;
        for (uint32_t i = 0; i < n; i++)
            ok = fn(i) && ok;
        return ok;
    }
    std::atomic<uint32_t> next { 0 };
    std::atomic<bool> ok { true };
    std::vector<std::thread> th;
    for (uint32_t k = 0; k < t; k++)
        th.emplace_back([&] {
            for (uint32_t i; (i = next.fetch_add(1)) < n;)
                if (!fn(i))
                    ok.store(false);
        });
    for (auto & x : th)
        x.join();
    return ok.load();
}
} // namespace

//------------------------------------------------------------
//Func : qml_keyring_open_file
//  in: path; out (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_keyring_open_file(const char * path, qml_keyring_t ** out)
{
    *out = nullptr;
    FILE * f = fopen(path, "rb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "KEK file %s: cannot open", path);
    std::string raw;
    char buf[256];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0 && raw.size() < 4096)
        raw.append(buf, n);
    fclose(f);
    file_kek_t * k = new file_kek_t;
    bool ok = false;
    if (raw.size() == QML_KEK_BYTES)
    {
        memcpy(k->kek, raw.data(), QML_KEK_BYTES);
        ok = true;
    }
    else
    {
        std::string hex;
        for (char c : raw)
            if (!isspace(QML_CAST(unsigned char, c)))
                hex += c;
        ok = hex.size() == 2 * QML_KEK_BYTES;
        for (size_t i = 0; ok && i < QML_KEK_BYTES; i++)
        {
            unsigned v = 0;
            ok = isxdigit(QML_CAST(unsigned char, hex[2 * i])) && isxdigit(QML_CAST(unsigned char, hex[2 * i + 1])) &&
                 sscanf(hex.c_str() + 2 * i, "%2x", &v) == 1;
            k->kek[i] = QML_CAST(uint8_t, v);
        }
        OPENSSL_cleanse(&hex[0], hex.size());
    }
    OPENSSL_cleanse(&raw[0], raw.size());
    if (!ok)
    {
        file_close(k);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_FORMAT), "KEK file %s: 32 bytes or 64 hex digits expected", path);
    }
    qml_sha256_t * h = qml_sha256_new();
    qml_sha256_update(h, k->kek, QML_KEK_BYTES);
    uint8_t d[32];
    qml_sha256_final(h, d);
    memcpy(k->id, d, 16);
    qml_kek_source_t src = { file_get, file_close, k };
    return qml_keyring_open_source(&src, out);
}

//------------------------------------------------------------
//Func : qml_keyring_open_source
//  in: src; out (out)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_keyring_open_source(const qml_kek_source_t * src, qml_keyring_t ** out)
{
    qml_keyring_t * k = new (std::nothrow) qml_keyring_t;
    if (!k)
        return QML_ERR_NO_MEMORY;
    k->src = *src;
    // the first AES-GCM use loads the OpenSSL cipher (tens of ms with OpenSSL 3): here, not on a restore
    uint8_t key[QML_DEK_BYTES] = { 0 }, nonce[QML_AEAD_NONCE_BYTES] = { 0 }, in[16] = { 0 }, ct[16], tag[QML_AEAD_TAG_BYTES];
    gcm(1, key, nonce, nullptr, 0, in, sizeof in, ct, tag);
    *out = k;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_keyring_close
//  in: k — keyring (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_keyring_close(qml_keyring_t * k)
{
    if (!k)
        return;
    if (k->src.close)
        k->src.close(k->src.user);
    delete k;
}

//------------------------------------------------------------
//Func : qml_keyring_new_key
//  in: k; owner_hash; key (out); dek (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_keyring_new_key(qml_keyring_t * k, uint64_t owner_hash, qml_session_key_t * key, uint8_t dek[QML_DEK_BYTES])
{
    memset(key, 0, sizeof *key);
    key->owner_hash = owner_hash;
    key->key_version = 1;
    key->created_at = time(nullptr);
    uint8_t kek[QML_KEK_BYTES];
    qml_status_t r = k->src.get_kek(k->src.user, nullptr, kek, key->kek_id);
    if (r != QML_OK)
        return r;
    uint8_t * w = key->wrapped_dek;                       // nonce | wrapped DEK | tag
    uint64_t ad[2] = { owner_hash, QML_CAST(uint64_t, key->key_version) };
    bool ok = RAND_bytes(dek, QML_DEK_BYTES) == 1 && RAND_bytes(w, QML_AEAD_NONCE_BYTES) == 1 &&
              gcm(1, kek, w, ad, sizeof ad, dek, QML_DEK_BYTES, w + QML_AEAD_NONCE_BYTES,
                  w + QML_AEAD_NONCE_BYTES + QML_DEK_BYTES);
    OPENSSL_cleanse(kek, sizeof kek);
    if (!ok)
    {
        OPENSSL_cleanse(dek, QML_DEK_BYTES);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "DEK generation / wrap failed");
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_keyring_unwrap
//  in: k; key; dek (out)
// out: QML_OK, QML_ERR_INTEGRITY, QML_ERR_DENIED
//------------------------------------------------------------
qml_status_t qml_keyring_unwrap(qml_keyring_t * k, const qml_session_key_t * key, uint8_t dek[QML_DEK_BYTES])
{
    if (key->revoked_at)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_DENIED), "session key revoked");
    uint8_t kek[QML_KEK_BYTES];
    qml_status_t r = k->src.get_kek(k->src.user, key->kek_id, kek, nullptr);
    if (r != QML_OK)
        return r;
    const uint8_t * w = key->wrapped_dek;
    uint8_t tag[QML_AEAD_TAG_BYTES];
    memcpy(tag, w + QML_AEAD_NONCE_BYTES + QML_DEK_BYTES, sizeof tag);
    uint64_t ad[2] = { key->owner_hash, QML_CAST(uint64_t, key->key_version) };
    const bool ok = gcm(0, kek, w, ad, sizeof ad, w + QML_AEAD_NONCE_BYTES, QML_DEK_BYTES, dek, tag);
    OPENSSL_cleanse(kek, sizeof kek);
    if (!ok)
    {
        OPENSSL_cleanse(dek, QML_DEK_BYTES);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INTEGRITY), "session key: unwrap failed (KEK or row)");
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_keyring_rewrap_key
//  in: k; key (in/out); changed (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_INTEGRITY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_keyring_rewrap_key(qml_keyring_t * k, qml_session_key_t * key, int * changed)
{
    *changed = 0;
    uint8_t kek[QML_KEK_BYTES], cur[16];
    qml_status_t r = k->src.get_kek(k->src.user, nullptr, kek, cur);
    if (r != QML_OK)
        return r;
    if (memcmp(cur, key->kek_id, 16) == 0)
    {
        OPENSSL_cleanse(kek, sizeof kek);
        return QML_OK;
    }
    uint8_t dek[QML_DEK_BYTES];
    r = qml_keyring_unwrap(k, key, dek);
    if (r != QML_OK)
    {
        OPENSSL_cleanse(kek, sizeof kek);
        return r;
    }
    qml_session_key_t n = *key;
    memcpy(n.kek_id, cur, 16);
    uint8_t * w = n.wrapped_dek;
    uint64_t ad[2] = { n.owner_hash, QML_CAST(uint64_t, n.key_version) };
    const bool ok = RAND_bytes(w, QML_AEAD_NONCE_BYTES) == 1 &&
                    gcm(1, kek, w, ad, sizeof ad, dek, QML_DEK_BYTES, w + QML_AEAD_NONCE_BYTES, w + QML_AEAD_NONCE_BYTES + QML_DEK_BYTES);
    OPENSSL_cleanse(kek, sizeof kek);
    OPENSSL_cleanse(dek, sizeof dek);
    if (!ok)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "DEK rewrap failed");
    *key = n;
    *changed = 1;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_enc_size
//  in: plain
// out: stored bytes
//------------------------------------------------------------
uint64_t qml_enc_size(uint64_t plain)
{
    const uint64_t chunks = (plain + QML_ENC_PLAIN_CHUNK - 1) / QML_ENC_PLAIN_CHUNK;
    return plain + chunks * QML_ENC_OVERHEAD;
}

//------------------------------------------------------------
//Func : qml_runner_size
//  in: stored
// out: payload bytes, 0 when invalid
//------------------------------------------------------------
uint64_t qml_runner_size(uint64_t stored)
{
    const uint64_t full = stored / QML_ENC_CHUNK_BYTES, rest = stored % QML_ENC_CHUNK_BYTES;
    if (rest && rest <= QML_ENC_OVERHEAD)
        return 0;
    return full * QML_ENC_PLAIN_CHUNK + (rest ? rest - QML_ENC_OVERHEAD : 0);
}

//------------------------------------------------------------
//Func : qml_encrypt_chunk
//  in: dek; ad; src, n; dst, dst_bytes
// out: QML_OK, QML_ERR_SHORT_BUFFER, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_encrypt_chunk(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, const void * src, uint64_t n,
                               void * dst, uint64_t dst_bytes)
{
    if (n > QML_ENC_PLAIN_CHUNK || dst_bytes < n + QML_ENC_OVERHEAD)
        return QML_ERR_SHORT_BUFFER;
    uint8_t * d = QML_PTR_CAST(uint8_t *, dst);
    if (RAND_bytes(d, QML_AEAD_NONCE_BYTES) != 1 ||
        !gcm(1, dek, d, ad, sizeof *ad, QML_PTR_CAST(const uint8_t *, src), n, d + QML_AEAD_NONCE_BYTES, d + QML_AEAD_NONCE_BYTES + n))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "chunk encryption failed");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_decrypt_chunk
//  in: dek; ad; src, n_enc; dst, dst_bytes
// out: QML_OK, QML_ERR_INTEGRITY, QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
qml_status_t qml_decrypt_chunk(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, const void * src, uint64_t n_enc,
                               void * dst, uint64_t dst_bytes)
{
    if (n_enc <= QML_ENC_OVERHEAD || dst_bytes < n_enc - QML_ENC_OVERHEAD)
        return QML_ERR_SHORT_BUFFER;
    const uint8_t * s = QML_PTR_CAST(const uint8_t *, src);
    const uint64_t n = n_enc - QML_ENC_OVERHEAD;
    uint8_t tag[QML_AEAD_TAG_BYTES];
    memcpy(tag, s + QML_AEAD_NONCE_BYTES + n, sizeof tag);
    if (!gcm(0, dek, s, ad, sizeof *ad, s + QML_AEAD_NONCE_BYTES, n, QML_PTR_CAST(uint8_t *, dst), tag))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INTEGRITY), "chunk %u of segment %u: tag mismatch",
                             ad->chunk_index, ad->seg_id);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_encrypt_payload
//  in: dek; ad; src, n; dst, dst_bytes; threads
// out: QML_OK, QML_ERR_SHORT_BUFFER, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_encrypt_payload(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, const void * src, uint64_t n,
                                 void * dst, uint64_t dst_bytes, int threads)
{
    if (dst_bytes < qml_enc_size(n))
        return QML_ERR_SHORT_BUFFER;
    const uint32_t chunks = QML_CAST(uint32_t, (n + QML_ENC_PLAIN_CHUNK - 1) / QML_ENC_PLAIN_CHUNK);
    const bool ok = parallel(chunks, threads, [&](uint32_t i) {
        qml_aead_ad_t a = *ad;
        a.chunk_index = i;
        const uint64_t off = QML_CAST(uint64_t, i) * QML_ENC_PLAIN_CHUNK, len = std::min<uint64_t>(QML_ENC_PLAIN_CHUNK, n - off);
        return qml_encrypt_chunk(dek, &a, QML_PTR_CAST(const uint8_t *, src) + off, len, QML_PTR_CAST(uint8_t *, dst) + QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES,
                                 len + QML_ENC_OVERHEAD) == QML_OK;
    });
    return ok ? QML_OK : qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "payload encryption failed");
}

//------------------------------------------------------------
//Func : qml_decrypt_chunks
//  in: dek; ad; first; src; n_enc; count; dst; threads; crc (out)
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t qml_decrypt_chunks(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, uint32_t first,
                                const void * const * src, const uint64_t * n_enc, uint32_t count, void * dst, int threads,
                                uint32_t * crc)
{
    std::atomic<uint32_t> bad { UINT32_MAX };
    parallel(count, threads, [&](uint32_t k) {
        qml_aead_ad_t a = *ad;
        a.chunk_index = first + k;
        if (crc)
            crc[k] = qml_cpu_ops()->crc32c(0, src[k], QML_CAST(size_t, n_enc[k]));
        if (qml_decrypt_chunk(dek, &a, src[k], n_enc[k], QML_PTR_CAST(uint8_t *, dst) + QML_CAST(uint64_t, k) * QML_ENC_PLAIN_CHUNK,
                              QML_ENC_PLAIN_CHUNK) == QML_OK)
            return true;
        bad.store(first + k);
        return false;
    });
    if (bad.load() != UINT32_MAX)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INTEGRITY), "chunk %u of segment %u: tag mismatch", bad.load(),
                             ad->seg_id);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_keyring_derive
//  in: k; salt; kek_id (NULL = current); key (out); kek_id_out (out, may be NULL)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_keyring_derive(qml_keyring_t * k, const char * salt, const uint8_t kek_id[16], uint8_t key[32], uint8_t kek_id_out[16])
{
    uint8_t kek[QML_KEK_BYTES], id[16];
    qml_status_t r = k->src.get_kek(k->src.user, kek_id, kek, id);
    if (r != QML_OK)
        return r;
    EVP_KDF * kdf = EVP_KDF_fetch(nullptr, "HKDF", nullptr);
    EVP_KDF_CTX * c = kdf ? EVP_KDF_CTX_new(kdf) : nullptr;
    char md[] = "SHA256";
    std::string sl = salt;
    OSSL_PARAM p[] = { OSSL_PARAM_construct_utf8_string(OSSL_KDF_PARAM_DIGEST, md, 0),
                       OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_KEY, kek, sizeof kek),
                       OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_SALT, &sl[0], sl.size()),
                       OSSL_PARAM_construct_end() };
    const bool ok = c && EVP_KDF_derive(c, key, 32, p) == 1;
    EVP_KDF_CTX_free(c);
    EVP_KDF_free(kdf);
    OPENSSL_cleanse(kek, sizeof kek);
    if (!ok)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "key derivation (%s) failed", salt);
    if (kek_id_out)
        memcpy(kek_id_out, id, 16);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_keyring_mac_key
//  in: k; kek_id (NULL = current); key (out); kek_id_out (out, may be NULL)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_keyring_mac_key(qml_keyring_t * k, const uint8_t kek_id[16], uint8_t key[QML_MAC_KEY_BYTES], uint8_t kek_id_out[16])
{
    return qml_keyring_derive(k, "qml-session-mac-v1", kek_id, key, kek_id_out);
}

namespace
{
//------------------------------------------------------------
//Func : gmac
//AES-256 GMAC: GCM with everything as associated data and no plaintext
//  in: key; iv — 12 bytes; ad, n_ad; data, n; tag (out, 16 bytes)
// out: true on success
//------------------------------------------------------------
bool gmac(const uint8_t * key, const uint8_t * iv, const void * ad, int n_ad, const uint8_t * data, uint64_t n, uint8_t * tag)
{
    EVP_CIPHER_CTX * c = EVP_CIPHER_CTX_new();
    int out = 0;
    bool ok = c && EVP_EncryptInit_ex(c, EVP_aes_256_gcm(), nullptr, key, iv) &&
              EVP_EncryptUpdate(c, nullptr, &out, QML_PTR_CAST(const uint8_t *, ad), n_ad);
    for (uint64_t o = 0; ok && o < n; o += 1u << 30)
        ok = EVP_EncryptUpdate(c, nullptr, &out, data + o, QML_CAST(int, std::min<uint64_t>(1u << 30, n - o)));
    uint8_t none[16];
    ok = ok && EVP_EncryptFinal_ex(c, none, &out) && EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_GET_TAG, QML_MAC_TAG_BYTES, tag);
    EVP_CIPHER_CTX_free(c);
    return ok;
}
} // namespace

//------------------------------------------------------------
//Func : qml_mac_chunks
//  in: key; ad; nonce; first; src, n, count; tags (out); threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_mac_chunks(const uint8_t key[QML_MAC_KEY_BYTES], const qml_aead_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                            uint32_t first, const void * const * src, const uint64_t * n, uint32_t count, uint8_t * tags,
                            int threads)
{
    const bool ok = parallel(count, threads, [&](uint32_t k) {
        qml_aead_ad_t a = *ad;
        a.chunk_index = first + k;
        uint8_t iv[12];
        memcpy(iv, nonce, QML_MAC_NONCE_BYTES);
        memcpy(iv + QML_MAC_NONCE_BYTES, &a.chunk_index, 4);
        return gmac(key, iv, &a, QML_CAST(int, sizeof a), QML_PTR_CAST(const uint8_t *, src[k]), n[k], tags + QML_CAST(uint64_t, k) * QML_MAC_TAG_BYTES);
    });
    return ok ? QML_OK : qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "segment MAC failed");
}

//------------------------------------------------------------
//Func : qml_block_iv
//  in: ad
// out: the IV part
//------------------------------------------------------------
uint32_t qml_block_iv(const qml_block_ad_t * ad)
{
    if (ad->kind == QML_BLOCK_CHUNK_HEADER)
        return 0xFFFFFFFFu;
    if (ad->kind == QML_BLOCK_CHUNK_STATES)
        return 0xFFFFFF00u | (ad->block & 0xFFu);
    return (ad->block << 8) | (ad->piece & 0xFFu);
}

//------------------------------------------------------------
//Func : qml_mac_list
//  in: key; ad; nonce; src, n, count; tags (out); threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_mac_list(const uint8_t key[QML_MAC_KEY_BYTES], const qml_block_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                          const void * const * src, const uint64_t * n, uint32_t count, uint8_t * tags, int threads)
{
    const bool ok = parallel(count, threads, [&](uint32_t k) {
        uint8_t iv[12];
        const uint32_t v = qml_block_iv(&ad[k]);
        memcpy(iv, nonce, QML_MAC_NONCE_BYTES);
        memcpy(iv + QML_MAC_NONCE_BYTES, &v, 4);
        return gmac(key, iv, &ad[k], QML_CAST(int, sizeof ad[k]), QML_PTR_CAST(const uint8_t *, src[k]), n[k], tags + QML_CAST(uint64_t, k) * QML_MAC_TAG_BYTES);
    });
    return ok ? QML_OK : qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "segment MAC failed");
}

namespace
{
//------------------------------------------------------------
//Func : iov_bytes
//  in: v, nv — pieces of one chunk
// out: their total bytes
//------------------------------------------------------------
uint64_t iov_bytes(const qml_iov_t * v, uint32_t nv)
{
    uint64_t n = 0;
    for (uint32_t i = 0; i < nv; i++)
        n += v[i].n;
    return n;
}

//------------------------------------------------------------
//Func : iov_each
//fn(p, n) over bytes [off, off + len) of a chunk's pieces, in order, in calls of at most 1 GiB (EVP lengths are int)
//  in: v, nv; off, len; fn — returns false to stop
// out: true when every call returned true
//------------------------------------------------------------
template <typename F> bool iov_each(const qml_iov_t * v, uint32_t nv, uint64_t off, uint64_t len, F fn)
{
    for (uint32_t i = 0; i < nv && len; i++)
    {
        if (off >= v[i].n)
        {
            off -= v[i].n;
            continue;
        }
        const uint8_t * p = QML_PTR_CAST(const uint8_t *, v[i].p) + off;
        uint64_t take = std::min(len, v[i].n - off);
        len -= take;
        off = 0;
        while (take)
        {
            const uint64_t t = std::min<uint64_t>(take, 1u << 30);
            if (!fn(p, t))
                return false;
            p += t, take -= t;
        }
    }
    return len == 0;
}

//------------------------------------------------------------
//Func : iov_read
//bytes [off, off + len) of a chunk's pieces copied out (the nonce, the tag)
//  in: v, nv; off; out (out); len
// out: true when the pieces hold them
//------------------------------------------------------------
bool iov_read(const qml_iov_t * v, uint32_t nv, uint64_t off, uint8_t * out, uint64_t len)
{
    return iov_each(v, nv, off, len, [&](const uint8_t * p, uint64_t n) {
        memcpy(out, p, n);
        out += n;
        return true;
    });
}

//------------------------------------------------------------
//Func : iov_crc
//  in: v, nv — pieces of one chunk
// out: CRC-32C of the chunk started from 0
//------------------------------------------------------------
uint32_t iov_crc(const qml_iov_t * v, uint32_t nv)
{
    uint32_t c = 0;
    for (uint32_t i = 0; i < nv; i++)
        c = qml_cpu_ops()->crc32c(c, v[i].p, QML_CAST(size_t, v[i].n));
    return c;
}

//------------------------------------------------------------
//Func : gmac_iov
//AES-256 GMAC of a chunk given as pieces (as gmac: everything associated data)
//  in: key; iv — 12 bytes; ad, n_ad; v, nv; tag (out, 16 bytes)
// out: true on success
//------------------------------------------------------------
bool gmac_iov(const uint8_t * key, const uint8_t * iv, const void * ad, int n_ad, const qml_iov_t * v, uint32_t nv, uint8_t * tag)
{
    EVP_CIPHER_CTX * c = EVP_CIPHER_CTX_new();
    int out = 0;
    bool ok = c && EVP_EncryptInit_ex(c, EVP_aes_256_gcm(), nullptr, key, iv) && EVP_EncryptUpdate(c, nullptr, &out, QML_PTR_CAST(const uint8_t *, ad), n_ad);
    ok = ok && iov_each(v, nv, 0, iov_bytes(v, nv), [&](const uint8_t * p, uint64_t n) { return EVP_EncryptUpdate(c, nullptr, &out, p, QML_CAST(int, n)) == 1; });
    uint8_t none[16];
    ok = ok && EVP_EncryptFinal_ex(c, none, &out) && EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_AEAD_GET_TAG, QML_MAC_TAG_BYTES, tag);
    EVP_CIPHER_CTX_free(c);
    return ok;
}

//------------------------------------------------------------
//Func : gcm_open_iov
//one stored chunk (nonce | ciphertext | tag, cut anywhere into pieces) decrypted into dst
//  in: dek; ad, n_ad; v, nv; dst (the plaintext: stored bytes - QML_ENC_OVERHEAD); max — dst capacity
// out: true when the tag matched
//------------------------------------------------------------
bool gcm_open_iov(const uint8_t * dek, const void * ad, int n_ad, const qml_iov_t * v, uint32_t nv, uint8_t * dst, uint64_t max)
{
    const uint64_t total = iov_bytes(v, nv);
    if (total <= QML_ENC_OVERHEAD || total - QML_ENC_OVERHEAD > max)
        return false;
    const uint64_t n = total - QML_ENC_OVERHEAD;
    uint8_t nonce[QML_AEAD_NONCE_BYTES], tag[QML_AEAD_TAG_BYTES];
    if (!iov_read(v, nv, 0, nonce, sizeof nonce) || !iov_read(v, nv, QML_AEAD_NONCE_BYTES + n, tag, sizeof tag))
        return false;
    EVP_CIPHER_CTX * c = EVP_CIPHER_CTX_new();
    if (!c)
        return false;
    int len = 0;
    uint64_t at = 0;
    bool ok = EVP_CipherInit_ex(c, EVP_aes_256_gcm(), nullptr, dek, nonce, 0) == 1 && EVP_CipherUpdate(c, nullptr, &len, QML_PTR_CAST(const uint8_t *, ad), n_ad) == 1;
    ok = ok && iov_each(v, nv, QML_AEAD_NONCE_BYTES, n, [&](const uint8_t * p, uint64_t k) {
        const bool r = EVP_CipherUpdate(c, dst + at, &len, p, QML_CAST(int, k)) == 1;
        at += k;
        return r;
    });
    ok = ok && EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_TAG, QML_AEAD_TAG_BYTES, tag) == 1 && EVP_CipherFinal_ex(c, dst + n, &len) == 1;
    EVP_CIPHER_CTX_free(c);
    return ok;
}
} // namespace

//------------------------------------------------------------
//Func : qml_mac_chunks_iov
//  in: key; ad; nonce; first; iov, iov0, count; tags (out); threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_mac_chunks_iov(const uint8_t key[QML_MAC_KEY_BYTES], const qml_aead_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                                uint32_t first, const qml_iov_t * iov, const uint32_t * iov0, uint32_t count, uint8_t * tags, int threads)
{
    const bool ok = parallel(count, threads, [&](uint32_t k) {
        qml_aead_ad_t a = *ad;
        a.chunk_index = first + k;
        uint8_t iv[12];
        memcpy(iv, nonce, QML_MAC_NONCE_BYTES);
        memcpy(iv + QML_MAC_NONCE_BYTES, &a.chunk_index, 4);
        return gmac_iov(key, iv, &a, QML_CAST(int, sizeof a), iov + iov0[k], iov0[k + 1] - iov0[k], tags + QML_CAST(uint64_t, k) * QML_MAC_TAG_BYTES);
    });
    return ok ? QML_OK : qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "segment MAC failed");
}

//------------------------------------------------------------
//Func : qml_mac_list_iov
//  in: key; ad; nonce; iov, iov0, count; tags (out); threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_mac_list_iov(const uint8_t key[QML_MAC_KEY_BYTES], const qml_block_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                              const qml_iov_t * iov, const uint32_t * iov0, uint32_t count, uint8_t * tags, int threads)
{
    const bool ok = parallel(count, threads, [&](uint32_t k) {
        uint8_t iv[12];
        const uint32_t v = qml_block_iv(&ad[k]);
        memcpy(iv, nonce, QML_MAC_NONCE_BYTES);
        memcpy(iv + QML_MAC_NONCE_BYTES, &v, 4);
        return gmac_iov(key, iv, &ad[k], QML_CAST(int, sizeof ad[k]), iov + iov0[k], iov0[k + 1] - iov0[k], tags + QML_CAST(uint64_t, k) * QML_MAC_TAG_BYTES);
    });
    return ok ? QML_OK : qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "segment MAC failed");
}

//------------------------------------------------------------
//Func : qml_decrypt_chunks_iov
//  in: dek; ad; first; iov, iov0, count; dst; threads; crc (out)
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t qml_decrypt_chunks_iov(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, uint32_t first, const qml_iov_t * iov,
                                    const uint32_t * iov0, uint32_t count, void * dst, int threads, uint32_t * crc)
{
    std::atomic<uint32_t> bad { UINT32_MAX };
    parallel(count, threads, [&](uint32_t k) {
        const qml_iov_t * v = iov + iov0[k];
        const uint32_t nv = iov0[k + 1] - iov0[k];
        qml_aead_ad_t a = *ad;
        a.chunk_index = first + k;
        if (crc)
            crc[k] = iov_crc(v, nv);
        if (gcm_open_iov(dek, &a, sizeof a, v, nv, QML_PTR_CAST(uint8_t *, dst) + QML_CAST(uint64_t, k) * QML_ENC_PLAIN_CHUNK, QML_ENC_PLAIN_CHUNK))
            return true;
        bad.store(first + k);
        return false;
    });
    if (bad.load() != UINT32_MAX)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INTEGRITY), "chunk %u of segment %u: tag mismatch", bad.load(), ad->seg_id);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_decrypt_list_iov
//  in: dek; ad; iov, iov0, count; dst, dst_off; threads; crc (out)
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t qml_decrypt_list_iov(const uint8_t dek[QML_DEK_BYTES], const qml_block_ad_t * ad, const qml_iov_t * iov, const uint32_t * iov0,
                                  uint32_t count, void * dst, const uint64_t * dst_off, int threads, uint32_t * crc)
{
    std::atomic<uint32_t> bad { UINT32_MAX };
    parallel(count, threads, [&](uint32_t k) {
        const qml_iov_t * v = iov + iov0[k];
        const uint32_t nv = iov0[k + 1] - iov0[k];
        if (crc)
            crc[k] = iov_crc(v, nv);
        if (gcm_open_iov(dek, &ad[k], sizeof ad[k], v, nv, QML_PTR_CAST(uint8_t *, dst) + (dst_off ? dst_off[k] : QML_CAST(uint64_t, k) * QML_ENC_PLAIN_CHUNK),
                         QML_ENC_PLAIN_CHUNK))
            return true;
        bad.store(k);
        return false;
    });
    if (bad.load() != UINT32_MAX)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INTEGRITY), "block %u piece %u (kind %u): tag mismatch", ad[bad.load()].block,
                             ad[bad.load()].piece, ad[bad.load()].kind);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_encrypt_list
//  in: dek; ad; src, n, count; dst; threads
// out: QML_OK, QML_ERR_SHORT_BUFFER, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_encrypt_list(const uint8_t dek[QML_DEK_BYTES], const qml_block_ad_t * ad, const void * const * src, const uint64_t * n,
                              uint32_t count, void * const * dst, int threads)
{
    for (uint32_t k = 0; k < count; k++)
        if (n[k] > QML_ENC_PLAIN_CHUNK)
            return QML_ERR_SHORT_BUFFER;
    const bool ok = parallel(count, threads, [&](uint32_t k) {
        uint8_t * d = QML_PTR_CAST(uint8_t *, dst[k]);
        return RAND_bytes(d, QML_AEAD_NONCE_BYTES) == 1 &&
               gcm(1, dek, d, &ad[k], sizeof ad[k], QML_PTR_CAST(const uint8_t *, src[k]), n[k], d + QML_AEAD_NONCE_BYTES, d + QML_AEAD_NONCE_BYTES + n[k]);
    });
    return ok ? QML_OK : qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "payload encryption failed");
}

//------------------------------------------------------------
//Func : qml_decrypt_list
//  in: dek; ad; src, n_enc, count; dst, dst_off; threads; crc (out)
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t qml_decrypt_list(const uint8_t dek[QML_DEK_BYTES], const qml_block_ad_t * ad, const void * const * src, const uint64_t * n_enc,
                              uint32_t count, void * dst, const uint64_t * dst_off, int threads, uint32_t * crc)
{
    std::atomic<uint32_t> bad { UINT32_MAX };
    parallel(count, threads, [&](uint32_t k) {
        if (crc)
            crc[k] = qml_cpu_ops()->crc32c(0, src[k], QML_CAST(size_t, n_enc[k]));
        const uint8_t * s = QML_PTR_CAST(const uint8_t *, src[k]);
        bool ok = n_enc[k] > QML_ENC_OVERHEAD && n_enc[k] - QML_ENC_OVERHEAD <= QML_ENC_PLAIN_CHUNK;
        if (ok)
        {
            const uint64_t n = n_enc[k] - QML_ENC_OVERHEAD;
            uint8_t tag[QML_AEAD_TAG_BYTES];
            memcpy(tag, s + QML_AEAD_NONCE_BYTES + n, sizeof tag);
            ok = gcm(0, dek, s, &ad[k], sizeof ad[k], s + QML_AEAD_NONCE_BYTES, n,
                     QML_PTR_CAST(uint8_t *, dst) + (dst_off ? dst_off[k] : QML_CAST(uint64_t, k) * QML_ENC_PLAIN_CHUNK), tag);
        }
        if (!ok)
            bad.store(k);
        return ok;
    });
    if (bad.load() != UINT32_MAX)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INTEGRITY), "block %u piece %u (kind %u): tag mismatch", ad[bad.load()].block,
                             ad[bad.load()].piece, ad[bad.load()].kind);
    return QML_OK;
}
