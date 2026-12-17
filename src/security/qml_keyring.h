// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// security/qml_keyring.h
//
// Encryption at rest for sessions with the encryption option (2026-10-05 policy: only those
// sessions; the others keep the plain path). AES-256-GCM (OpenSSL EVP).
//   key hierarchy : a KEK (key encryption key) wraps one DEK (data encryption key) per session;
//                   the wrapped DEK is a row of qml_session_key; deleting that row is
//                   crypto-erasure (every stored copy of the session's chunks becomes unreadable)
//   KEK source    : a file (32 raw bytes or 64 hex digits) through qml_kek_source_t; a key agent
//                   or an external KMS plugs into the same source table later
//   chunks        : a payload is cut into QML_ENC_PLAIN_CHUNK pieces, each stored as
//                   nonce(12) | ciphertext | tag(16), so a stored chunk is QML_ENC_CHUNK_BYTES
//                   (= the LMDB chunk); every chunk has its own random nonce and can be
//                   decrypted on its own thread
//   associated data of every chunk: owner_hash | session_version | seg_id | chunk index, so a
//   chunk moved to another session, segment, version or position fails the tag check. The model
//   and adapter fingerprints are checked by the QKVF header validation after decryption.
//   Token log / archive blocks (qml_token_block): seg_id 0, session_version = the block's first
//   position / archive sequence, adapter_fp[0] = 1 (log) / 2 (archive).

#ifndef QML_KEYRING_H
#define QML_KEYRING_H

#include "qml/qml_tenant.h"
#include "qml/qml_iskv.h"

#include <string>

QML_EXTERN_C_BEGIN

#define QML_BLOCK_AD_MAGIC        0x324B4251u   // "QBK2"
#define QML_BLOCK_CHUNK_HEADER    0u            // QKVF header and its extensions
#define QML_BLOCK_CHUNK_ROWS      1u            // rows of one piece of one identity block
#define QML_BLOCK_CHUNK_STATES    2u            // recurrent states (in pieces of at most QML_ENC_PLAIN_CHUNK)

#define QML_ENC_CHUNK_BYTES  (4u << 20)                                       // stored chunk
#define QML_ENC_OVERHEAD     (QML_AEAD_NONCE_BYTES + QML_AEAD_TAG_BYTES)      // 28 bytes per chunk
#define QML_ENC_PLAIN_CHUNK  (QML_ENC_CHUNK_BYTES - QML_ENC_OVERHEAD)         // plaintext per chunk

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_aead_ad_t
//associated data bound into every encrypted chunk
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;
    int64_t  session_version;
    uint32_t seg_id;           // I-SKV segment, 0 = QTF / archive rows
    uint32_t chunk_index;
    uint8_t  model_fp[QML_FINGERPRINT_SIZE];    // zero: checked by the QKVF header after decryption
    uint8_t  adapter_fp[QML_FINGERPRINT_SIZE];
} qml_aead_ad_t;

//------------------------------------------------------------
//Type : qml_block_ad_t
//associated data of a chunk of an identity-block segment (storage format 2): what the
//chunk is in the session (owner, version, block, piece, rows) and which model made it, not which segment holds it
//------------------------------------------------------------
typedef struct
{
    uint32_t magic;            // QML_BLOCK_AD_MAGIC
    uint32_t kind;             // QML_BLOCK_CHUNK_*
    uint64_t owner_hash;
    int64_t  session_version;
    uint32_t block;            // 256-position block (rows), 0 for the header, the state chunk's number (states)
    uint32_t piece;            // piece in the block (rows), 0 otherwise
    int32_t  row0;             // first position (rows), -1 otherwise
    uint32_t rows;             // positions (rows), bytes (header, states)
    uint8_t  model_fp[QML_FINGERPRINT_SIZE];
    uint8_t  adapter_fp[QML_FINGERPRINT_SIZE];
    uint8_t  desc_fp[32];      // qml_model_desc_t.fp (zero: none)
    uint8_t  token_digest[32]; // rows: the piece's chained token digest (QML_QKVF_FLAG_DIGESTS), zero otherwise
} qml_block_ad_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_aead_ad_t) == 88, "qml_aead_ad_t layout");
QML_STATIC_ASSERT(sizeof(qml_block_ad_t) == 168, "qml_block_ad_t layout");

//------------------------------------------------------------
//Type : qml_kek_source_t — where the KEK comes from (not packed: function table)
//------------------------------------------------------------
typedef struct
{
    // the KEK for kek_id (all zero = the current KEK); kek_id_out (may be NULL) gets its id
    qml_status_t (*get_kek)(void * user, const uint8_t kek_id[16], uint8_t kek[QML_KEK_BYTES], uint8_t kek_id_out[16]);
    void         (*close)(void * user);
    void *       user;
} qml_kek_source_t;

typedef struct qml_keyring qml_keyring_t;

//------------------------------------------------------------
//Func : qml_keyring_open_file
//KEK from a file: 32 raw bytes, or 64 hex digits (white space ignored); kek_id = the first 16
//bytes of SHA-256(KEK)
//  in: path — KEK file (should be readable by the engine user only); out (out) — keyring
// out: QML_OK, QML_ERR_IO, QML_ERR_FORMAT
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_open_file(const char * path, qml_keyring_t ** out);

//------------------------------------------------------------
//Type : qml_kek_pkcs11_t — a KEK source through a PKCS#11 HSM (qml_serve --kek-pkcs11-*, --kek-wrapped-file; 2026-12-02)
//------------------------------------------------------------
typedef struct
{
    const char * module;        // the HSM maker's PKCS#11 module (.so)
    const char * token;         // token label
    const char * pin_path;      // file with the token's user PIN
    const char * key;           // label of the AES key in the HSM that wraps the KEKs
    const char * wrapped_path;  // wrapped KEK file: first line the current KEK, then earlier ones (qml_keyring_pkcs11.cpp)
} qml_kek_pkcs11_t;

//------------------------------------------------------------
//Func : qml_keyring_open_pkcs11
//every line of the wrapped KEK file unwrapped by the HSM once at the start; the KEKs stay in locked memory
//  in: c — configuration; out (out) — keyring
// out: QML_OK, QML_ERR_IO (module, PIN, HSM call), QML_ERR_FORMAT (line), QML_ERR_NOT_FOUND (token / key),
//      QML_ERR_INTEGRITY (a KEK that does not match its id)
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_open_pkcs11(const qml_kek_pkcs11_t * c, qml_keyring_t ** out);

//------------------------------------------------------------
//Func : qml_keyring_new_pkcs11
//a new KEK from the HSM's random source, wrapped by the HSM's key (qml_serve --kek-new)
//  in: c — configuration (wrapped_path not used); line (out) — the wrapped file line
// out: QML_OK, HSM errors as qml_keyring_open_pkcs11
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_new_pkcs11(const qml_kek_pkcs11_t * c, std::string * line);

//------------------------------------------------------------
//Func : qml_keyring_open_source
//  in: src — KEK source (copied; src->close runs at qml_keyring_close); out (out) — keyring
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_keyring_open_source(const qml_kek_source_t * src, qml_keyring_t ** out);

//------------------------------------------------------------
//Func : qml_keyring_close
//  in: k — keyring (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_keyring_close(qml_keyring_t * k);

//------------------------------------------------------------
//Func : qml_keyring_new_key
//generates a DEK for a session and wraps it with the current KEK (associated data owner_hash +
//key_version, so a wrapped DEK cannot be moved to another session)
//  in: k — keyring; owner_hash — session; key (out) — row to store; dek (out) — plaintext DEK
// out: QML_OK, QML_ERR_IO (random source / KEK)
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_new_key(qml_keyring_t * k, uint64_t owner_hash, qml_session_key_t * key, uint8_t dek[QML_DEK_BYTES]);

//------------------------------------------------------------
//Func : qml_keyring_unwrap
//  in: k — keyring; key — stored row; dek (out)
// out: QML_OK, QML_ERR_INTEGRITY (wrong KEK / altered row), QML_ERR_DENIED (revoked)
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_unwrap(qml_keyring_t * k, const qml_session_key_t * key, uint8_t dek[QML_DEK_BYTES]);

//------------------------------------------------------------
//Func : qml_keyring_rewrap_key
//a stored DEK row wrapped by an older KEK is wrapped again by the current KEK (same DEK, same key_version)
//  in: k — keyring; key (in/out) — row; changed (out) — 1 when it was rewrapped, 0 when it already used the current KEK
// out: QML_OK, QML_ERR_DENIED (its KEK is not available / revoked row), QML_ERR_INTEGRITY, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_rewrap_key(qml_keyring_t * k, qml_session_key_t * key, int * changed);

//------------------------------------------------------------
//Func : qml_enc_size
//  in: plain — payload bytes
// out: stored bytes (each started QML_ENC_PLAIN_CHUNK adds QML_ENC_OVERHEAD)
//------------------------------------------------------------
QML_API uint64_t qml_enc_size(uint64_t plain);

//------------------------------------------------------------
//Func : qml_runner_size
//  in: stored — stored bytes
// out: payload bytes, 0 when stored is not a valid size
//------------------------------------------------------------
QML_API uint64_t qml_runner_size(uint64_t stored);

//------------------------------------------------------------
//Func : qml_encrypt_chunk
//one chunk: nonce(12, random) | ciphertext(n) | tag(16)
//  in: dek; ad; src, n — plaintext (n <= QML_ENC_PLAIN_CHUNK); dst, dst_bytes (>= n + 28)
// out: QML_OK, QML_ERR_SHORT_BUFFER, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_encrypt_chunk(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, const void * src, uint64_t n,
                               void * dst, uint64_t dst_bytes);

//------------------------------------------------------------
//Func : qml_decrypt_chunk
//  in: dek; ad (must equal the encryption's); src, n_enc — stored chunk; dst, dst_bytes
// out: QML_OK, QML_ERR_INTEGRITY (tag mismatch), QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
QML_API qml_status_t qml_decrypt_chunk(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, const void * src, uint64_t n_enc,
                               void * dst, uint64_t dst_bytes);

//------------------------------------------------------------
//Func : qml_encrypt_payload
//a whole payload, chunk i with ad->chunk_index = i, chunks split across threads
//  in: dek; ad — base (chunk_index ignored); src, n; dst, dst_bytes (>= qml_enc_size(n)); threads
// out: QML_OK, QML_ERR_SHORT_BUFFER, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_encrypt_payload(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, const void * src, uint64_t n,
                                 void * dst, uint64_t dst_bytes, int threads);

//------------------------------------------------------------
//Func : qml_decrypt_chunks
//stored chunks first, first + 1, ... (each QML_ENC_CHUNK_BYTES except a last shorter one) into
//their plaintext places, split across threads
//  in: dek; ad — base; first — index of src[0]; src — chunk pointers; n_enc — their sizes; count
//  in: dst — plaintext of chunk `first` (chunk k lands at dst + k * QML_ENC_PLAIN_CHUNK); threads
//  in: crc (out) — NULL, or per chunk the CRC-32C running state of its stored bytes started from 0 (computed by the
//      thread that decrypts it: a blob read's CRC joined in order with qml_cpu_crc32c_combine)
// out: QML_OK, QML_ERR_INTEGRITY (any chunk)
//------------------------------------------------------------
QML_API qml_status_t qml_decrypt_chunks(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, uint32_t first,
                                const void * const * src, const uint64_t * n_enc, uint32_t count, void * dst, int threads,
                                uint32_t * crc = nullptr);

//------------------------------------------------------------
//MAC of sessions without the encryption option: AES-256 GMAC per stored chunk
//(QML_ENC_CHUNK_BYTES, the LMDB chunk), key derived from the KEK, IV = segment nonce (8 random bytes) |
//chunk index, associated data = qml_aead_ad_t of the chunk with adapter_fp[0] = 3 and the payload size
//------------------------------------------------------------
#define QML_MAC_KEY_BYTES   32
#define QML_MAC_TAG_BYTES   16
#define QML_MAC_NONCE_BYTES 8

//------------------------------------------------------------
//Func : qml_keyring_derive
//a key for one purpose: HKDF-SHA256(KEK, salt)
//  in: k — keyring; salt — purpose label; kek_id — the KEK wanted (NULL or all zero = the current one)
//  in: key (out, 32 bytes); kek_id_out (out, may be NULL) — id of the KEK used
// out: QML_OK, QML_ERR_DENIED (that KEK is not available), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_derive(qml_keyring_t * k, const char * salt, const uint8_t kek_id[16], uint8_t key[32], uint8_t kek_id_out[16]);

//------------------------------------------------------------
//Func : qml_keyring_mac_key
//the session MAC key: HKDF-SHA256(KEK, salt "qml-session-mac-v1")
//  in: k — keyring; kek_id — the KEK wanted (NULL or all zero = the current one)
//  in: key (out); kek_id_out (out, may be NULL) — id of the KEK used
// out: QML_OK, QML_ERR_DENIED (that KEK is not available), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_keyring_mac_key(qml_keyring_t * k, const uint8_t kek_id[16], uint8_t key[QML_MAC_KEY_BYTES], uint8_t kek_id_out[16]);

//------------------------------------------------------------
//Func : qml_mac_chunks
//tags of stored chunks first, first + 1, ..., split across threads
//  in: key; ad — base (chunk_index set per chunk); nonce — the segment's; first — index of src[0]
//  in: src — chunk pointers; n — their sizes; count; tags (out) — count x QML_MAC_TAG_BYTES; threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_mac_chunks(const uint8_t key[QML_MAC_KEY_BYTES], const qml_aead_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                            uint32_t first, const void * const * src, const uint64_t * n, uint32_t count, uint8_t * tags,
                            int threads);

//------------------------------------------------------------
//Func : qml_block_iv
//the 32-bit IV part of a format-2 chunk (with the record's 8-byte nonce under the session MAC key; unique per chunk of a
//segment): block << 8 | piece (rows), 0xFFFFFFFF (header), 0xFFFFFF00 | number (states)
//  in: ad
// out: the value
//------------------------------------------------------------
uint32_t qml_block_iv(const qml_block_ad_t * ad);

//------------------------------------------------------------
//Func : qml_mac_list
//GMAC tags of format-2 chunks, each with its own associated data (IV = nonce | qml_block_iv), split across threads
//  in: key; ad — per chunk; nonce — the segment record's; src, n, count; tags (out) — count x QML_MAC_TAG_BYTES; threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_mac_list(const uint8_t key[QML_MAC_KEY_BYTES], const qml_block_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                          const void * const * src, const uint64_t * n, uint32_t count, uint8_t * tags, int threads);

//------------------------------------------------------------
//Type : qml_iov_t — one stored piece of a chunk: a chunk that crosses a blob record boundary arrives as two or more
//       pieces (LMDB keeps every piece mapped until its read ends), read where it lies instead of assembled in a copy
//------------------------------------------------------------
typedef struct
{
    const void * p;
    uint64_t     n;
} qml_iov_t;

//------------------------------------------------------------
//Func : qml_mac_chunks_iov
//as qml_mac_chunks with each chunk given as pieces: chunk k is iov[iov0[k]] .. iov[iov0[k + 1] - 1] in order
//  in: key; ad; nonce; first; iov, iov0 — count + 1 entries; count; tags (out); threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_mac_chunks_iov(const uint8_t key[QML_MAC_KEY_BYTES], const qml_aead_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                                uint32_t first, const qml_iov_t * iov, const uint32_t * iov0, uint32_t count, uint8_t * tags, int threads);

//------------------------------------------------------------
//Func : qml_mac_list_iov
//as qml_mac_list with each chunk given as pieces (as qml_mac_chunks_iov)
//  in: key; ad — per chunk; nonce; iov, iov0, count; tags (out); threads
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_mac_list_iov(const uint8_t key[QML_MAC_KEY_BYTES], const qml_block_ad_t * ad, const uint8_t nonce[QML_MAC_NONCE_BYTES],
                              const qml_iov_t * iov, const uint32_t * iov0, uint32_t count, uint8_t * tags, int threads);

//------------------------------------------------------------
//Func : qml_decrypt_chunks_iov
//as qml_decrypt_chunks with each stored chunk given as pieces (nonce, ciphertext and tag may be cut anywhere)
//  in: dek; ad; first; iov, iov0, count; dst; threads; crc (out, may be NULL) — CRC-32C of each stored chunk
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
QML_API qml_status_t qml_decrypt_chunks_iov(const uint8_t dek[QML_DEK_BYTES], const qml_aead_ad_t * ad, uint32_t first, const qml_iov_t * iov,
                                    const uint32_t * iov0, uint32_t count, void * dst, int threads, uint32_t * crc);

//------------------------------------------------------------
//Func : qml_decrypt_list_iov
//as qml_decrypt_list with each stored chunk given as pieces
//  in: dek; ad — per chunk; iov, iov0, count; dst, dst_off; threads; crc (out, may be NULL)
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
QML_API qml_status_t qml_decrypt_list_iov(const uint8_t dek[QML_DEK_BYTES], const qml_block_ad_t * ad, const qml_iov_t * iov, const uint32_t * iov0,
                                  uint32_t count, void * dst, const uint64_t * dst_off, int threads, uint32_t * crc);

//------------------------------------------------------------
//Func : qml_encrypt_list
//format-2 chunks encrypted (AES-256-GCM, random nonce each: nonce | ciphertext | tag), each with its own associated data
//  in: dek; ad — per chunk; src, n — plaintext chunks (each at most QML_ENC_PLAIN_CHUNK); count; dst — per chunk, n +
//      QML_ENC_OVERHEAD bytes each; threads
// out: QML_OK, QML_ERR_SHORT_BUFFER, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_encrypt_list(const uint8_t dek[QML_DEK_BYTES], const qml_block_ad_t * ad, const void * const * src, const uint64_t * n,
                              uint32_t count, void * const * dst, int threads);

//------------------------------------------------------------
//Func : qml_decrypt_list
//format-2 chunks decrypted; chunk k's plaintext at dst + dst_off[k] (dst_off NULL: dst + k * QML_ENC_PLAIN_CHUNK)
//  in: dek; ad — per chunk; src, n_enc, count; dst, dst_off; threads; crc (out, may be NULL) — CRC-32C of each stored chunk
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
QML_API qml_status_t qml_decrypt_list(const uint8_t dek[QML_DEK_BYTES], const qml_block_ad_t * ad, const void * const * src, const uint64_t * n_enc,
                              uint32_t count, void * dst, const uint64_t * dst_off, int threads, uint32_t * crc);

QML_EXTERN_C_END

#endif // QML_KEYRING_H
