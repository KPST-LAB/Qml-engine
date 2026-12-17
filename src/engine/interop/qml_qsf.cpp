// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/interop/qml_qsf.cpp — QSF write / read (include/qml/qml_qsf.h)

#include "qml/qml_qsf.h"
#include "qml/qml_qkvf.h"
#include "qml/qml_store.h"
#include "qml/qml_tenant.h"
#include "security/qml_keyring.h"
#include "common/qml_common.h"
#include "store/qml_token_rec_v1.h"

#include <openssl/crypto.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace
{
const uint16_t k_abi = 2;     // 2: int64 turn numbers (24-byte token rows, 152-byte segment rows); 1 is read (converted)

//------------------------------------------------------------
//Type : section_t — one section being written / read
//------------------------------------------------------------
struct section_t
{
    uint16_t             type = 0;
    std::vector<uint8_t> data;
};

//------------------------------------------------------------
//Func : section_ad
//associated data of an encrypted section: owner, section type in session_version, adapter_fp[0] = 3
//  in: owner_hash; type
// out: associated data
//------------------------------------------------------------
qml_aead_ad_t section_ad(uint64_t owner_hash, uint16_t type)
{
    qml_aead_ad_t ad;
    memset(&ad, 0, sizeof ad);
    ad.owner_hash = owner_hash;
    ad.session_version = type;
    ad.adapter_fp[0] = 3;
    return ad;
}

//------------------------------------------------------------
//Func : put_bytes
//  in: v — section; p, n — bytes appended
// out: none
//------------------------------------------------------------
void put_bytes(std::vector<uint8_t> & v, const void * p, size_t n)
{
    v.insert(v.end(), QML_PTR_CAST(const uint8_t *, p), QML_PTR_CAST(const uint8_t *, p) + n);
}

//------------------------------------------------------------
//Func : crc_of
//  in: h — header (crc field ignored); secs, n — section table
// out: header CRC-32C
//------------------------------------------------------------
uint32_t crc_of(const qml_qsf_header_t & h, const qml_qsf_section_t * secs, uint32_t n)
{
    qml_qsf_header_t c = h;
    c.header_crc32 = 0;
    uint32_t crc = qml_crc32c(0, &c, sizeof c);
    return qml_crc32c(crc, secs, sizeof(qml_qsf_section_t) * n);
}

//------------------------------------------------------------
//Func : decrypt_section
//  in: dek; owner_hash; type; data — encrypted (replaced by plaintext)
// out: QML_OK, QML_ERR_INTEGRITY, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t decrypt_section(const uint8_t * dek, uint64_t owner_hash, uint16_t type, std::vector<uint8_t> & data)
{
    const uint64_t plain = qml_runner_size(data.size());
    if (!plain && !data.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "QSF section %u: bad encrypted size", type);
    const uint32_t chunks = QML_CAST(uint32_t, (data.size() + QML_ENC_CHUNK_BYTES - 1) / QML_ENC_CHUNK_BYTES);
    std::vector<const void *> ptr(chunks);
    std::vector<uint64_t> len(chunks);
    for (uint32_t i = 0; i < chunks; i++)
    {
        ptr[i] = data.data() + QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES;
        len[i] = std::min<uint64_t>(QML_ENC_CHUNK_BYTES, data.size() - QML_CAST(uint64_t, i) * QML_ENC_CHUNK_BYTES);
    }
    std::vector<uint8_t> out(QML_CAST(size_t, chunks) * QML_ENC_PLAIN_CHUNK);
    const qml_aead_ad_t ad = section_ad(owner_hash, type);
    qml_status_t r = qml_decrypt_chunks(dek, &ad, 0, ptr.data(), len.data(), chunks, out.data(), 4);
    if (r != QML_OK)
        return r;
    out.resize(plain);
    data.swap(out);
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_qsf_write
//  in: store; id; with_kv; model_fp, vocab_fp; path
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_qsf_write(qml_store_t * store, const qml_identity_t * id_in, int with_kv, const uint8_t * model_fp,
                           const uint8_t * vocab_fp, const char * path)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    qml_session_meta_t meta;
    qml_status_t r = store->ops->session_get(store, &id, &meta);
    if (r != QML_OK)
        return r;
    std::vector<section_t> secs;
    section_t s_meta;
    s_meta.type = QML_QSF_SEC_META;
    put_bytes(s_meta.data, &meta, sizeof meta);
    secs.push_back(std::move(s_meta));
    qml_token_rec_t * rows = nullptr;
    size_t n = 0;
    if ((r = store->ops->log_read(store, &id, &rows, &n)) != QML_OK)
        return r;
    section_t s_live;
    s_live.type = QML_QSF_SEC_QTF_LIVE;
    put_bytes(s_live.data, rows, n * sizeof *rows);
    free(rows);
    secs.push_back(std::move(s_live));
    if ((r = store->ops->archive_read(store, &id, &rows, &n)) != QML_OK)
        return r;
    section_t s_arch;
    s_arch.type = QML_QSF_SEC_QTF_ARCHIVE;
    put_bytes(s_arch.data, rows, n * sizeof *rows);
    free(rows);
    secs.push_back(std::move(s_arch));
    uint16_t flags = 0;
    if (with_kv)
    {
        qml_iskv_chain_t ch;
        memset(&ch, 0, sizeof ch);
        store->ops->seg_chain(store, id.hash, &ch);
        uint32_t k = 0;
        qml_iskv_chain_upto(&ch, UINT32_MAX, &k);              // the contiguous chain a restore would use
        section_t s_idx, s_data;
        s_idx.type = QML_QSF_SEC_ISKV_INDEX;
        s_data.type = QML_QSF_SEC_ISKV_DATA;
        for (uint32_t i = 0; i < k && r == QML_OK; i++)
        {
            qml_iskv_segment_t row;
            void * buf = nullptr;
            r = store->ops->seg_get(store, &ch.segs[i].key, &row, &buf);
            if (r == QML_OK)
            {
                const qml_qkvf_header_t * h = QML_PTR_CAST(const qml_qkvf_header_t *, buf);
                row.payload_bytes = sizeof *h + h->payload_bytes;      // plaintext image size in this file
                put_bytes(s_idx.data, &row, sizeof row);
                put_bytes(s_data.data, buf, row.payload_bytes);
            }
            free(buf);
        }
        free(ch.segs);
        if (r != QML_OK)
            return r;
        if (!s_idx.data.empty())
        {
            secs.push_back(std::move(s_idx));
            secs.push_back(std::move(s_data));
            flags |= QML_QSF_F_HAS_KV;
        }
    }
    // a session with the encryption option: every section encrypted, the wrapped DEK in KEYREF
    uint8_t dek[32];
    int encrypted = 0;
    if ((r = store->ops->session_dek(store, id.hash, dek, &encrypted)) != QML_OK)
        return r;
    if (encrypted)
    {
        for (section_t & sc : secs)
        {
            std::vector<uint8_t> enc(qml_enc_size(sc.data.size()));
            const qml_aead_ad_t ad = section_ad(id.hash, sc.type);
            r = qml_encrypt_payload(dek, &ad, sc.data.data(), sc.data.size(), enc.data(), enc.size(), 4);
            if (r != QML_OK)
                break;
            OPENSSL_cleanse(sc.data.data(), sc.data.size());
            sc.data.swap(enc);
        }
        OPENSSL_cleanse(dek, sizeof dek);
        if (r != QML_OK)
            return r;
        section_t s_key;
        s_key.type = QML_QSF_SEC_KEYREF;
        qml_session_key_t key;
        if ((r = store->ops->key_get(store, id.hash, &key)) != QML_OK)
            return r;
        put_bytes(s_key.data, &key, sizeof key);
        secs.push_back(std::move(s_key));
        flags |= QML_QSF_F_ENCRYPTED;
    }
    // layout: header, section table, payloads (64-byte aligned)
    qml_qsf_header_t h;
    memset(&h, 0, sizeof h);
    h.magic = QML_QSF_MAGIC;
    h.abi_version = k_abi;
    h.flags = flags;
    h.session_version = meta.version;
    h.created_us = std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::system_clock::now().time_since_epoch()).count();
    h.n_sections = QML_CAST(uint32_t, secs.size());
    h.id = id;
    if (model_fp)
        memcpy(h.model_fp, model_fp, 32);
    if (vocab_fp)
        memcpy(h.vocab_fp, vocab_fp, 32);
    std::vector<qml_qsf_section_t> table(secs.size());
    uint64_t off = sizeof h + sizeof(qml_qsf_section_t) * secs.size();
    for (size_t i = 0; i < secs.size(); i++)
    {
        off = (off + QML_QSF_ALIGN - 1) / QML_QSF_ALIGN * QML_QSF_ALIGN;
        memset(&table[i], 0, sizeof table[i]);
        table[i].offset = off;
        table[i].n_bytes = secs[i].data.size();
        table[i].crc32 = qml_crc32c(0, secs[i].data.data(), secs[i].data.size());
        table[i].type = secs[i].type;
        table[i].flags = (flags & QML_QSF_F_ENCRYPTED) && secs[i].type != QML_QSF_SEC_KEYREF ? QML_QSF_F_ENCRYPTED : 0;
        off += secs[i].data.size();
    }
    h.header_crc32 = crc_of(h, table.data(), QML_CAST(uint32_t, table.size()));
    const std::string tmp = std::string(path) + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "QSF %s: cannot create", tmp.c_str());
    bool ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(table.data(), sizeof(qml_qsf_section_t), table.size(), f) == table.size();
    for (size_t i = 0; ok && i < secs.size(); i++)
    {
        const long pad = QML_CAST(long, table[i].offset) - ftell(f);
        static const uint8_t zero[QML_QSF_ALIGN] = { 0 };
        ok = pad >= 0 && pad < QML_QSF_ALIGN && fwrite(zero, 1, QML_CAST(size_t, pad), f) == QML_CAST(size_t, pad) &&
             (secs[i].data.empty() || fwrite(secs[i].data.data(), 1, secs[i].data.size(), f) == secs[i].data.size());
    }
    ok = fflush(f) == 0 && fsync(fileno(f)) == 0 && ok;
    fclose(f);
    if (!ok || rename(tmp.c_str(), path) != 0)
    {
        unlink(tmp.c_str());
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "QSF %s: write failed", path);
    }
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Func : from_abi1
//sections of a QSF of abi 1 (before 2026-10-11: uint16 turn numbers) in the current row forms: token rows 16 -> 24
//bytes, segment index rows 136 -> 152 bytes (store/qml_token_rec_v1.h)
//  in: sec — sections by type (plaintext), rewritten in place
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t from_abi1(std::unordered_map<uint16_t, std::vector<uint8_t>> & sec)
{
    for (uint16_t ty : { QML_CAST(uint16_t, QML_QSF_SEC_QTF_LIVE), QML_CAST(uint16_t, QML_QSF_SEC_QTF_ARCHIVE) })
    {
        auto & d = sec[ty];
        if (d.size() % sizeof(qml_token_rec_v1_t))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "QSF abi 1: token rows of %zu bytes", d.size());
        const size_t n = d.size() / sizeof(qml_token_rec_v1_t);
        std::vector<uint8_t> v(n * sizeof(qml_token_rec_t));
        std::vector<qml_token_rec_t> rows(n);
        qml_token_rec_from_v1(d.data(), n, rows.data());
        if (n)
            memcpy(v.data(), rows.data(), v.size());
        d.swap(v);
    }
    auto it = sec.find(QML_QSF_SEC_ISKV_INDEX);
    if (it != sec.end() && it->second.size() % sizeof(qml_iskv_segment_v1_t) == 0)
    {
        const size_t n = it->second.size() / sizeof(qml_iskv_segment_v1_t);
        std::vector<uint8_t> v(n * sizeof(qml_iskv_segment_t));
        for (size_t i = 0; i < n; i++)
        {
            qml_iskv_segment_t g;
            qml_iskv_segment_from_v1(it->second.data() + i * sizeof(qml_iskv_segment_v1_t), &g);
            memcpy(v.data() + i * sizeof g, &g, sizeof g);
        }
        it->second.swap(v);
    }
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_qsf_read
//  in: store; path; dest; model_fp, vocab_fp; n_vocab; out_id (out)
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_INTEGRITY, QML_ERR_MISMATCH, QML_ERR_STATE, store errors
//------------------------------------------------------------
qml_status_t qml_qsf_read(qml_store_t * store, const char * path, const qml_identity_t * dest, const uint8_t * model_fp,
                          const uint8_t * vocab_fp, uint32_t n_vocab, qml_identity_t * out_id)
{
    FILE * f = fopen(path, "rb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "QSF %s: cannot open", path);
    struct stat fst;
    const uint64_t file_bytes = fstat(fileno(f), &fst) == 0 ? QML_CAST(uint64_t, fst.st_size) : 0;
    qml_qsf_header_t h;
    std::vector<qml_qsf_section_t> table;
    bool ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == QML_QSF_MAGIC && (h.abi_version == k_abi || h.abi_version == 1) &&
              h.n_sections <= 64;
    if (ok)
    {
        table.resize(h.n_sections);
        ok = fread(table.data(), sizeof(qml_qsf_section_t), table.size(), f) == table.size() &&
             crc_of(h, table.data(), h.n_sections) == h.header_crc32;
    }
    std::unordered_map<uint16_t, std::vector<uint8_t>> sec;
    for (size_t i = 0; ok && i < table.size(); i++)
    {
        // a section inside the file (its size from the file is not trusted before this: an allocation of any size)
        ok = table[i].offset <= file_bytes && table[i].n_bytes <= file_bytes - table[i].offset;
        if (!ok)
            break;
        std::vector<uint8_t> d(table[i].n_bytes);
        ok = fseek(f, QML_CAST(long, table[i].offset), SEEK_SET) == 0 && (d.empty() || fread(d.data(), 1, d.size(), f) == d.size()) &&
             qml_crc32c(0, d.data(), d.size()) == table[i].crc32;
        sec[table[i].type].swap(d);
    }
    fclose(f);
    if (!ok)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_INTEGRITY), "QSF %s: bad header, section table or CRC", path);
    if (vocab_fp && memcmp(vocab_fp, h.vocab_fp, 32) != 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_MISMATCH), "QSF %s: token rows of another tokenizer", path);
    qml_status_t r;
    const bool encrypted = (h.flags & QML_QSF_F_ENCRYPTED) != 0;
    if (encrypted)
    {
        // the export's DEK (wrapped by the KEK, bound to the source owner) opens the sections
        auto kr = sec.find(QML_QSF_SEC_KEYREF);
        if (kr == sec.end() || kr->second.size() != sizeof(qml_session_key_t))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "QSF %s: encrypted without a key", path);
        qml_session_key_t key;
        memcpy(&key, kr->second.data(), sizeof key);
        uint8_t dek[32];
        if ((r = store->ops->key_unwrap(store, &key, dek)) != QML_OK)
            return r;
        for (auto & kv : sec)
            if (kv.first != QML_QSF_SEC_KEYREF && (r = decrypt_section(dek, h.id.hash, kv.first, kv.second)) != QML_OK)
                break;
        OPENSSL_cleanse(dek, sizeof dek);
        if (r != QML_OK)
            return r;
    }
    if (h.abi_version == 1 && (r = from_abi1(sec)) != QML_OK)
        return r;
    if (!sec.count(QML_QSF_SEC_META) || sec[QML_QSF_SEC_META].size() != sizeof(qml_session_meta_t) ||
        sec[QML_QSF_SEC_QTF_LIVE].size() % sizeof(qml_token_rec_t) || sec[QML_QSF_SEC_QTF_ARCHIVE].size() % sizeof(qml_token_rec_t))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "QSF %s: missing or malformed sections", path);
    for (uint16_t ty : { QML_CAST(uint16_t, QML_QSF_SEC_QTF_LIVE), QML_CAST(uint16_t, QML_QSF_SEC_QTF_ARCHIVE) })
    {
        const auto & rs = sec[ty];
        for (size_t k = 0; n_vocab && k + sizeof(qml_token_rec_t) <= rs.size(); k += sizeof(qml_token_rec_t))
        {
            qml_token_rec_t t;
            memcpy(&t, rs.data() + k, sizeof t);
            if (t.token_id < 0 || QML_CAST(uint32_t, t.token_id) >= n_vocab)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "QSF %s: token id %d outside the vocabulary (%u)",
                                     path, t.token_id, n_vocab);
        }
    }
    qml_session_meta_t meta;
    memcpy(&meta, sec[QML_QSF_SEC_META].data(), sizeof meta);
    qml_identity_t id = dest ? *dest : h.id;
    id.hash = qml_identity_hash(&id);
    if (out_id)
        *out_id = id;
    // the destination: a new row, or an empty one
    qml_session_meta_t cur;
    if (store->ops->session_get(store, &id, &cur) == QML_OK && cur.n_tokens > 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_STATE), "QSF import: session %s already holds tokens", id.session_id);
    if ((r = store->ops->session_ensure(store, &id)) != QML_OK)
        return r;
    int64_t epoch = 0;
    if ((r = store->ops->session_lock(store, &id, store->params.node_id, getpid(), &epoch)) != QML_OK)
        return r;
    if (encrypted)
    {
        qml_session_meta_t m2;
        r = store->ops->session_get(store, &id, &m2);
        if (r == QML_OK && !m2.encrypted)
            r = store->ops->session_encrypt(store, &id);     // a new DEK: the store re-encrypts what follows
    }
    const auto & live = sec[QML_QSF_SEC_QTF_LIVE];
    const auto & arch = sec[QML_QSF_SEC_QTF_ARCHIVE];
    if (r == QML_OK && !live.empty())
        r = store->ops->log_append(store, &id, epoch, QML_PTR_CAST(const qml_token_rec_t *, live.data()), live.size() / sizeof(qml_token_rec_t));
    if (r == QML_OK && !arch.empty())
        r = store->ops->archive_append(store, &id, epoch, QML_PTR_CAST(const qml_token_rec_t *, arch.data()),
                                       arch.size() / sizeof(qml_token_rec_t));
    if (r == QML_OK && (meta.chat_fixed_day || meta.chat_last_day))
        r = store->ops->session_set_date(store, &id, epoch, meta.chat_fixed_day, meta.chat_last_day);
    // the token rows came under the file's tokenizer (checked against the engine's above when given): the session keeps it
    static const uint8_t k_zero[32] = {};
    if (r == QML_OK && memcmp(h.vocab_fp, k_zero, 32) != 0 && store->ops->session_set_vocab)
        r = store->ops->session_set_vocab(store, &id, epoch, h.vocab_fp);
    // KV: only for the same model; segments re-keyed to the destination
    const bool kv = (h.flags & QML_QSF_F_HAS_KV) && model_fp && !memcmp(model_fp, h.model_fp, 32) &&
                    sec.count(QML_QSF_SEC_ISKV_INDEX) && sec[QML_QSF_SEC_ISKV_INDEX].size() % sizeof(qml_iskv_segment_t) == 0;
    if (r == QML_OK && kv)
    {
        const auto & idx = sec[QML_QSF_SEC_ISKV_INDEX];
        const auto & data = sec[QML_QSF_SEC_ISKV_DATA];
        const size_t ns = idx.size() / sizeof(qml_iskv_segment_t);
        uint64_t off = 0;
        uint32_t prev_new = 0;
        for (size_t i = 0; r == QML_OK && i < ns; i++)
        {
            qml_iskv_segment_t g;
            memcpy(&g, idx.data() + i * sizeof g, sizeof g);
            // the image: inside the data (no overflow in the bound), at least a header, the size its header gives
            qml_qkvf_header_t qh;
            if (g.payload_bytes > data.size() - off || g.payload_bytes < sizeof qh)
            {
                r = qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "QSF %s: KV data shorter than its index", path);
                break;
            }
            memcpy(&qh, data.data() + off, sizeof qh);
            if (qh.magic != QML_QKVF_MAGIC || qh.payload_bytes != g.payload_bytes - sizeof qh)
            {
                r = qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "QSF %s: KV image of %llu bytes, its header says %llu",
                                  path, QML_CAST(unsigned long long, g.payload_bytes), QML_CAST(unsigned long long, qh.payload_bytes));
                break;
            }
            std::vector<uint8_t> img(data.begin() + QML_CAST(long, off), data.begin() + QML_CAST(long, off + g.payload_bytes));
            off += g.payload_bytes;
            (QML_PTR_CAST(qml_qkvf_header_t *, img.data()))->owner_hash = id.hash;
            qml_iskv_segment_t n;
            memset(&n, 0, sizeof n);
            n.key.owner_hash = id.hash;
            n.kind = g.kind;
            n.pos0 = g.pos0;
            n.n_tokens = g.n_tokens;
            n.turn_first = g.turn_first;
            n.turn_last = g.turn_last;
            n.session_version = g.session_version;
            memcpy(n.qtf_digest, g.qtf_digest, sizeof n.qtf_digest);
            if (g.kind != QML_SEG_CHECKPOINT && prev_new)
            {
                n.parent.owner_hash = id.hash;
                n.parent.seg_id = prev_new;
            }
            r = store->ops->seg_put(store, epoch, &n, img.data());
            prev_new = n.key.seg_id;
        }
        if (r != QML_OK)
            qml_log(QML_LOG_WARN, "interop", "QSF %s: KV not imported (%s): restores rebuild from the rows", path,
                    qml_last_error_detail());
        r = QML_OK;                                         // the rows are complete without the KV
    }
    store->ops->session_unlock(store, &id, epoch);
    return r;
}
