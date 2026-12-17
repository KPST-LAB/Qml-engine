// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/lmdb/qml_lmdb_store.cpp — LMDB blob backend (segment payloads).
//
// Records of one segment, key "<owner 16 hex>.<seg 8 hex>#NNNNNN":
//   #000000  lmdb_head_t: payload bytes, chunk count, CRC-32C of the payload
//   #000001… payload in 4 MiB chunks
// A put writes the head and all chunks in one write transaction, so a
// reader sees either the old or the new segment. Chunks whose bytes did not
// change are not rewritten. A get copies the data out and closes the read
// transaction before returning (no GPU upload under a read txn). MDB_MAP_FULL
// is reported as QML_ERR_QUOTA; the facade evicts and retries.

#include "store/lmdb/qml_lmdb_store.h"
#include "security/qml_secret.h"
#include "store/lmdb/qml_lmdb_keys.h"
#include "common/qml_common.h"

#include <sys/mman.h>
#include <lmdb.h>

#include <algorithm>
#include <unordered_map>
#include <unistd.h>
#include <shared_mutex>
#include <mutex>
#include <dirent.h>
#include <fcntl.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace
{
const uint64_t k_chunk = 4ull << 20;
std::atomic<uint64_t> g_written{ 0 }, g_skipped{ 0 };

QML_PACK_BEGIN
//------------------------------------------------------------
//Type : lmdb_head_t — record #000000 of a segment
//------------------------------------------------------------
typedef struct
{
    uint32_t magic;          // "QSEG"
    uint32_t crc32c;         // of the payload
    uint64_t bytes;
    uint32_t n_chunks;
    uint32_t reserved;
} lmdb_head_t;
QML_PACK_END

const uint32_t k_head_magic = 0x47455351u;

//------------------------------------------------------------
//Func : rec_key
//  in: key — segment; chunk — record index (0 = head)
// out: LMDB key text
//------------------------------------------------------------
std::string rec_key(const qml_seg_key_t * key, uint32_t chunk)
{
    char b[48];
    snprintf(b, sizeof b, QML_LMDB_REC_KEY_FMT, QML_CAST(unsigned long long, key->owner_hash), key->seg_id, chunk);
    return b;
}

//------------------------------------------------------------
//Func : seg_prefix
//  in: key — segment
// out: "<owner>.<seg>#" prefix shared by its records
//------------------------------------------------------------
std::string seg_prefix(const qml_seg_key_t * key)
{
    std::string k = rec_key(key, 0);
    return k.substr(0, k.size() - QML_LMDB_REC_INDEX_DIGITS);
}

//------------------------------------------------------------
//Func : lm_err
//  in: rc — LMDB code; what — operation
// out: QML_ERR_QUOTA for MDB_MAP_FULL, QML_ERR_IO otherwise (detail set)
//------------------------------------------------------------
qml_status_t lm_err(int rc, const char * what)
{
    uint32_t code = rc == MDB_MAP_FULL ? QML_E_QUOTA : QML_E_IO;
    return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, code), "lmdb %s: %s", what, mdb_strerror(rc));
}

//------------------------------------------------------------
//Func : del_records
//deletes the head and every chunk of a segment inside a write txn
//  in: txn, dbi — open write transaction; key — segment
// out: MDB_SUCCESS or an LMDB error
//------------------------------------------------------------
int del_records(MDB_txn * txn, MDB_dbi dbi, const qml_seg_key_t * key)
{
    MDB_cursor * c;
    int rc = mdb_cursor_open(txn, dbi, &c);
    if (rc)
        return rc;
    std::string pre = seg_prefix(key);
    for (;;)
    {
        MDB_val k = { pre.size(), QML_PTR_CAST(void *, pre.data()) }, v;
        rc = mdb_cursor_get(c, &k, &v, MDB_SET_RANGE);
        if (rc || k.mv_size < pre.size() || memcmp(k.mv_data, pre.data(), pre.size()) != 0)
            break;
        if ((rc = mdb_cursor_del(c, 0)))
            break;
    }
    mdb_cursor_close(c);
    return rc == MDB_NOTFOUND ? MDB_SUCCESS : rc;
}

//------------------------------------------------------------
//Func : drop_pages
//payload bytes read through the environment's map leave the process again: the map is read-only and file-backed, so
//the pages stay in the page cache and only the process's mapping of them goes (a restore of every session otherwise
//left each session file mapped whole: RssFile 105 GB after 360 s of 16 long sessions, H200 2026-11-28)
//  in: p, n — bytes inside the map (the whole pages inside them are dropped)
//------------------------------------------------------------
void drop_pages(const void * p, size_t n)
{
    static const uintptr_t k_page = QML_CAST(uintptr_t, sysconf(_SC_PAGESIZE));
    const uintptr_t a = (QML_PTR_CAST(uintptr_t, p) + k_page - 1) & ~(k_page - 1), b = (QML_PTR_CAST(uintptr_t, p) + n) & ~(k_page - 1);
    if (b > a)
        madvise(QML_PTR_CAST(void *, a), (b - a), MADV_DONTNEED);
}

//------------------------------------------------------------
//Func : drop_map
//after a payload was written, read or deleted: every page of the environment's data file leaves the process's map.
//drop_pages covers what the store reads itself; LMDB reads the head page of each record it overwrites or deletes, and
//the kernel maps the page-cache unit around a touched page (64 KiB, 2 MiB on a large file), which stayed mapped for the
//life of the environment (one Gemma 4 31B session, 500 turns: RssFile 10 GB, 694 units of exactly 2 MiB, H200
//2026-11-28). LMDB gives the map's address only for MDB_FIXEDMAP, so the range is read from /proc/self/maps by the
//file's inode and name; a file not found there is left as it is. The pages stay in the page cache.
//  in: env — environment
//------------------------------------------------------------
void drop_map(MDB_env * env)
{
    const char * path = nullptr;
    mdb_filehandle_t fd;
    struct stat st;
    if (mdb_env_get_path(env, &path) || !path || mdb_env_get_fd(env, &fd) || fstat(fd, &st))
        return;
    const char * base = strrchr(path, '/');
    base = base ? base + 1 : path;
    const size_t nb = strlen(base);
    FILE * f = fopen("/proc/self/maps", "r");
    if (!f)
        return;
    char line[4352];
    while (fgets(line, sizeof line, f))
    {
        unsigned long a = 0, b = 0, ino = 0;
        int at = 0;
        if (sscanf(line, "%lx-%lx %*s %*s %*s %lu %n", &a, &b, &ino, &at) < 3 || ino != QML_CAST(unsigned long, st.st_ino) || !at)
            continue;
        size_t n = strlen(line + at);
        while (n && (line[QML_CAST(size_t, at) + n - 1] == '\n' || line[QML_CAST(size_t, at) + n - 1] == ' '))
            n--;
        if (n >= nb && memcmp(line + at + n - nb, base, nb) == 0 && (n == nb || line[QML_CAST(size_t, at) + n - nb - 1] == '/'))
            madvise(QML_PTR_CAST(void *, a), (b - a), MADV_DONTNEED);
    }
    fclose(f);
}
} // namespace

//------------------------------------------------------------
//Func : qml_lmdb_open
//opens or creates the environment (one main DB)
//  in: path — directory (created if absent); map_bytes — map size
//  in: out (out) — environment
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_lmdb_open(const char * path, uint64_t map_bytes, MDB_env ** out)
{
    *out = nullptr;
    mkdir(path, 0700);
    MDB_env * env = nullptr;
    int rc = mdb_env_create(&env);
    if (!rc) rc = mdb_env_set_mapsize(env, map_bytes ? map_bytes : (64ull << 30));
    if (!rc) rc = mdb_env_set_maxreaders(env, 126);
    if (!rc) rc = mdb_env_open(env, path, MDB_NOTLS, 0600);
    if (rc)
    {
        if (env) mdb_env_close(env);
        return lm_err(rc, path);
    }
    *out = env;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_lmdb_close
//closes the LMDB environment
//  in: env — environment (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_lmdb_close(MDB_env * env)
{
    if (env)
        mdb_env_close(env);
}

//------------------------------------------------------------
//Func : qml_lmdb_put_segment
//writes header + chunks of one segment in one txn; chunks whose bytes
//did not change are skipped; chunks beyond the new size are deleted
//  in: env — environment; key — segment; buf, bytes — payload
// out: QML_OK, QML_ERR_QUOTA (map full; nothing committed), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_lmdb_put_segment(MDB_env * env, const qml_seg_key_t * key, const void * buf, uint64_t bytes)
{
    MDB_txn * txn;
    MDB_dbi dbi;
    int rc = mdb_txn_begin(env, nullptr, 0, &txn);
    if (rc)
        return lm_err(rc, "txn");
    if ((rc = mdb_dbi_open(txn, nullptr, 0, &dbi)))
    {
        mdb_txn_abort(txn);
        return lm_err(rc, "dbi");
    }
    uint32_t n_chunks = QML_CAST(uint32_t, (bytes + k_chunk - 1) / k_chunk);
    uint32_t old_chunks = 0;
    std::string hk = rec_key(key, 0);
    MDB_val k = { hk.size(), QML_PTR_CAST(void *, hk.data()) }, v;
    if (mdb_get(txn, dbi, &k, &v) == MDB_SUCCESS && v.mv_size == sizeof(lmdb_head_t))
        old_chunks = (QML_PTR_CAST(const lmdb_head_t *, v.mv_data))->n_chunks;
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, buf);
    uint64_t written = 0, skipped = 0;
    for (uint32_t i = 0; i < n_chunks && !rc; i++)
    {
        std::string ck = rec_key(key, i + 1);
        uint64_t off = QML_CAST(uint64_t, i) * k_chunk, len = std::min(k_chunk, bytes - off);
        MDB_val kk = { ck.size(), QML_PTR_CAST(void *, ck.data()) }, ov;
        if (i < old_chunks && mdb_get(txn, dbi, &kk, &ov) == MDB_SUCCESS && ov.mv_size == len)
        {
            const bool same = memcmp(ov.mv_data, p + off, len) == 0;
            drop_pages(ov.mv_data, len);
            if (same)
            {
                skipped += len;                               // unchanged: no rewrite (write amplification)
                continue;
            }
        }
        MDB_val vv = { len, QML_CONST_CAST(uint8_t *, p + off) };
        rc = mdb_put(txn, dbi, &kk, &vv, 0);
        written += len;
    }
    for (uint32_t i = n_chunks; i < old_chunks && !rc; i++)
    {
        std::string ck = rec_key(key, i + 1);
        MDB_val kk = { ck.size(), QML_PTR_CAST(void *, ck.data()) };
        int d = mdb_del(txn, dbi, &kk, nullptr);
        rc = d == MDB_NOTFOUND ? 0 : d;
    }
    if (!rc)
    {
        lmdb_head_t h;
        memset(&h, 0, sizeof h);
        h.magic = k_head_magic;
        h.crc32c = qml_crc32c(0, buf, QML_CAST(size_t, bytes));
        h.bytes = bytes;
        h.n_chunks = n_chunks;
        MDB_val hv = { sizeof h, &h };
        rc = mdb_put(txn, dbi, &k, &hv, 0);
    }
    if (!rc)
        rc = mdb_txn_commit(txn);
    else
        mdb_txn_abort(txn);
    drop_map(env);
    if (rc)
        return lm_err(rc, "put");
    g_written += written;
    g_skipped += skipped;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_lmdb_get_segment
//copies the payload out (read txn closed before return) and checks its CRC
//  in: env — environment; key — segment
//  in: out_buf (out) — malloc'd payload, caller frees; out_bytes (out) — size
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_FORMAT, QML_ERR_INTEGRITY (CRC)
//------------------------------------------------------------
qml_status_t qml_lmdb_get_segment(MDB_env * env, const qml_seg_key_t * key, void ** out_buf, uint64_t * out_bytes)
{
    *out_buf = nullptr;
    *out_bytes = 0;
    MDB_txn * txn;
    MDB_dbi dbi;
    int rc = mdb_txn_begin(env, nullptr, MDB_RDONLY, &txn);
    if (rc)
        return lm_err(rc, "txn");
    if ((rc = mdb_dbi_open(txn, nullptr, 0, &dbi)))
    {
        mdb_txn_abort(txn);
        return lm_err(rc, "dbi");
    }
    std::string hk = rec_key(key, 0);
    MDB_val k = { hk.size(), QML_PTR_CAST(void *, hk.data()) }, v;
    if (mdb_get(txn, dbi, &k, &v) != MDB_SUCCESS)
    {
        mdb_txn_abort(txn);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "payload %s not found", hk.c_str());
    }
    lmdb_head_t h;
    if (v.mv_size != sizeof h)
    {
        mdb_txn_abort(txn);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "payload head %s", hk.c_str());
    }
    memcpy(&h, v.mv_data, sizeof h);
    uint8_t * out = QML_PTR_CAST(uint8_t *, qml_alloc_nodump(h.bytes ? h.bytes : 1));   // a KV image: not in a core dump
    if (!out)
    {
        mdb_txn_abort(txn);
        return QML_ERR_NO_MEMORY;
    }
    for (uint32_t i = 0; i < h.n_chunks; i++)
    {
        std::string ck = rec_key(key, i + 1);
        MDB_val kk = { ck.size(), QML_PTR_CAST(void *, ck.data()) }, cv;
        uint64_t off = QML_CAST(uint64_t, i) * k_chunk, len = std::min(k_chunk, h.bytes - off);
        if (mdb_get(txn, dbi, &kk, &cv) != MDB_SUCCESS || cv.mv_size != len)
        {
            mdb_txn_abort(txn);
            free(out);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "payload chunk %s missing", ck.c_str());
        }
        memcpy(out + off, cv.mv_data, len);
        drop_pages(cv.mv_data, len);
    }
    mdb_txn_abort(txn);                                       // read txn closed before any use of the data
    drop_map(env);
    if (h.magic != k_head_magic || qml_crc32c(0, out, QML_CAST(size_t, h.bytes)) != h.crc32c)
    {
        free(out);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "payload %s CRC mismatch", hk.c_str());
    }
    *out_buf = out;
    *out_bytes = h.bytes;
    return QML_OK;
}

//------------------------------------------------------------
//Func : read_segment
//streams the payload to sink straight from the map (no host copy of the
//whole segment) inside one read txn, then checks the CRC: computed here, or by a sink that copies
//  in: env — environment; key — segment; sink, user — receiver (one of sink / sink_crc)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_FORMAT, QML_ERR_INTEGRITY (CRC), or the sink's error
//------------------------------------------------------------
static qml_status_t read_segment(MDB_env * env, const qml_seg_key_t * key, qml_seg_sink_fn sink, qml_seg_sink_crc_fn sink_crc, void * user)
{
    MDB_txn * txn;
    MDB_dbi dbi;
    int rc = mdb_txn_begin(env, nullptr, MDB_RDONLY, &txn);
    if (rc)
        return lm_err(rc, "txn");
    if ((rc = mdb_dbi_open(txn, nullptr, 0, &dbi)))
    {
        mdb_txn_abort(txn);
        return lm_err(rc, "dbi");
    }
    std::string hk = rec_key(key, 0);
    MDB_val k = { hk.size(), QML_PTR_CAST(void *, hk.data()) }, v;
    lmdb_head_t h;
    if (mdb_get(txn, dbi, &k, &v) != MDB_SUCCESS || v.mv_size != sizeof h)
    {
        mdb_txn_abort(txn);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "payload %s not found", hk.c_str());
    }
    memcpy(&h, v.mv_data, sizeof h);
    uint32_t crc = 0, state = ~0u;                            // state: the sink's running state
    qml_status_t r = QML_OK;
    for (uint32_t i = 0; i < h.n_chunks && r == QML_OK; i++)
    {
        std::string ck = rec_key(key, i + 1);
        MDB_val kk = { ck.size(), QML_PTR_CAST(void *, ck.data()) }, cv;
        uint64_t off = QML_CAST(uint64_t, i) * k_chunk, len = std::min(k_chunk, h.bytes - off);
        if (mdb_get(txn, dbi, &kk, &cv) != MDB_SUCCESS || cv.mv_size != len)
        {
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_FORMAT), "payload chunk %s missing", ck.c_str());
            break;
        }
        if (sink_crc)
            r = sink_crc(user, cv.mv_data, len, off, &state);
        else
        {
            crc = qml_crc32c(crc, cv.mv_data, QML_CAST(size_t, len));
            r = sink(user, cv.mv_data, len, off);
        }
        drop_pages(cv.mv_data, len);
    }
    mdb_txn_abort(txn);
    drop_map(env);
    if (sink_crc)
        crc = ~state;
    if (r == QML_OK && (h.magic != k_head_magic || crc != h.crc32c))
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "payload %s CRC mismatch", hk.c_str());
    return r;
}

//------------------------------------------------------------
//Func : qml_lmdb_read_segment
//  in: env — environment; key — segment; sink, user — receiver
// out: see read_segment
//------------------------------------------------------------
qml_status_t qml_lmdb_read_segment(MDB_env * env, const qml_seg_key_t * key, qml_seg_sink_fn sink, void * user)
{
    return read_segment(env, key, sink, nullptr, user);
}

//------------------------------------------------------------
//Func : qml_lmdb_read_segment_crc
//  in: env — environment; key — segment; sink, user — receiver that advances the CRC
// out: see read_segment
//------------------------------------------------------------
qml_status_t qml_lmdb_read_segment_crc(MDB_env * env, const qml_seg_key_t * key, qml_seg_sink_crc_fn sink, void * user)
{
    return read_segment(env, key, nullptr, sink, user);
}

//------------------------------------------------------------
//Func : qml_lmdb_delete_segment
//deletes the header and all chunks of a segment in one txn
//  in: env — environment
//  in: key — segment key
// out: QML_OK (also when absent), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_lmdb_delete_segment(MDB_env * env, const qml_seg_key_t * key)
{
    MDB_txn * txn;
    MDB_dbi dbi;
    int rc = mdb_txn_begin(env, nullptr, 0, &txn);
    if (!rc) rc = mdb_dbi_open(txn, nullptr, 0, &dbi);
    if (!rc) rc = del_records(txn, dbi, key);
    if (!rc) rc = mdb_txn_commit(txn);
    else if (txn) mdb_txn_abort(txn);
    drop_map(env);
    return rc ? lm_err(rc, "delete") : QML_OK;
}

//------------------------------------------------------------
//Func : qml_lmdb_sweep
//deletes payloads whose segment is not in the live list
//  in: env — environment; live, n_live — keys sorted by (owner_hash, seg_id)
// out: number of payloads deleted, or a negative qml_status_t
//------------------------------------------------------------
int64_t qml_lmdb_sweep(MDB_env * env, const qml_seg_key_t * live, size_t n_live)
{
    MDB_txn * txn;
    MDB_dbi dbi;
    int rc = mdb_txn_begin(env, nullptr, 0, &txn);
    if (!rc) rc = mdb_dbi_open(txn, nullptr, 0, &dbi);
    if (rc)
        return lm_err(rc, "sweep");
    std::vector<qml_seg_key_t> dead;
    MDB_cursor * c;
    mdb_cursor_open(txn, dbi, &c);
    MDB_val k, v;
    for (rc = mdb_cursor_get(c, &k, &v, MDB_FIRST); rc == MDB_SUCCESS; rc = mdb_cursor_get(c, &k, &v, MDB_NEXT))
    {
        // heads only: "<16 hex>.<8 hex>#000000"
        if (k.mv_size != QML_LMDB_REC_KEY_LEN || memcmp(QML_PTR_CAST(const char *, k.mv_data) + QML_LMDB_HEAD_SUFFIX_POS,
                                                        QML_LMDB_HEAD_SUFFIX, sizeof QML_LMDB_HEAD_SUFFIX - 1) != 0)
            continue;
        char buf[QML_LMDB_REC_KEY_LEN + 1];
        memcpy(buf, k.mv_data, QML_LMDB_REC_KEY_LEN);
        buf[QML_LMDB_REC_KEY_LEN] = 0;
        qml_seg_key_t key;
        memset(&key, 0, sizeof key);
        key.owner_hash = strtoull(std::string(buf, 16).c_str(), nullptr, 16);
        key.seg_id = QML_CAST(uint32_t, strtoul(std::string(buf + 17, 8).c_str(), nullptr, 16));
        bool is_live = std::binary_search(live, live + n_live, key, [](const qml_seg_key_t & a, const qml_seg_key_t & b) {
            return a.owner_hash != b.owner_hash ? a.owner_hash < b.owner_hash : a.seg_id < b.seg_id;
        });
        if (!is_live)
            dead.push_back(key);
    }
    mdb_cursor_close(c);
    rc = 0;
    for (const auto & d : dead)
        if ((rc = del_records(txn, dbi, &d)))
            break;
    if (!rc)
        rc = mdb_txn_commit(txn);
    else
        mdb_txn_abort(txn);
    drop_map(env);
    return rc ? lm_err(rc, "sweep") : QML_CAST(int64_t, dead.size());
}

//------------------------------------------------------------
//Func : qml_lmdb_wa_counters
//write-amplification counters of this process
//  in: written (out) — bytes written
//  in: skipped (out) — bytes skipped as unchanged
// out: none
//------------------------------------------------------------
void qml_lmdb_wa_counters(uint64_t * written, uint64_t * skipped)
{
    *written = g_written;
    *skipped = g_skipped;
}

namespace
{
const uint64_t k_first_map = 64ull << 20;
const uint64_t k_compact_min = 64ull << 20;     // session files smaller than this are not rewritten

//------------------------------------------------------------
//Type : senv_t — one session's environment in the pool
//------------------------------------------------------------
struct senv_t
{
    MDB_env *         env = nullptr;
    uint64_t          owner = 0;
    uint64_t          map = 0;
    uint64_t          last_use = 0;
    int               refs = 0;
    bool              doomed = false;       // files deleted: close when the last user leaves
    std::shared_mutex grow;                 // shared: transactions; exclusive: map growth
};

//------------------------------------------------------------
//Type : pool_t — the session environments of the backend
//------------------------------------------------------------
struct pool_t
{
    std::string                             dir;
    uint64_t                                cap = 64ull << 30;
    uint32_t                                max_open = 256;
    uint64_t                                tick = 0;
    std::mutex                              mu;
    std::unordered_map<uint64_t, senv_t *>  open;
};

//------------------------------------------------------------
//Func : P
//  in: b — backend
// out: its pool
//------------------------------------------------------------
inline pool_t * P(qml_blob_backend_t * b)
{
    return QML_PTR_CAST(pool_t *, (QML_PTR_CAST(qml_lmdb_blob_t *, b))->pool);
}

//------------------------------------------------------------
//Func : file_of
//  in: p — pool; owner — session
// out: path of the session's data file
//------------------------------------------------------------
std::string file_of(const pool_t * p, uint64_t owner)
{
    char b[32];
    snprintf(b, sizeof b, QML_LMDB_SESSION_FILE_FMT, QML_CAST(unsigned long long, owner));
    return p->dir + b;
}

//------------------------------------------------------------
//Func : open_file_env
//opens (or creates) a session file: map = 64 MiB (or the cap when smaller), doubled up to the
//file size, never above the cap unless the file is already larger
//  in: path — data file; cap — map upper bound; env (out); map (out)
// out: LMDB code
//------------------------------------------------------------
int open_file_env(const std::string & path, uint64_t cap, MDB_env ** env, uint64_t * map)
{
    struct stat st;
    const uint64_t size = stat(path.c_str(), &st) == 0 ? QML_CAST(uint64_t, st.st_size) : 0;
    uint64_t m = std::min(k_first_map, cap);
    while (m < size)
        m <<= 1;
    m = std::max(std::min(m, cap), size);                   // never below the file, never above the cap
    int rc = mdb_env_create(env);
    if (!rc) rc = mdb_env_set_mapsize(*env, m);
    if (!rc) rc = mdb_env_set_maxreaders(*env, 126);
    if (!rc) rc = mdb_env_open(*env, path.c_str(), MDB_NOSUBDIR | MDB_NOTLS, 0600);
    if (rc && *env)
    {
        mdb_env_close(*env);
        *env = nullptr;
    }
    *map = m;
    return rc;
}

//------------------------------------------------------------
//Func : close_idle
//closes the least recently used idle environments while more than max_open are open
//  in: p — pool (mutex held)
// out: none
//------------------------------------------------------------
void close_idle(pool_t * p)
{
    while (p->open.size() >= p->max_open)
    {
        senv_t * victim = nullptr;
        for (auto & kv : p->open)
            if (!kv.second->refs && (!victim || kv.second->last_use < victim->last_use))
                victim = kv.second;
        if (!victim)
            return;                                         // all in use: go over the cap for now
        p->open.erase(victim->owner);
        mdb_env_close(victim->env);
        delete victim;
    }
}

//------------------------------------------------------------
//Func : acquire
//the session's environment, opened on first use
//  in: p — pool; owner; create — make the file when absent; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND (no file, create 0), QML_ERR_IO
//------------------------------------------------------------
qml_status_t acquire(pool_t * p, uint64_t owner, bool create, senv_t ** out)
{
    std::lock_guard<std::mutex> g(p->mu);
    auto it = p->open.find(owner);
    if (it != p->open.end())
    {
        it->second->refs++;
        it->second->last_use = ++p->tick;
        *out = it->second;
        return QML_OK;
    }
    const std::string f = file_of(p, owner);
    if (!create && access(f.c_str(), F_OK) != 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "lmdb: no file for session %016llx",
                             QML_CAST(unsigned long long, owner));
    close_idle(p);
    senv_t * e = new senv_t;
    const int rc = open_file_env(f, p->cap, &e->env, &e->map);
    if (rc)
    {
        delete e;
        return lm_err(rc, f.c_str());
    }
    e->owner = owner;
    e->refs = 1;
    e->last_use = ++p->tick;
    p->open[owner] = e;
    *out = e;
    return QML_OK;
}

//------------------------------------------------------------
//Func : release
//  in: p — pool; e — environment from acquire
// out: none
//------------------------------------------------------------
void release(pool_t * p, senv_t * e)
{
    std::lock_guard<std::mutex> g(p->mu);
    if (--e->refs == 0 && e->doomed)
    {
        mdb_env_close(e->env);
        delete e;
    }
}

//------------------------------------------------------------
//Func : drop
//deletes a session's files; an environment in use closes when its last user leaves
//  in: p — pool; owner
// out: none
//------------------------------------------------------------
void drop(pool_t * p, uint64_t owner)
{
    std::lock_guard<std::mutex> g(p->mu);
    const std::string f = file_of(p, owner);
    unlink(f.c_str());
    unlink((f + QML_LMDB_LOCK_SUFFIX).c_str());
    auto it = p->open.find(owner);
    if (it == p->open.end())
        return;
    senv_t * e = it->second;
    p->open.erase(it);
    if (e->refs)
        e->doomed = true;
    else
    {
        mdb_env_close(e->env);
        delete e;
    }
}

//------------------------------------------------------------
//Func : migrate_single
//a store written with one environment (<dir>/data.mdb): every record goes to its session's
//file, then the old files are deleted
//  in: p — pool
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t migrate_single(pool_t * p)
{
    const std::string old = p->dir + QML_LMDB_SINGLE_DATA_FILE;
    struct stat st;
    if (stat(old.c_str(), &st) != 0)
        return QML_OK;
    MDB_env * src = nullptr;
    qml_status_t r = qml_lmdb_open(p->dir.c_str(), std::max<uint64_t>(QML_CAST(uint64_t, st.st_size), k_first_map), &src);
    if (r != QML_OK)
        return r;
    MDB_txn * rt = nullptr;
    MDB_dbi sd;
    int rc = mdb_txn_begin(src, nullptr, MDB_RDONLY, &rt);
    if (!rc) rc = mdb_dbi_open(rt, nullptr, 0, &sd);
    MDB_cursor * c = nullptr;
    if (!rc) rc = mdb_cursor_open(rt, sd, &c);
    MDB_val k, v;
    uint64_t moved = 0;
    std::vector<uint8_t> rec;
    for (int op = MDB_FIRST; !rc && mdb_cursor_get(c, &k, &v, QML_CAST(MDB_cursor_op, op)) == 0; op = MDB_NEXT)
    {
        const std::string key(QML_PTR_CAST(const char *, k.mv_data), k.mv_size);
        const uint64_t owner = strtoull(key.substr(0, 16).c_str(), nullptr, 16);
        senv_t * e = nullptr;
        r = acquire(p, owner, true, &e);
        if (r != QML_OK)
            break;
        for (;;)
        {
            MDB_txn * wt = nullptr;
            MDB_dbi dd;
            int w = mdb_txn_begin(e->env, nullptr, 0, &wt);
            if (!w) w = mdb_dbi_open(wt, nullptr, 0, &dd);
            if (!w) w = mdb_put(wt, dd, &k, &v, 0);
            if (!w) w = mdb_txn_commit(wt);
            else if (wt) mdb_txn_abort(wt);
            if (w == MDB_MAP_FULL && e->map < p->cap)
            {
                e->map = std::min(e->map * 2, p->cap);
                mdb_env_set_mapsize(e->env, e->map);
                continue;
            }
            rc = w;
            break;
        }
        release(p, e);
        moved++;
    }
    if (c) mdb_cursor_close(c);
    if (rt) mdb_txn_abort(rt);
    qml_lmdb_close(src);
    if (rc || r != QML_OK)
        return r != QML_OK ? r : lm_err(rc, "split the single store into session files");
    unlink(old.c_str());
    unlink((p->dir + QML_LMDB_SINGLE_LOCK_FILE).c_str());
    qml_log(QML_LOG_INFO, "lmdb", "%s: %llu records moved into session files", p->dir.c_str(), QML_CAST(unsigned long long, moved));
    return QML_OK;
}

//------------------------------------------------------------
//Func : lb_open
//  in: b — backend; p — store parameters
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t lb_open(qml_blob_backend_t * b, const qml_store_params_t * p)
{
    pool_t * pool = new pool_t;
    pool->dir = p->lmdb.path;
    pool->cap = p->lmdb.map_bytes ? p->lmdb.map_bytes : (64ull << 30);
    pool->max_open = p->lmdb.max_open ? p->lmdb.max_open : 256;
    mkdir(pool->dir.c_str(), 0700);
    (QML_PTR_CAST(qml_lmdb_blob_t *, b))->pool = pool;
    return migrate_single(pool);
}

//------------------------------------------------------------
//Func : lb_close
//  in: b — backend
// out: none
//------------------------------------------------------------
void lb_close(qml_blob_backend_t * b)
{
    pool_t * p = P(b);
    if (!p)
        return;
    for (auto & kv : p->open)
    {
        mdb_env_close(kv.second->env);
        delete kv.second;
    }
    delete p;
    (QML_PTR_CAST(qml_lmdb_blob_t *, b))->pool = nullptr;
}

//------------------------------------------------------------
//Func : lb_put
//into the session's file; on a full map the map doubles (up to map_bytes) and the put repeats
//  in: b — backend; key, buf, bytes — payload
// out: see qml_lmdb_put_segment (QML_ERR_QUOTA once the session file is at map_bytes)
//------------------------------------------------------------
qml_status_t lb_put(qml_blob_backend_t * b, const qml_seg_key_t * key, const void * buf, uint64_t bytes)
{
    pool_t * p = P(b);
    senv_t * e = nullptr;
    qml_status_t r = acquire(p, key->owner_hash, true, &e);
    if (r != QML_OK)
        return r;
    for (;;)
    {
        uint64_t seen;
        {
            std::shared_lock<std::shared_mutex> g(e->grow);
            seen = e->map;
            r = qml_lmdb_put_segment(e->env, key, buf, bytes);
        }
        if (!QML_IS(r, QML_E_QUOTA) || seen >= p->cap)
            break;
        std::unique_lock<std::shared_mutex> g(e->grow);     // no transaction of this process is open now
        if (e->map == seen)
        {
            e->map = std::min(seen * 2, p->cap);
            if (mdb_env_set_mapsize(e->env, e->map))
                break;
        }
    }
    release(p, e);
    return r;
}

//------------------------------------------------------------
//Func : lb_get
//  in: b — backend; key — segment; out_buf (out), out_bytes (out) — payload
// out: see qml_lmdb_get_segment; QML_ERR_NOT_FOUND when the session has no file
//------------------------------------------------------------
qml_status_t lb_get(qml_blob_backend_t * b, const qml_seg_key_t * key, void ** out_buf, uint64_t * out_bytes)
{
    senv_t * e = nullptr;
    qml_status_t r = acquire(P(b), key->owner_hash, false, &e);
    if (r != QML_OK)
        return r;
    {
        std::shared_lock<std::shared_mutex> g(e->grow);
        r = qml_lmdb_get_segment(e->env, key, out_buf, out_bytes);
    }
    release(P(b), e);
    return r;
}

//------------------------------------------------------------
//Func : lb_get_stream
//  in: b — backend; key — segment; sink, user — receiver
// out: see qml_lmdb_read_segment; QML_ERR_NOT_FOUND when the session has no file
//------------------------------------------------------------
qml_status_t lb_get_stream(qml_blob_backend_t * b, const qml_seg_key_t * key, qml_seg_sink_fn sink, void * user)
{
    senv_t * e = nullptr;
    qml_status_t r = acquire(P(b), key->owner_hash, false, &e);
    if (r != QML_OK)
        return r;
    {
        std::shared_lock<std::shared_mutex> g(e->grow);
        r = qml_lmdb_read_segment(e->env, key, sink, user);
    }
    release(P(b), e);
    return r;
}

//------------------------------------------------------------
//Func : lb_get_stream_crc
//  in: b — backend; key — segment; sink, user — receiver that advances the CRC
// out: see qml_lmdb_read_segment_crc; QML_ERR_NOT_FOUND when the session has no file
//------------------------------------------------------------
qml_status_t lb_get_stream_crc(qml_blob_backend_t * b, const qml_seg_key_t * key, qml_seg_sink_crc_fn sink, void * user)
{
    senv_t * e = nullptr;
    qml_status_t r = acquire(P(b), key->owner_hash, false, &e);
    if (r != QML_OK)
        return r;
    {
        std::shared_lock<std::shared_mutex> g(e->grow);
        r = qml_lmdb_read_segment_crc(e->env, key, sink, user);
    }
    release(P(b), e);
    return r;
}

//------------------------------------------------------------
//Func : lb_del
//  in: b — backend; key — segment
// out: see qml_lmdb_delete_segment (QML_OK when the session has no file)
//------------------------------------------------------------
qml_status_t lb_del(qml_blob_backend_t * b, const qml_seg_key_t * key)
{
    senv_t * e = nullptr;
    if (acquire(P(b), key->owner_hash, false, &e) != QML_OK)
        return QML_OK;
    qml_status_t r;
    {
        std::shared_lock<std::shared_mutex> g(e->grow);
        r = qml_lmdb_delete_segment(e->env, key);
    }
    release(P(b), e);
    return r;
}

//------------------------------------------------------------
//Func : lb_drop_owner
//  in: b — backend; owner_hash — session
// out: QML_OK
//------------------------------------------------------------
qml_status_t lb_drop_owner(qml_blob_backend_t * b, uint64_t owner_hash)
{
    drop(P(b), owner_hash);
    return QML_OK;
}

//------------------------------------------------------------
//Func : lb_sweep
//session files with no live segment are deleted whole; in the others, payloads without a live
//segment are deleted
//  in: b — backend; live, n_live — sorted live keys
// out: payloads deleted
//------------------------------------------------------------
int64_t lb_sweep(qml_blob_backend_t * b, const qml_seg_key_t * live, size_t n_live)
{
    pool_t * p = P(b);
    std::vector<uint64_t> owners;
    if (DIR * d = opendir(p->dir.c_str()))
    {
        while (dirent * de = readdir(d))
        {
            const std::string n = de->d_name;
            if (n.size() == QML_LMDB_SESSION_FILE_NAME_LEN &&
                n.compare(16, sizeof QML_LMDB_FILE_SUFFIX - 1, QML_LMDB_FILE_SUFFIX) == 0)
                owners.push_back(strtoull(n.substr(0, 16).c_str(), nullptr, 16));
        }
        closedir(d);
    }
    int64_t removed = 0;
    for (uint64_t o : owners)
    {
        senv_t * e = nullptr;
        if (acquire(p, o, false, &e) != QML_OK)
            continue;
        int64_t k;
        {
            std::shared_lock<std::shared_mutex> g(e->grow);
            k = qml_lmdb_sweep(e->env, live, n_live);
        }
        release(p, e);
        if (k > 0)
            removed += k;
        bool any = false;
        for (size_t i = 0; i < n_live && !any; i++)
            any = live[i].owner_hash == o;
        if (!any)
            drop(p, o);                                     // nothing of this session is live
    }
    return removed;
}

//------------------------------------------------------------
//Func : compact_file
//rewrites a session file without its free pages when at least half of a file of 64 MiB or more is free
//(mdb_env_copy2 MDB_CP_COMPACT to <file>.compact, synced, renamed over the file, environment reopened); the
//environment's users wait on its grow lock meanwhile (every transaction runs under it, shared)
//  in: p — pool; e — environment (acquired)
// out: bytes given back (0: left as it is)
//------------------------------------------------------------
int64_t compact_file(pool_t * p, senv_t * e)
{
    std::unique_lock<std::shared_mutex> g(e->grow);         // no transaction of this process on the file now
    MDB_envinfo ei;
    MDB_stat st;
    if (mdb_env_info(e->env, &ei) || mdb_env_stat(e->env, &st))
        return 0;
    const uint64_t ps = st.ms_psize, total = QML_CAST(uint64_t, ei.me_last_pgno) + 1;
    const uint64_t used = st.ms_branch_pages + st.ms_leaf_pages + st.ms_overflow_pages + 2;   // + the two meta pages
    if (total * ps < k_compact_min || used * 2 > total)
        return 0;
    const std::string f = file_of(p, e->owner), tmp = f + ".compact";
    struct stat before;
    if (stat(f.c_str(), &before) != 0)
        return 0;
    unlink(tmp.c_str());
    if (mdb_env_copy2(e->env, tmp.c_str(), MDB_CP_COMPACT))
    {
        unlink(tmp.c_str());
        return 0;
    }
    const int fd = open(tmp.c_str(), O_RDONLY);
    const bool synced = fd >= 0 && fsync(fd) == 0;
    if (fd >= 0)
        close(fd);
    if (!synced)
    {
        unlink(tmp.c_str());
        return 0;
    }
    mdb_env_close(e->env);
    e->env = nullptr;
    const bool moved = rename(tmp.c_str(), f.c_str()) == 0;
    if (!moved)
        unlink(tmp.c_str());
    else if (const int dfd = open(p->dir.c_str(), O_RDONLY | O_DIRECTORY); dfd >= 0)
    {
        fsync(dfd);                                         // the rename is durable
        close(dfd);
    }
    unlink((f + QML_LMDB_LOCK_SUFFIX).c_str());              // reader table of the old file
    const int rc = open_file_env(f, p->cap, &e->env, &e->map);
    if (rc)
    {
        qml_log(QML_LOG_ERROR, "lmdb", "%s: reopen after compaction: %s", f.c_str(), mdb_strerror(rc));
        return 0;
    }
    struct stat after;
    const int64_t freed = moved && stat(f.c_str(), &after) == 0 ? QML_CAST(int64_t, before.st_size) - QML_CAST(int64_t, after.st_size) : 0;
    if (freed > 0)
        qml_log(QML_LOG_INFO, "lmdb", "session %016llx: file compacted %.1f -> %.1f MiB", QML_CAST(unsigned long long, e->owner),
                QML_CAST(double, before.st_size) / 1048576.0, QML_CAST(double, after.st_size) / 1048576.0);
    return freed;
}

//------------------------------------------------------------
//Func : lb_compact
//every session file that is mostly free space, rewritten (compact_file)
//  in: b — backend
// out: bytes given back
//------------------------------------------------------------
int64_t lb_compact(qml_blob_backend_t * b)
{
    pool_t * p = P(b);
    std::vector<uint64_t> owners;
    if (DIR * d = opendir(p->dir.c_str()))
    {
        while (dirent * de = readdir(d))
        {
            const std::string n = de->d_name;
            if (n.size() == QML_LMDB_SESSION_FILE_NAME_LEN &&
                n.compare(16, sizeof QML_LMDB_FILE_SUFFIX - 1, QML_LMDB_FILE_SUFFIX) == 0)
                owners.push_back(strtoull(n.substr(0, 16).c_str(), nullptr, 16));
        }
        closedir(d);
    }
    int64_t freed = 0;
    for (uint64_t o : owners)
    {
        senv_t * e = nullptr;
        if (acquire(p, o, false, &e) != QML_OK)
            continue;
        freed += compact_file(p, e);
        release(p, e);
    }
    return freed;
}

//------------------------------------------------------------
//Func : lb_wa
//  in: b — backend; written (out), skipped (out) — counters
// out: none
//------------------------------------------------------------
void lb_wa(qml_blob_backend_t * b, uint64_t * written, uint64_t * skipped)
{
    (void) b;
    qml_lmdb_wa_counters(written, skipped);
}

const qml_blob_ops_t k_lmdb_ops = { lb_open, lb_close, lb_put, lb_get, lb_get_stream, lb_del, lb_sweep, lb_wa,
                                    lb_drop_owner, lb_get_stream_crc, lb_compact };
} // namespace

//------------------------------------------------------------
//Func : qml_lmdb_env_of
//  in: b — backend; owner_hash; create; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_lmdb_env_of(qml_blob_backend_t * b, uint64_t owner_hash, int create, MDB_env ** out)
{
    senv_t * e = nullptr;
    qml_status_t r = acquire(P(b), owner_hash, create != 0, &e);
    if (r != QML_OK)
        return r;
    *out = e->env;
    release(P(b), e);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_lmdb_blob_create
//constructs the LMDB blob backend
//  in: out (out) — backend
// out: QML_OK
//------------------------------------------------------------
qml_status_t qml_lmdb_blob_create(qml_blob_backend_t ** out)
{
    qml_lmdb_blob_t * b = QML_PTR_CAST(qml_lmdb_blob_t *, calloc(1, sizeof(qml_lmdb_blob_t)));
    if (!b)
        return QML_ERR_NO_MEMORY;
    b->base.ops = &k_lmdb_ops;
    b->base.kind = QML_BLOB_LMDB;
    *out = &b->base;
    return QML_OK;
}
