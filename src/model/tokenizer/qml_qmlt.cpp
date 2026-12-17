// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_qmlt.cpp — QMLT file save / load / validation
// (format: include/qml/qml_qmlt.h).

#include "model/tokenizer/qml_tokenizer_ir.h"
#include "common/qml_unicode.h"
#include "common/qml_common.h"
#include "qml/qml_qmlt.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : put_cstr
//copies a string into a fixed NUL-padded field
//  in: dst, size — field
//  in: s — string (truncated to size - 1)
// out: none
//------------------------------------------------------------
void put_cstr(char * dst, size_t size, const std::string & s)
{
    memset(dst, 0, size);
    memcpy(dst, s.data(), std::min(s.size(), size - 1));
}

//------------------------------------------------------------
//Func : get_cstr
//  in: src, size — fixed field
// out: string up to the first NUL (or size bytes)
//------------------------------------------------------------
std::string get_cstr(const char * src, size_t size)
{
    return std::string(src, strnlen(src, size));
}

//------------------------------------------------------------
//Func : fail
//  in: code — QML_E_*
//  in: what — reason
// out: tokenizer-module status with detail set
//------------------------------------------------------------
qml_status_t fail(uint32_t code, const char * what)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, code), "qmlt: %s", what);
}
} // namespace

//------------------------------------------------------------
//Func : qml_tokenizer_save_qmlt
//writes the tokenizer IR as a QMLT file (converter output: GGUF -> QMLT).
//Written to path + ".tmp" and renamed, so a reader never sees a partial file.
//  in: t — tokenizer
//  in: path — output file
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
extern "C" qml_status_t qml_tokenizer_save_qmlt(const qml_tokenizer_t * t, const char * path)
{
    if (t->spm)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "QMLT holds byte-level BPE only (SPM: GGUF)");
    // payloads in the normative order
    std::string sec[5];
    qml_qmlt_meta_t meta;
    memset(&meta, 0, sizeof meta);
    meta.n_vocab = QML_CAST(uint32_t, t->text.size());
    meta.n_merges = QML_CAST(uint32_t, t->merge.size());
    meta.bos_id = t->info.bos_id;
    meta.eos_id = t->eos_id;
    meta.model = QML_QMLT_MODEL_BPE_BYTE;
    meta.normalizer = t->nfc;
    meta.ignore_merges = t->ignore_merges;
    meta.add_bos = t->info.add_bos;
    meta.n_stage = QML_CAST(uint8_t, t->stages.size());
    put_cstr(meta.pre, sizeof meta.pre, t->pre);
    put_cstr(meta.family, sizeof meta.family, t->family);
    put_cstr(meta.dialect, sizeof meta.dialect, QML_QMLT_DIALECT);
    put_cstr(meta.unicode, sizeof meta.unicode, t->unicode);
    sec[0].assign(QML_PTR_CAST(const char *, &meta), sizeof meta);
    for (const std::string & s : t->stages)
        sec[1].append(s.c_str(), s.size() + 1);
    std::vector<uint32_t> off(t->text.size() + 1);
    uint32_t o = 0;
    for (size_t i = 0; i < t->text.size(); i++)
    {
        off[i] = o;
        o += QML_CAST(uint32_t, t->text[i].size());
    }
    off[t->text.size()] = o;
    sec[2].assign(QML_PTR_CAST(const char *, off.data()), off.size() * 4);
    for (const std::string & s : t->text)
        sec[2] += s;
    sec[3].assign(QML_PTR_CAST(const char *, t->attr.data()), t->attr.size());
    for (const auto & m : t->merge)
    {
        int32_t v[2] = { m.first, m.second };
        sec[4].append(QML_PTR_CAST(const char *, v), sizeof v);
    }
    const uint16_t types[5] = { QML_QMLT_SEC_META, QML_QMLT_SEC_STAGES, QML_QMLT_SEC_VOCAB, QML_QMLT_SEC_ATTR,
                                QML_QMLT_SEC_MERGES };
    // layout
    qml_qmlt_header_t h;
    memset(&h, 0, sizeof h);
    qml_qmlt_section_t tab[5];
    memset(tab, 0, sizeof tab);
    uint64_t pos = sizeof h + sizeof tab;
    for (int k = 0; k < 5; k++)
    {
        pos = (pos + QML_QMLT_ALIGN - 1) / QML_QMLT_ALIGN * QML_QMLT_ALIGN;
        tab[k].offset = pos;
        tab[k].n_bytes = sec[k].size();
        tab[k].crc32 = qml_crc32c(0, sec[k].data(), sec[k].size());
        tab[k].type = types[k];
        pos += sec[k].size();
    }
    h.magic = QML_QMLT_MAGIC;
    h.abi_version = QML_QMLT_ABI;
    h.ir_version = QML_QMLT_IR;
    h.n_sections = 5;
    h.file_size = pos;
    memcpy(h.fingerprint, t->info.fingerprint, 32);
    uint32_t crc = qml_crc32c(0, &h, sizeof h);
    h.header_crc32 = qml_crc32c(crc, tab, sizeof tab);
    // image, then write-and-rename
    std::string img(QML_CAST(size_t, pos), '\0');
    memcpy(&img[0], &h, sizeof h);
    memcpy(&img[sizeof h], tab, sizeof tab);
    for (int k = 0; k < 5; k++)
        memcpy(&img[QML_CAST(size_t, tab[k].offset)], sec[k].data(), sec[k].size());
    std::string tmp = std::string(path) + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "qmlt: cannot create %s", tmp.c_str());
    bool ok = fwrite(img.data(), 1, img.size(), f) == img.size();
    ok = (fflush(f) == 0) && ok;
    ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp.c_str(), path) != 0)
    {
        remove(tmp.c_str());
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "qmlt: cannot write %s", path);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_tokenizer_load_qmlt_mem
//parses and validates a QMLT image
//  in: data, n — file bytes
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_INTEGRITY (CRC or fingerprint),
//      QML_ERR_UNSUPPORTED (newer ir_version, model, dialect),
//      QML_ERR_MISMATCH (built with other Unicode tables than this runtime)
//------------------------------------------------------------
qml_status_t qml_tokenizer_load_qmlt_mem(const uint8_t * data, size_t n, qml_tokenizer ** out)
{
    *out = nullptr;
    if (n < sizeof(qml_qmlt_header_t))
        return fail(QML_E_FORMAT, "file shorter than the header");
    qml_qmlt_header_t h;
    memcpy(&h, data, sizeof h);
    if (h.magic != QML_QMLT_MAGIC)
        return fail(QML_E_FORMAT, "bad magic");
    if (h.abi_version != QML_QMLT_ABI)
        return fail(QML_E_UNSUPPORTED, "container abi_version not supported");
    if (h.ir_version > QML_QMLT_IR)
        return fail(QML_E_UNSUPPORTED, "ir_version newer than this runtime");
    if (h.file_size != n)
        return fail(QML_E_FORMAT, "file_size does not match");
    if (h.n_sections != 5 || sizeof h + h.n_sections * sizeof(qml_qmlt_section_t) > n)
        return fail(QML_E_FORMAT, "section table");
    qml_qmlt_section_t tab[5];
    memcpy(tab, data + sizeof h, sizeof tab);
    uint32_t want = h.header_crc32;
    h.header_crc32 = 0;
    if (qml_crc32c(qml_crc32c(0, &h, sizeof h), tab, sizeof tab) != want)
        return fail(QML_E_INTEGRITY, "header CRC");
    const uint16_t types[5] = { QML_QMLT_SEC_META, QML_QMLT_SEC_STAGES, QML_QMLT_SEC_VOCAB, QML_QMLT_SEC_ATTR,
                                QML_QMLT_SEC_MERGES };
    const uint8_t * p[5];
    for (int k = 0; k < 5; k++)
    {
        if (tab[k].type != types[k] || tab[k].offset % QML_QMLT_ALIGN || tab[k].offset > n
            || tab[k].n_bytes > n - tab[k].offset)
            return fail(QML_E_FORMAT, "section bounds or order");
        p[k] = data + tab[k].offset;
        if (qml_crc32c(0, p[k], QML_CAST(size_t, tab[k].n_bytes)) != tab[k].crc32)
            return fail(QML_E_INTEGRITY, "section CRC");
    }
    // META
    if (tab[0].n_bytes != sizeof(qml_qmlt_meta_t))
        return fail(QML_E_FORMAT, "META size");
    qml_qmlt_meta_t meta;
    memcpy(&meta, p[0], sizeof meta);
    if (meta.model != QML_QMLT_MODEL_BPE_BYTE)
        return fail(QML_E_UNSUPPORTED, "tokenization model");
    if (meta.normalizer > 1 || meta.ignore_merges > 1 || meta.n_stage > QML_PRETOK_MAX_STAGES)
        return fail(QML_E_FORMAT, "META fields");
    if (get_cstr(meta.dialect, sizeof meta.dialect) != QML_QMLT_DIALECT)
        return fail(QML_E_UNSUPPORTED, "regex dialect");
    uint64_t nv = meta.n_vocab, nm = meta.n_merges;
    if (tab[3].n_bytes != nv || tab[4].n_bytes != nm * 8 || tab[2].n_bytes < (nv + 1) * 4)
        return fail(QML_E_FORMAT, "section sizes do not match META counts");
    qml_tokenizer * t = new qml_tokenizer;
    memset(&t->info, 0, sizeof t->info);
    t->pre = get_cstr(meta.pre, sizeof meta.pre);
    t->family = get_cstr(meta.family, sizeof meta.family);
    t->unicode = get_cstr(meta.unicode, sizeof meta.unicode);
    t->nfc = meta.normalizer;
    t->ignore_merges = meta.ignore_merges;
    t->eos_id = meta.eos_id;
    t->info.bos_id = meta.bos_id;
    t->info.add_bos = meta.add_bos;
    auto bad = [&](uint32_t code, const char * what) {
        delete t;
        return fail(code, what);
    };
    // STAGES
    {
        const char * s = QML_PTR_CAST(const char *, p[1]);
        size_t left = QML_CAST(size_t, tab[1].n_bytes);
        for (uint8_t k = 0; k < meta.n_stage; k++)
        {
            size_t l = strnlen(s, left);
            if (l == left)
                return bad(QML_E_FORMAT, "unterminated stage");
            t->stages.emplace_back(s, l);
            s += l + 1;
            left -= l + 1;
        }
        if (left)
            return bad(QML_E_FORMAT, "trailing bytes in STAGES");
    }
    // VOCAB, ATTR
    {
        std::vector<uint32_t> off(QML_CAST(size_t, nv) + 1);
        memcpy(off.data(), p[2], off.size() * 4);
        uint64_t blob = tab[2].n_bytes - (nv + 1) * 4;
        const char * b = QML_PTR_CAST(const char *, p[2]) + (nv + 1) * 4;
        if (off[0] != 0 || off[QML_CAST(size_t, nv)] != blob)
            return bad(QML_E_FORMAT, "VOCAB offsets");
        t->text.resize(QML_CAST(size_t, nv));
        t->attr.assign(p[3], p[3] + nv);
        t->by_text.reserve(QML_CAST(size_t, nv));
        for (size_t i = 0; i < nv; i++)
        {
            if (off[i + 1] < off[i])
                return bad(QML_E_FORMAT, "VOCAB offsets not monotonic");
            t->text[i].assign(b + off[i], off[i + 1] - off[i]);
            if (t->attr[i] < QML_TOKATTR_NORMAL || t->attr[i] > QML_TOKATTR_BYTE)
                return bad(QML_E_FORMAT, "ATTR value");
            t->by_text.emplace(t->text[i], QML_CAST(int32_t, i));
        }
    }
    // MERGES
    {
        t->merge.resize(QML_CAST(size_t, nm));
        for (size_t r = 0; r < nm; r++)
        {
            int32_t v[2];
            memcpy(v, p[4] + r * 8, 8);
            if (v[0] < 0 || v[1] < 0 || QML_CAST(uint64_t, v[0]) >= nv || QML_CAST(uint64_t, v[1]) >= nv)
                return bad(QML_E_FORMAT, "merge id out of range");
            t->merge[r] = { v[0], v[1] };
        }
    }
    qml_status_t st = qml_tokenizer_build(t);
    if (st != QML_OK)
    {
        delete t;
        return st;
    }
    if (memcmp(t->info.fingerprint, h.fingerprint, 32) != 0)
        return bad(QML_E_INTEGRITY, "fingerprint recomputed from the IR differs from the header");
    if (t->unicode != qml_uc_table_tag())
        return bad(QML_E_MISMATCH, "built with other Unicode tables than this runtime");
    *out = t;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_tokenizer_load_qmlt
//reads and validates a QMLT file: magic, versions, header and section
//CRC-32C, section consistency, Unicode table tag, and the fingerprint
//recomputed from the IR against the header's
//  in: path — .qmlt file
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_IO, QML_ERR_FORMAT, QML_ERR_INTEGRITY, QML_ERR_UNSUPPORTED, QML_ERR_MISMATCH
//------------------------------------------------------------
extern "C" qml_status_t qml_tokenizer_load_qmlt(const char * path, qml_tokenizer_t ** out)
{
    *out = nullptr;
    FILE * f = fopen(path, "rb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "qmlt: cannot open %s", path);
    std::vector<uint8_t> img;
    uint8_t buf[1 << 16];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0)
        img.insert(img.end(), buf, buf + got);
    bool err = ferror(f) != 0;
    fclose(f);
    if (err)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "qmlt: read error %s", path);
    return qml_tokenizer_load_qmlt_mem(img.data(), img.size(), out);
}
