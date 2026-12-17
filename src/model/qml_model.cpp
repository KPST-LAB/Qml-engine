// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_model.cpp — format detection, open/close dispatch,
// tensor lookup, fast fingerprint.

#include "qml/qml_model.h"
#include "common/qml_env.h"
#include "model/gguf/qml_gguf_model.h"
#include "model/hf/qml_st_model.h"
#include "model/qml_model_load.h"
#include "common/qml_common.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

//------------------------------------------------------------
//Func : qml_model_detect_format
//detects the model format from the first bytes or a directory listing
//  in: path — file or directory
// out: qml_format_t, QML_FORMAT_UNKNOWN
//------------------------------------------------------------
extern "C" qml_format_t qml_model_detect_format(const char * path)
{
    struct stat st;
    if (!path || stat(path, &st) != 0)
        return QML_FORMAT_UNKNOWN;
    if (S_ISDIR(st.st_mode))
    {
        // HF model directory: at least one *.safetensors file, or a converted qml model directory (qml_convert: model.qimg
        // beside the HF config and tokenizer files)
        DIR * d = opendir(path);
        if (!d)
            return QML_FORMAT_UNKNOWN;
        qml_format_t f = QML_FORMAT_UNKNOWN;
        while (struct dirent * e = readdir(d))
        {
            size_t n = strlen(e->d_name);
            if ((n > 12 && !strcmp(e->d_name + n - 12, ".safetensors")) || !strcmp(e->d_name, "model.qimg"))
            {
                f = QML_FORMAT_SAFETENSORS;
                break;
            }
        }
        closedir(d);
        return f;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return QML_FORMAT_UNKNOWN;
    uint8_t h[9] = { 0 };
    ssize_t r = pread(fd, h, sizeof h, 0);
    close(fd);
    if (r < 9)
        return QML_FORMAT_UNKNOWN;
    uint32_t magic;
    memcpy(&magic, h, 4);
    if (magic == QML_GGUF_MAGIC)
        return QML_FORMAT_GGUF;
    // safetensors: u64 little-endian JSON header length, then '{'
    uint64_t hl;
    memcpy(&hl, h, 8);
    if (h[8] == '{' && hl > 1 && hl < QML_CAST(uint64_t, st.st_size))
        return QML_FORMAT_SAFETENSORS;
    return QML_FORMAT_UNKNOWN;
}

//------------------------------------------------------------
//Func : qml_model_open
//opens a model with the loader of its format
//  in: path — GGUF file or HF directory
//  in: params — open options (NULL = defaults)
//  in: out (out) — model as its base struct
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
extern "C" qml_status_t qml_model_open(const char * path, const qml_model_params_t * params, qml_model_base_t ** out)
{
    if (!path || !out)
        return qml_error_set(QML_ERR_INVALID_ARG, "model_open: null argument");
    qml_error_clear();
    qml_status_t st;
    switch (qml_model_detect_format(path))
    {
    case QML_FORMAT_GGUF:
        st = qml_gguf_open(path, params, out);
        break;
    case QML_FORMAT_SAFETENSORS:
        st = qml_st_open(path, params, out);
        break;
    case QML_FORMAT_UNKNOWN:
    default:
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "neither GGUF nor safetensors: %s", path);
    }
    // sliding-window ring (after the fingerprint: the same model either way): pad(n_swa + 512, 256) rows per slot,
    // as llama.cpp sizes its SWA cache (n_swa + n_ubatch); QML_SWA_RING=0 keeps those layers in the span
    if (st == QML_OK && (*out)->hparams.n_swa && (*out)->hparams.swa_pattern && qml_env_flag(QML_ENV_SWA_RING, 1))
    {
        const char * mg = qml_env_get(QML_ENV_SWA_RING_MARGIN);                // diagnosis
        const uint32_t margin = mg ? QML_CAST(uint32_t, atoi(mg)) : 512;
        (*out)->hparams.swa_ring = ((*out)->hparams.n_swa + margin + 255) / 256 * 256;
    }
    return st;
}

//------------------------------------------------------------
//Func : qml_model_close
//closes a model through its ops
//  in: m — model (NULL is a no-op)
// out: none
//------------------------------------------------------------
extern "C" void qml_model_close(qml_model_base_t * m)
{
    if (m && m->ops && m->ops->close)
        m->ops->close(m);
}

//------------------------------------------------------------
//Func : qml_model_find
//tensor index of a (role, layer)
//  in: m — model
//  in: role — qml_tensor_role_t
//  in: layer — layer, -1 for model-level tensors
// out: index, or QML_ERR_NOT_FOUND
//------------------------------------------------------------
extern "C" int32_t qml_model_find(const qml_model_base_t * m, qml_tensor_role_t role, int32_t layer)
{
    for (uint32_t i = 0; i < m->n_tensors; i++)
        if (m->tensors[i].role == role && m->tensors[i].layer == layer)
            return QML_CAST(int32_t, i);
    return QML_ERR_NOT_FOUND;
}

//------------------------------------------------------------
//Func : qml_fingerprint_fast
//SHA-256 over: format, arch, hparams bytes, every tensor descriptor
//(name, dtype, shape, size), and 64 sampled 1 MiB windows of tensor data
//at fixed positions (spread over the tensor table). Reads at most 64 MiB.
//  in: m — opened model (tensor table and map_tensor available)
//  in: out (out) — 32-byte fingerprint
// out: QML_OK, QML_ERR_IO (a sampled tensor could not be mapped)
//------------------------------------------------------------
extern "C" qml_status_t qml_fingerprint_fast(const qml_model_base_t * m, uint8_t out[QML_FINGERPRINT_SIZE])
{
    qml_sha256_t * h = qml_sha256_new();
    uint16_t fa[2] = { m->format, m->arch };
    qml_sha256_update(h, fa, sizeof fa);
    qml_hparams_t hp = m->hparams;
    // the fields up to yarn_exact as before; fields appended later only when set, so a model without them keeps its fingerprint
    // (stored sessions and weight images stay valid)
    qml_sha256_update(h, &hp, offsetof(qml_hparams_t, rope_freq_base_hw));
    if (QML_FLOAT_NOT_EQ(hp.rope_freq_base_hw, 0.0f))
        qml_sha256_update(h, &hp.rope_freq_base_hw, sizeof hp.rope_freq_base_hw);
    if (hp.mhc_n_stream || hp.ssm_decay_rank || hp.attn_layer_mask || QML_FLOAT_NOT_EQ(hp.act_beta, 0.0f))
        qml_sha256_update(h, QML_PTR_CAST(const uint8_t *, &hp) + offsetof(qml_hparams_t, mhc_n_stream),
                          offsetof(qml_hparams_t, steer_alpha) - offsetof(qml_hparams_t, mhc_n_stream));
    if (QML_FLOAT_NOT_EQ(hp.steer_alpha, 0.0f))
        qml_sha256_update(h, &hp.steer_alpha, sizeof hp.steer_alpha);
    if (QML_FLOAT_NOT_EQ(hp.steer_alpha_off, 0.0f))
        qml_sha256_update(h, &hp.steer_alpha_off, sizeof hp.steer_alpha_off);
    if (hp.mhc_rank || hp.ple_kind || hp.idx_n_head || hp.ssm_gate_sigmoid)
    {
        // field by field: no padding bytes in the hash
        const uint32_t q4[14] = { hp.mhc_rank, hp.ple_kind, hp.ple_ngram, hp.ple_heads, hp.ple_vocab_base, hp.ple_dim, hp.ple_conv,
                                  hp.ple_eos, hp.ple_seed, hp.ssm_gate_sigmoid, hp.idx_n_head, hp.idx_head_dim, hp.idx_budget, hp.idx_group };
        qml_sha256_update(h, q4, sizeof q4);
        qml_sha256_update(h, &hp.ple_layer_mask, sizeof hp.ple_layer_mask);
    }
    if (hp.mtp_layers)
        qml_sha256_update(h, &hp.mtp_layers, sizeof hp.mtp_layers);
    for (uint32_t i = 0; i < m->n_tensors; i++)
    {
        const qml_tensor_desc_t & t = m->tensors[i];
        qml_sha256_update(h, t.name, strnlen(t.name, sizeof t.name));
        int64_t ne[QML_MAX_DIMS];
        memcpy(ne, t.ne, sizeof ne);
        qml_sha256_update(h, ne, sizeof ne);
        uint64_t meta[2] = { t.dtype, t.n_bytes };
        qml_sha256_update(h, meta, sizeof meta);
    }
    const uint32_t samples = 64;
    const uint64_t window = 1u << 20;
    for (uint32_t s = 0; s < samples && m->n_tensors; s++)
    {
        uint32_t idx = QML_CAST(uint32_t, QML_CAST(uint64_t, s) * m->n_tensors / samples);
        uint64_t nb = 0;
        const uint8_t * p = QML_PTR_CAST(const uint8_t *, m->ops->map_tensor(QML_CONST_CAST(qml_model_base_t *, m), idx, &nb));
        if (!p)
        {
            uint8_t tmp[32];
            qml_sha256_final(h, tmp);
            return QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO);
        }
        // middle of the tensor: avoids identical leading rows across tensors
        uint64_t off = nb > window ? (nb - window) / 2 : 0;
        qml_sha256_update(h, p + off, nb > window ? window : nb);
    }
    qml_sha256_final(h, out);
    return QML_OK;
}
