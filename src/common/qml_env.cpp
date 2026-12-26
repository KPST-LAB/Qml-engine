// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_env.cpp — the QML_* environment switches (see qml_env.h)

#include "common/qml_env.h"

#include <cstdlib>
#include <initializer_list>
#include <strings.h>

namespace
{
//------------------------------------------------------------
//Type : k_env — the switches, in qml_env_id_t order
//------------------------------------------------------------
const qml_env_desc_t k_env[] = {   // in the order of qml_env_id_t (indexed by it)
    { "QML_LOG_LEVEL", QML_ENV_OPERATION, "1 (info)", "least level logged: 0 debug, 1 info, 2 warn, 3 error" },
    { "QML_CPU", QML_ENV_OPERATION, "avx512 (the best the CPU has)", "highest CPU tier used: scalar, sse42, avx2, avx512 (aarch64: scalar, armv8)" },
    { "QML_CPU_THREADS", QML_ENV_OPERATION, "hardware threads", "threads of the CPU backend" },
    { "QML_RESTORE_THREADS", QML_ENV_OPERATION, "2/3 of the hardware threads, 2 to 8", "copy workers of KV restore and capture" },
    { "QML_STORE_PG", QML_ENV_OPERATION, "unset: SQLite meta", "SOCKET_DIR:DATABASE: store meta in PostgreSQL (profile PG_IPC), payload in LMDB" },
    { "QML_MODEL_SPEC_DIR", QML_ENV_OPERATION, "built-in specs only", "directory of model spec JSON files added to the built-in ones" },
    { "QML_CHAT_SPEC_DIR", QML_ENV_OPERATION, "built-in specs only", "directory of chat format spec JSON files added to the built-in ones" },
    { "QML_IMAGE_DIR", QML_ENV_OPERATION, "<model dir>/.qml", "where weight images of safetensors models are kept" },
    { "QML_IMAGE_DTYPE", QML_ENV_OPERATION, "kept (FP8 -> BF16)", "matrix type of safetensors weight images: f16, bf16, q8_0 (q8_0 with a BF16 image: Amazon Ergo's and Mistral 5's dense matrices as Q8_0 at load, compute capability 10)" },
    { "QML_SWA_RING", QML_ENV_OPERATION, "1", "0 = sliding-window layers keep their KV in the span instead of a ring" },
    { "QML_DS2_ABSORB", QML_ENV_OPERATION, "1", "0 = older DeepSeek-V2 GGUF keeps K / V per head (llama.cpp's path) instead of MLA" },
    { "QML_TEXT_DIR", QML_ENV_OPERATION, "built-in texts", "directory whose ko.json / en.json replace keys of the model-facing texts (src/model/text)" },
    { "QML_SWA_RING_MARGIN", QML_ENV_DIAGNOSIS, "the prefill pass size (at least 512)", "rows of the sliding-window ring past the window" },
    { "QML_KV_INT8_CPU", QML_ENV_DIAGNOSIS, "unset: GPU", "INT8 KV codec on the CPU (comparison with the GPU path)" },
    { "QML_EXEC_SPLIT", QML_ENV_DIAGNOSIS, "0 (no split)", "split every prefill into chunks of this many tokens" },
    { "QML_RIG_TRACE", QML_ENV_DIAGNOSIS, "unset", "log the memory search's rows and the records block (holds user text)" },
    { "QML_PROMPT_DUMP", QML_ENV_DIAGNOSIS, "unset", "directory: every request's rows as the model reads them (token log, injected records, the new "
                                                     "turn) written to <session>-<turn>.json, for a comparison with another engine (holds user text)" },
    { "QML_TEST_LOGITS_NAN", QML_ENV_DIAGNOSIS, "0 (off)",
      "tests: the Nth draw of the engine gets a NaN in its logits (the request fails, the session restores from its log)" },
    { "QML_DEC_EXPERT_MAJOR", QML_ENV_OPERATION, "the GPU table's moe_em_min_s (0 on every generation: off)",
      "MoE of the runner's decode step expert-major from this many sequences up (each used expert's rows decoded once "
      "for all its sequences, the same bits as token-major; 0 = never)" },
    { "QML_DEC_INT8_MMA", QML_ENV_OPERATION, "the GPU table's mv_mma_min_s",
      "int8 matmuls of the runner's decode step on tensor cores from this many sequences up (0 = never, dp4a)" },
    { "QML_DEC_INT8_MMA_ORDER", QML_ENV_OPERATION, "the GPU table's mv_mma_order",
      "0: the tensor-core matmuls add in the dp4a path's order (the same bits for any number of sequences); 1: their own "
      "order (faster; a sequence's bits then change when the step's sequences cross QML_DEC_INT8_MMA)" },
    { "QML_DEC_BF16_MMA", QML_ENV_OPERATION, "the GPU table's dec_bf16_mma (0 on every generation: off); Qwen4 with BF16 experts on the B200: 1",
      "1: BF16 weights of the runner's decode step on bf16 tensor cores for any number of sequences (dense matmuls with "
      "inputs rounded to bf16, experts on the short-pass expert block; batch invariant, other bits than 0)" },
    { "QML_DEC_GPU_SAMPLE", QML_ENV_OPERATION, "the GPU table's dec_gpu_sample (1 on sm90, sm100 and sm89)",
      "1: decode steps choose the next tokens on the GPU (qml_tensor_sample: seeded hash, Gumbel-max, the same token for any "
      "batch) and copy only their ids, when no request of the step asks for logprobs, a grammar, a penalty, ignore_eos or "
      "several answers; greedy tokens as on the host, drawn ones by another random stream" },
    { "QML_DEC_OVERLAP", QML_ENV_OPERATION, "the GPU table's dec_overlap (0 on every generation: off; on with --batch-invariant off, and for Qwen4 with BF16 experts on the B200 without MTP)",
      "1: with QML_DEC_GPU_SAMPLE, a decode step queues the next step of the same sequences (the tokens it chose, copied on the "
      "GPU) before its ids are read, so the GPU runs while the engine handles them; a different next step drops it. Models "
      "without recurrent layers or a sliding-window ring" },
    { "QML_EXEC_SLOT_SPANS", QML_ENV_DIAGNOSIS, "unset: identity blocks (block table per slot)",
      "1: the qml kernels address the KV pool by slot spans instead of the identity-block table "
      "(comparison)" },
    { "QML_PREFIX_MAP", QML_ENV_OPERATION, "1",
      "shared system prefixes held in GPU memory and mapped read-only into new sessions' slots, copy-on-write when a slot "
      "writes into them; 0: each new session copies the prefix from the store" },
    { "QML_NK_ATTN_ROWS", QML_ENV_DIAGNOSIS, "unset: 16 or 64 rows by the device", "rows per block of the engine's prefill attention: 16, 32, other = 64 (the same bits)" },
    { "QML_NK_ATTN_WAY", QML_ENV_DIAGNOSIS, "unset: chosen by the pass", "prefill attention of the engine: block or split (comparison)" },
    { "QML_NK_ATTN_DEC", QML_ENV_DIAGNOSIS, "unset: chosen by the step", "decode attention of the engine: split (no effect where the split-wide path runs: B200 / H200 runner prefill)" },
    { "QML_NK_GDN_PATH", QML_ENV_DIAGNOSIS, "the GPU table's gdn_tensor_core", "gated delta net kernel: tc (tensor cores) or simt (other rounding: other bits); unset or dev: a prefill pass on the device kernel set's chunk kernel where the set has one (H200; fp16 operands: other bits), simt / tc keep the tensor library's" },
    { "QML_NK_MV_STAGE", QML_ENV_DIAGNOSIS, "on", "0: the decode matvec reads weights without shared-memory staging (the same bits)" },
    { "QML_NK_NO_PDL", QML_ENV_DIAGNOSIS, "unset: programmatic dependent launch on sm90 and up", "1: kernels launched without programmatic dependent launch" },
    { "QML_REQ_TRACE", QML_ENV_DIAGNOSIS, "unset", "1: one log line per request with the time of each stage (queue, restore, prefill, decode, commit; holds the session id)" },
};
static_assert(sizeof k_env / sizeof k_env[0] == QML_ENV_COUNT, "k_env: one entry per qml_env_id_t, in its order");
//------------------------------------------------------------
//Func : word_of
//  in: v — value
// out: 1 for on / true / yes, 0 for off / false / no / "", -1 otherwise (any case)
//------------------------------------------------------------
int word_of(const char * v)
{
    if (!*v)
        return 0;
    for (const char * w : { "on", "true", "yes" })
        if (!strcasecmp(v, w))
            return 1;
    for (const char * w : { "off", "false", "no" })
        if (!strcasecmp(v, w))
            return 0;
    return -1;
}
} // namespace

//------------------------------------------------------------
//Func : qml_env_desc
//  in: id
// out: description or NULL
//------------------------------------------------------------
extern "C" const qml_env_desc_t * qml_env_desc(qml_env_id_t id)
{
    return QML_CAST(int, id) >= 0 && id < QML_ENV_COUNT ? &k_env[id] : nullptr;
}

//------------------------------------------------------------
//Func : qml_env_get
//  in: id
// out: value or NULL
//------------------------------------------------------------
extern "C" const char * qml_env_get(qml_env_id_t id)
{
    const qml_env_desc_t * d = qml_env_desc(id);
    return d ? getenv(d->name) : nullptr;
}

//------------------------------------------------------------
//Func : qml_env_int
//  in: id; def
// out: value as a number, def when unset
//------------------------------------------------------------
extern "C" int64_t qml_env_int(qml_env_id_t id, int64_t def)
{
    const char * v = qml_env_get(id);
    if (!v)
        return def;
    const int w = word_of(v);
    return w >= 0 ? w : QML_CAST(int64_t, atoll(v));
}

//------------------------------------------------------------
//Func : qml_env_flag_text
//  in: v; def
// out: 1, 0 or def
//------------------------------------------------------------
extern "C" int qml_env_flag_text(const char * v, int def)
{
    if (!v)
        return def;
    const int w = word_of(v);
    if (w >= 0)
        return w;
    char * end = nullptr;
    const long long n = strtoll(v, &end, 10);
    return end != v && *end == 0 ? n != 0 : 1;               // a number: not 0; other text: on (it was set)
}

//------------------------------------------------------------
//Func : qml_env_flag
//  in: id; def
// out: 1, 0 or def
//------------------------------------------------------------
extern "C" int qml_env_flag(qml_env_id_t id, int def)
{
    return qml_env_flag_text(qml_env_get(id), def);
}
