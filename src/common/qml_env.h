// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_env.h
//
// Every QML_* environment variable the engine reads, in one table: name, kind (a deployment setting or a diagnosis
// switch), what applies when it is unset, what it does. Modules read them through qml_env_get (never getenv with a
// literal name), the server lists them (GET /v1/qml/env) and logs the set ones at start. qml_env_get reads the value
// now, as getenv; many modules keep the first value read (static). Switches are read by qml_env_flag and numbers by
// qml_env_int, so every switch takes the same words (2026-10-31).
// The kernels (tensor) read them too: this file and qml_env.cpp are the library qml_env, below qml_tensor.

#ifndef QML_ENV_H
#define QML_ENV_H

#include "qml/qml_types.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_env_id_t — one switch (the table in common/qml_env.cpp has the same order)
//------------------------------------------------------------
typedef enum
{
    QML_ENV_LOG_LEVEL = 0,
    QML_ENV_CPU,
    QML_ENV_CPU_THREADS,
    QML_ENV_RESTORE_THREADS,
    QML_ENV_STORE_PG,
    QML_ENV_MODEL_SPEC_DIR,
    QML_ENV_CHAT_SPEC_DIR,
    QML_ENV_IMAGE_DIR,
    QML_ENV_IMAGE_DTYPE,
    QML_ENV_SWA_RING,
    QML_ENV_DS2_ABSORB,
    QML_ENV_TEXT_DIR,
    QML_ENV_SWA_RING_MARGIN,
    QML_ENV_KV_INT8_CPU,
    QML_ENV_EXEC_SPLIT,
    QML_ENV_RIG_TRACE,
    QML_ENV_PROMPT_DUMP,
    QML_ENV_TEST_LOGITS_NAN,
    QML_ENV_DEC_EXPERT_MAJOR,
    QML_ENV_DEC_INT8_MMA,
    QML_ENV_DEC_INT8_MMA_ORDER,
    QML_ENV_DEC_BF16_MMA,
    QML_ENV_DEC_GPU_SAMPLE,
    QML_ENV_DEC_OVERLAP,
    QML_ENV_EXEC_SLOT_SPANS,
    QML_ENV_PREFIX_MAP,
    // read with getenv outside the table before 2026-10-31
    QML_ENV_NK_ATTN_ROWS,
    QML_ENV_NK_ATTN_WAY,
    QML_ENV_NK_ATTN_DEC,
    QML_ENV_NK_GDN_PATH,
    QML_ENV_NK_MV_STAGE,
    QML_ENV_NK_NO_PDL,
    QML_ENV_REQ_TRACE,
    QML_ENV_COUNT
} qml_env_id_t;

//------------------------------------------------------------
//Type : qml_env_kind_t
//------------------------------------------------------------
typedef enum
{
    QML_ENV_OPERATION = 0, // a setting of the deployment
    QML_ENV_DIAGNOSIS = 1, // comparison / trace: unset in service
} qml_env_kind_t;

//------------------------------------------------------------
//Type : qml_env_desc_t — one switch's description
//------------------------------------------------------------
typedef struct
{
    const char * name;      // "QML_RESTORE_THREADS"
    uint8_t      kind;      // qml_env_kind_t
    const char * def;       // what applies when unset
    const char * about;     // what it does
} qml_env_desc_t;

//------------------------------------------------------------
//Func : qml_env_desc
//  in: id
// out: the switch's description (NULL for an id out of range)
//------------------------------------------------------------
QML_API const qml_env_desc_t * qml_env_desc(qml_env_id_t id);

//------------------------------------------------------------
//Func : qml_env_get
//  in: id
// out: the value in the environment now, NULL when unset
//------------------------------------------------------------
QML_API const char * qml_env_get(qml_env_id_t id);

//------------------------------------------------------------
//Func : qml_env_int
//  in: id; def — when unset
// out: the value as a whole number (atoll; the words on / true / yes are 1, off / false / no are 0), def when unset
//------------------------------------------------------------
QML_API int64_t qml_env_int(qml_env_id_t id, int64_t def);

//------------------------------------------------------------
//Func : qml_env_flag
//a switch: 1 / on / true / yes (any case) and any other number than 0 turn it on; 0 / off / false / no and the empty
//string turn it off; any other text turns it on, as the presence-only reading before 2026-10-31 did
//  in: id; def — when unset
// out: 1 on, 0 off, def when unset
//------------------------------------------------------------
QML_API int qml_env_flag(qml_env_id_t id, int def);

//------------------------------------------------------------
//Func : qml_env_flag_text
//qml_env_flag's reading of a value (tests)
//  in: v — value (NULL = unset); def
// out: 1, 0 or def
//------------------------------------------------------------
int qml_env_flag_text(const char * v, int def);

QML_EXTERN_C_END

#endif // QML_ENV_H
