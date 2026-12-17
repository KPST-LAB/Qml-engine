// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_tokenlog.h
//
// Token / State Manager API (state/ module): the token log is the
// canonical session state, append-only, stored as rows of
// qml_token_rec_t and read back as a QTF view (qml_qtf.h). The op record
// keeps qml-router's replayable KV operation log.

#ifndef QML_TOKENLOG_H
#define QML_TOKENLOG_H

#include "qml_qtf.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_op_type_t
//KV-affecting operations (kept from qml-router qml_format.h)
//------------------------------------------------------------
typedef enum
{
    QML_OP_DECODE   = 0, // tokens appended
    QML_OP_SEQ_ADD  = 1, // position shift
    QML_OP_SEQ_RM   = 2, // range removal
    QML_OP_SEQ_CP   = 3, // sequence copy
    QML_OP_SEQ_KEEP = 4, // keep-only
    QML_OP_SEQ_DIV  = 5, // position divide
    QML_OP_CLEAR    = 6, // full clear
    QML_OP_TRIM     = 7, // TAWT moved a turn range to the archive
} qml_op_type_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_op_record_t
//one replayable operation, ordered by seq_no within a session
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;   // qml_identity_t.hash
    int64_t  seq_no;       // monotonically increasing per session
    int64_t  timestamp;    // unix epoch microseconds
    int32_t  seq_id;
    int32_t  seq_id_dst;   // QML_OP_SEQ_CP only
    int32_t  p0;           // range start
    int32_t  p1;           // range end
    int32_t  delta;        // SEQ_ADD shift or SEQ_DIV divisor
    uint8_t  op_type;      // qml_op_type_t
    uint8_t  reserved[3];
} qml_op_record_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_op_record_t) == 48, "qml_op_record_t layout");

// The token log is written and read through the store ops log_append / log_read /
// log_trim_to_archive / archive_read / archive_append (qml_store.h).

QML_EXTERN_C_END

#endif // QML_TOKENLOG_H
