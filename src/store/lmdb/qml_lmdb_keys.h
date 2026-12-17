// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/lmdb/qml_lmdb_keys.h
//
// Key and file-name formats of the LMDB blob backend (store/lmdb/qml_lmdb_store.cpp).
// Record key of a segment: "<owner_hash 16 hex>.<seg_id 8 hex>#<record 6 digits>", 32 bytes;
// record #000000 is the head (lmdb_head_t), #000001… the payload chunks.
// One data file per session: "<dir>/<owner_hash 16 hex>.mdb" (MDB_NOSUBDIR, lock file beside
// it with the "-lock" suffix). A store written by an older version keeps one environment in
// <dir>/data.mdb + <dir>/lock.mdb; migrate_single splits it into session files.
// Formats only, no logic. Keys and names written by earlier versions must stay readable: a
// change here is a change of the on-disk format.

#ifndef QML_LMDB_KEYS_H
#define QML_LMDB_KEYS_H

//------------------------------------------------------------
//Func : QML_LMDB_REC_KEY_FMT
//snprintf format of a record key (rec_key); arguments: unsigned long long owner_hash,
//uint32_t seg_id, uint32_t record index (0 = head)
//------------------------------------------------------------
#define QML_LMDB_REC_KEY_FMT "%016llx.%08x#%06u"

//------------------------------------------------------------
//Func : QML_LMDB_REC_KEY_LEN
//bytes of a record key made by QML_LMDB_REC_KEY_FMT (16 + 1 + 8 + 1 + 6)
//------------------------------------------------------------
#define QML_LMDB_REC_KEY_LEN 32

//------------------------------------------------------------
//Func : QML_LMDB_REC_INDEX_DIGITS
//digits of the record index at the end of a key (seg_prefix cuts them off)
//------------------------------------------------------------
#define QML_LMDB_REC_INDEX_DIGITS 6

//------------------------------------------------------------
//Func : QML_LMDB_HEAD_SUFFIX
//end of the key of a head record (qml_lmdb_sweep picks heads by it)
//------------------------------------------------------------
#define QML_LMDB_HEAD_SUFFIX "#000000"

//------------------------------------------------------------
//Func : QML_LMDB_HEAD_SUFFIX_POS
//offset of QML_LMDB_HEAD_SUFFIX inside a record key (16 + 1 + 8)
//------------------------------------------------------------
#define QML_LMDB_HEAD_SUFFIX_POS 25

//------------------------------------------------------------
//Func : QML_LMDB_SESSION_FILE_FMT
//snprintf format of a session's data file, appended to the store directory (file_of);
//argument: unsigned long long owner_hash
//------------------------------------------------------------
#define QML_LMDB_SESSION_FILE_FMT "/%016llx.mdb"

//------------------------------------------------------------
//Func : QML_LMDB_FILE_SUFFIX
//suffix of a session data file name (lb_sweep lists the session files by it)
//------------------------------------------------------------
#define QML_LMDB_FILE_SUFFIX ".mdb"

//------------------------------------------------------------
//Func : QML_LMDB_SESSION_FILE_NAME_LEN
//characters of a session data file name without the directory (16 hex + ".mdb")
//------------------------------------------------------------
#define QML_LMDB_SESSION_FILE_NAME_LEN 20

//------------------------------------------------------------
//Func : QML_LMDB_LOCK_SUFFIX
//suffix LMDB gives the lock file of an MDB_NOSUBDIR data file (drop deletes both)
//------------------------------------------------------------
#define QML_LMDB_LOCK_SUFFIX "-lock"

//------------------------------------------------------------
//Func : QML_LMDB_SINGLE_DATA_FILE
//data file of the one-environment store of older versions, appended to the store directory
//(migrate_single)
//------------------------------------------------------------
#define QML_LMDB_SINGLE_DATA_FILE "/data.mdb"

//------------------------------------------------------------
//Func : QML_LMDB_SINGLE_LOCK_FILE
//lock file of the one-environment store of older versions, appended to the store directory
//(migrate_single)
//------------------------------------------------------------
#define QML_LMDB_SINGLE_LOCK_FILE "/lock.mdb"

#endif // QML_LMDB_KEYS_H
