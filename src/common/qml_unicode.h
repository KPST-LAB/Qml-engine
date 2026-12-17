// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_unicode.h — Unicode support of the native tokenizer
// (internal, C++). General category / White_Space lookup through a 2-stage
// table (49 KiB, one load per code point instead of a range search), UTF-8
// decoding that keeps invalid bytes, and NFC with an all-stable fast check.
// Tables: tools/gen_unicode_tables.py.

#ifndef QML_UNICODE_H
#define QML_UNICODE_H

#include "qml/qml_platform.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_gc_t — Unicode general category (value order of the generated table)
//------------------------------------------------------------
enum qml_gc_t
{
    QML_GC_CN, QML_GC_LU, QML_GC_LL, QML_GC_LT, QML_GC_LM, QML_GC_LO, QML_GC_MN, QML_GC_MC, QML_GC_ME,
    QML_GC_ND, QML_GC_NL, QML_GC_NO, QML_GC_PC, QML_GC_PD, QML_GC_PS, QML_GC_PE, QML_GC_PI, QML_GC_PF,
    QML_GC_PO, QML_GC_SM, QML_GC_SC, QML_GC_SK, QML_GC_SO, QML_GC_ZS, QML_GC_ZL, QML_GC_ZP, QML_GC_CC,
    QML_GC_CF, QML_GC_CS, QML_GC_CO,
};

#define QML_UC_GC_MASK   0x1F
#define QML_UC_SPACE     0x20     // White_Space
#define QML_UC_NFC_SLOW  0x40     // may change under NFC
#define QML_UC_INVALID   0x80     // pseudo code point for an invalid UTF-8 byte

// category bit sets (1u << gc) used by the pre-tokenizer classes
#define QML_GCM(g)       (1u << (g))
#define QML_GCM_L        (QML_GCM(QML_GC_LU) | QML_GCM(QML_GC_LL) | QML_GCM(QML_GC_LT) | QML_GCM(QML_GC_LM) | QML_GCM(QML_GC_LO))
#define QML_GCM_M        (QML_GCM(QML_GC_MN) | QML_GCM(QML_GC_MC) | QML_GCM(QML_GC_ME))
#define QML_GCM_N        (QML_GCM(QML_GC_ND) | QML_GCM(QML_GC_NL) | QML_GCM(QML_GC_NO))
#define QML_GCM_P        (QML_GCM(QML_GC_PC) | QML_GCM(QML_GC_PD) | QML_GCM(QML_GC_PS) | QML_GCM(QML_GC_PE) | \
                          QML_GCM(QML_GC_PI) | QML_GCM(QML_GC_PF) | QML_GCM(QML_GC_PO))
#define QML_GCM_S        (QML_GCM(QML_GC_SM) | QML_GCM(QML_GC_SC) | QML_GCM(QML_GC_SK) | QML_GCM(QML_GC_SO))
#define QML_GCM_Z        (QML_GCM(QML_GC_ZS) | QML_GCM(QML_GC_ZL) | QML_GCM(QML_GC_ZP))
#define QML_GCM_C        (QML_GCM(QML_GC_CN) | QML_GCM(QML_GC_CC) | QML_GCM(QML_GC_CF) | QML_GCM(QML_GC_CS) | QML_GCM(QML_GC_CO))

//------------------------------------------------------------
//Type : qml_cp_t — one decoded code point with its byte span
//------------------------------------------------------------
struct qml_cp_t
{
    uint32_t cp;     // code point; an invalid byte b is kept as 0xFFFFFF00 | b
    uint32_t off;    // byte offset in the decoded text
    uint8_t  len;    // bytes
    uint8_t  uc;     // qml_uc_props(cp)
    uint8_t  gc;     // uc & QML_UC_GC_MASK (cached)
    uint8_t  reserved;
};

//------------------------------------------------------------
//Func : qml_uc_props
//table value of a code point
//  in: cp — code point (<= 0x10FFFF)
// out: general category | QML_UC_SPACE | QML_UC_NFC_SLOW
//------------------------------------------------------------
QML_API uint8_t qml_uc_props(uint32_t cp);

//------------------------------------------------------------
//Func : qml_uc_table_tag
//identity of the generated tables (goes into the tokenizer fingerprint)
//  in: (none)
// out: tag string ("gc=regex-... nfc=tokenizers-... ccc=unicodedata-...")
//------------------------------------------------------------
QML_API const char * qml_uc_table_tag();

//------------------------------------------------------------
//Func : qml_utf8_decode
//decodes UTF-8 into code points; every invalid byte becomes one pseudo code
//point (QML_UC_INVALID, category Cn) so byte-level encoding still covers it.
//ASCII runs are decoded 32 bytes at a time when AVX2 is available.
//  in: s, n — bytes
//  in: out (out) — code points (cleared first)
// out: QML_UC_NFC_SLOW / QML_UC_INVALID bits when any code point has them
//------------------------------------------------------------
QML_API uint8_t qml_utf8_decode(const uint8_t * s, size_t n, std::vector<qml_cp_t> & out);

//------------------------------------------------------------
//Func : qml_utf8_put
//appends the UTF-8 encoding of a code point (a pseudo code point appends its byte)
//  in: s — destination
//  in: cp — code point
// out: none
//------------------------------------------------------------
void qml_utf8_put(std::string & s, uint32_t cp);

//------------------------------------------------------------
//Func : qml_utf8_cut
//the first bytes of a text, not ending inside a multi-byte character
//  in: s — text; n — byte limit
// out: at most n bytes of s (all of it when it fits)
//------------------------------------------------------------
QML_API std::string qml_utf8_cut(const std::string & s, size_t n);

//------------------------------------------------------------
//Func : qml_utf8_sanitize
//replaces ill-formed UTF-8 with U+FFFD, one per maximal subpart (Unicode
//"best practice", the rule of Python errors="replace" and WHATWG)
//  in: s, n — bytes
//  in: out (out) — well-formed UTF-8 (cleared first)
// out: none
//------------------------------------------------------------
QML_API void qml_utf8_sanitize(const uint8_t * s, size_t n, std::string & out);

//------------------------------------------------------------
//Func : qml_nfc
//Unicode NFC (canonical decomposition, canonical ordering, canonical
//composition; Hangul algorithmic). Invalid bytes pass through unchanged.
//  in: cps — decoded text
//  in: out (out) — NFC text as UTF-8 (cleared first)
// out: none
//------------------------------------------------------------
QML_API void qml_nfc(const std::vector<qml_cp_t> & cps, std::string & out);

#endif // QML_UNICODE_H
