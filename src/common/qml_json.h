// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_json.h
//
// Small JSON reader (RFC 8259: objects, arrays, strings with \uXXXX and
// surrogate pairs, numbers, true / false / null) into a DOM, and a string
// escaper for writing. Depth and size are bounded by the caller's body
// limit; nesting deeper than QML_JSON_MAX_DEPTH is rejected.

#ifndef QML_JSON_H
#define QML_JSON_H

#include "qml/qml_platform.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

#define QML_JSON_MAX_DEPTH 64

//------------------------------------------------------------
//Type : qml_json_t — one JSON value
//------------------------------------------------------------
struct qml_json_t
{
    enum kind_t { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool                                b = false;
    double                              num = 0.0;
    std::string                         str;
    std::vector<qml_json_t>             arr;
    std::vector<std::pair<std::string, qml_json_t>> obj;   // insertion order kept

    //------------------------------------------------------------
    //Func : get
    //  in: key — member name
    // out: member value, NULL when absent or not an object
    //------------------------------------------------------------
    QML_API const qml_json_t * get(const char * key) const;
};

//------------------------------------------------------------
//Func : qml_json_parse
//  in: text, len — UTF-8 input
//  in: out (out) — value
//  in: err (out) — message on failure (NULL allowed)
// out: true on success (whole input consumed, trailing white space allowed)
//------------------------------------------------------------
QML_API bool qml_json_parse(const char * text, size_t len, qml_json_t * out, std::string * err);

//------------------------------------------------------------
//Func : qml_json_escape
//appends a JSON string literal (quotes included); invalid UTF-8 bytes become U+FFFD
//  in: out — destination; s, n — text
// out: none
//------------------------------------------------------------
QML_API void qml_json_escape(std::string & out, const char * s, size_t n);

//------------------------------------------------------------
//Func : qml_json_int
//an integer from a JSON number checked before any conversion (a number outside the integer type makes the C++
//conversion undefined)
//  in: v — value (may be NULL); lo, hi — accepted range (within +-9.2e18); out (out) — the value, unchanged when false
// out: true when v is a whole number in [lo, hi]
//------------------------------------------------------------
QML_API bool qml_json_int(const qml_json_t * v, int64_t lo, int64_t hi, int64_t * out);

//------------------------------------------------------------
//Func : qml_json_dump
//  in: v — value
// out: compact JSON text (object members in their order)
//------------------------------------------------------------
QML_API std::string qml_json_dump(const qml_json_t & v);

#endif // QML_JSON_H
