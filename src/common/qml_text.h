// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_text.h
//
// Text the engine puts in front of the model (records block headers, its short replies, reference data header) and
// the word lists of its searches, kept out of the code: src/model/text/<lang>.json built into the binary, keys in
// src/model/text/README.md. QML_TEXT_DIR names a directory whose <lang>.json files replace keys of the built-in ones
// (an operator's wording). Read once, on first use; strings stay valid for the process.

#ifndef QML_TEXT_H
#define QML_TEXT_H

#include "qml/qml_types.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_lang_t
//------------------------------------------------------------
typedef enum
{
    QML_LANG_KO = 0,
    QML_LANG_EN = 1,
    QML_LANG_COUNT
} qml_lang_t;

//------------------------------------------------------------
//Func : qml_text
//  in: key — "records.header", ...; lang
// out: the text in that language, else in the other one, else "" (never NULL)
//------------------------------------------------------------
QML_API const char * qml_text(const char * key, qml_lang_t lang);

//------------------------------------------------------------
//Func : qml_text_list_n / qml_text_list_at
//a word list, the languages' entries together (Korean first)
//  in: key — "memory.stop_words", ...; i — entry
// out: number of entries / entry i (NULL past the end)
//------------------------------------------------------------
QML_API size_t qml_text_list_n(const char * key);
QML_API const char * qml_text_list_at(const char * key, size_t i);

//------------------------------------------------------------
//Func : qml_text_status
// out: "" when the texts loaded, else what went wrong (a QML_TEXT_DIR file that does not parse)
//------------------------------------------------------------
const char * qml_text_status(void);

QML_EXTERN_C_END

#endif // QML_TEXT_H
