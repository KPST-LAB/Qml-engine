// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_yaml.h
//
// YAML text to JSON text, for the server's own documents (docs/qml-openapi.yaml served as /openapi.json). The part of
// YAML those documents use: block mappings and sequences, flow mappings and sequences ({a: 1}, [a, b]), plain, single-
// and double-quoted scalars (also over several lines), literal (|) and folded (>) block scalars with chomping (-, +),
// comments, a leading "---". Not taken: anchors and aliases, tags, explicit keys ("? "), several documents. Plain
// scalars get the YAML 1.2 core types: null (null, Null, NULL, ~, empty), true / false (also True, TRUE ...), integers
// (decimal, 0x, 0o), floats (also .inf, .nan); everything else is a string.

#ifndef QML_YAML_H
#define QML_YAML_H

#include "qml/qml_platform.h"

#include <string>

//------------------------------------------------------------
//Func : qml_yaml_to_json
//  in: text, n — the YAML document; json (out) — the same document as compact JSON (mapping keys in their order);
//      err (out, may be NULL) — "line N: reason" when it fails
// out: true when converted
//------------------------------------------------------------
QML_API bool qml_yaml_to_json(const char * text, size_t n, std::string * json, std::string * err);

#endif
