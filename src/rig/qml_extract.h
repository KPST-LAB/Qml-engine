// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_extract.h — text of an uploaded reference file (file upload)
//
// Formats, by content first (zip / %PDF), then by the hint (file extension or MIME type):
//   txt, md, csv, tsv, json, xml   UTF-8 text as is (a UTF-8 BOM is dropped; invalid UTF-8 refused)
//   html, htm                      tags removed, script / style dropped, entities decoded, blocks as lines
//   docx                           word/document.xml: paragraphs as lines, tabs, breaks
//   pptx                           ppt/slides/slideN.xml in slide order: text runs, paragraphs as lines
//   xlsx                           worksheets in order: rows as lines, cells joined by tabs (shared strings,
//                                  inline strings, numbers)
//   pdf                            through an external pdftotext (qml_serve --pdf-tool), run without a shell,
//                                  30 s and 32 MiB of output at most; refused when no tool is set
// Office files are zip archives read here (stored and deflate entries, own inflate); entries are
// bounded (64 MiB unpacked per entry, 256 MiB in all) so a crafted archive cannot exhaust memory.

#ifndef QML_EXTRACT_H
#define QML_EXTRACT_H

#include "qml/qml_types.h"

#include <stddef.h>
#include <stdint.h>
#include <string>

//------------------------------------------------------------
//Func : qml_extract_text
//  in: data, n — file bytes; hint — extension or MIME type ("docx", "application/pdf", "" = by content)
//  in: pdf_tool — pdftotext path ("" = PDF refused); out (out) — UTF-8 text; format (out) — format used
// out: QML_OK, QML_ERR_UNSUPPORTED (format, or PDF without a tool), QML_ERR_FORMAT (damaged file, bad UTF-8),
//      QML_ERR_TOO_LARGE (bounds), QML_ERR_IO (the PDF tool failed or timed out)
//------------------------------------------------------------
QML_API qml_status_t qml_extract_text(const uint8_t * data, size_t n, const std::string & hint, const std::string & pdf_tool,
                              std::string * out, std::string * format);

//------------------------------------------------------------
//Func : qml_inflate
//raw DEFLATE (RFC 1951) of a zip entry
//  in: in, n — compressed bytes; max_out — bound of the output; out (out) — bytes
// out: QML_OK, QML_ERR_FORMAT (damaged stream), QML_ERR_TOO_LARGE (above max_out)
//------------------------------------------------------------
qml_status_t qml_inflate(const uint8_t * in, size_t n, size_t max_out, std::string * out);

#endif // QML_EXTRACT_H
