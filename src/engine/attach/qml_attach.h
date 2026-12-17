// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/attach/qml_attach.h — files attached to chats (images, PDFs, documents)
//
// A file a user attaches is kept as one file of <store>/attachments/ (0600) and one row of
// attachments.db (owner, chat, name, type, size, SHA-256). Only its owner reads it (a SERVICE
// principal too). The model reads an attachment with the server's read_attachment tool: the text of
// a document (qml_extract), or of an image / scanned PDF through the OCR tool server; the text is
// kept with the row so a file is read once.
// Attachments are not encrypted by the session encryption option.

#ifndef QML_ATTACH_H
#define QML_ATTACH_H

#include "qml/qml_identity.h"
#include "security/qml_keyring.h"

#include <cstdint>
#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_attach_meta_t — one attachment
//------------------------------------------------------------
struct qml_attach_meta_t
{
    std::string id;             // "att_" + 16 hex digits
    std::string tenant, user, agent, chat_id;
    std::string name, mime, sha256;
    uint64_t    bytes = 0;
    int64_t     created = 0;
    bool        has_text = false;   // extracted text kept
    // library fields
    std::string tags;               // comma-separated
    std::string description;
    int64_t     updated = 0;        // name / tags / description changed (unix seconds), 0 = never
    uint64_t    text_bytes = 0;     // size of the kept text
    std::string index_state;        // reference index (RAG): "" none, "pending", "ready", "failed", "empty"
    uint32_t    index_chunks = 0;
    int64_t     index_at = 0;
    std::string index_error;
    std::string scope = "user";     // user: the owner's file; tenant: a shared file of the tenant
    uint32_t    num = 0;            // file number in the tenant: the model sees the file as FILE-<num> (qml_attach_label)
    bool        encrypted = false;  // stored encrypted (tenant policy encrypt_at_rest): file and kept text under its DEK
};

//------------------------------------------------------------
//Type : qml_attach_member_t — a user who may read (and with can_write, change) the tenant's shared files
//------------------------------------------------------------
struct qml_attach_member_t
{
    std::string user;
    bool        can_write = false;
};

//------------------------------------------------------------
//Type : qml_attach_change_t — one change of the file library
//------------------------------------------------------------
struct qml_attach_change_t
{
    int64_t     seq = 0, t_us = 0;
    std::string actor, action, att_id, detail;
};

//------------------------------------------------------------
//Type : qml_attach_filter_t — a library listing (qml_attach_find)
//------------------------------------------------------------
struct qml_attach_filter_t
{
    std::string chat_id;            // "" = every chat
    std::string name_part;          // part of the file name, case-insensitive
    std::string mime_prefix;        // "image/", "application/pdf"
    std::string tag;                // one tag
    std::string scope = "user";     // user / tenant / all
    int64_t     after = 0;          // created at or after (unix seconds)
    int64_t     before = 0;         // created before, 0 = no bound
    int64_t     cursor_created = 0; // the previous page's last row (qml_attach_find next_*), "" = first page
    std::string cursor_id;
    uint32_t    limit = 100;
};

struct qml_attach;
typedef struct qml_attach qml_attach_t;

//------------------------------------------------------------
//Func : qml_attach_open
//  in: dir — store directory (attachments.db and attachments/ are made there); out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_attach_open(const char * dir, qml_attach_t ** out);

//------------------------------------------------------------
//Func : qml_attach_close
//  in: a (NULL allowed)
// out: none
//------------------------------------------------------------
void qml_attach_close(qml_attach_t * a);

//------------------------------------------------------------
//Func : qml_attach_put
//  in: a; who — owner; chat_id — the app's chat ("" = none); name; mime — "" = sniffed from the bytes /
//      name; data, n; out (out) — the owner's existing attachment when it has the same bytes (SHA-256)
//  in: scope — user, or tenant (a shared file: tenant administrators and members with write)
// out: QML_OK, QML_ERR_INVALID_ARG (empty, bad name), QML_ERR_DENIED (tenant scope without write), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_put(qml_attach_t * a, const qml_principal_t * who, const std::string & chat_id, const std::string & name,
                            const std::string & mime, const void * data, size_t n, qml_attach_meta_t * out,
                            const std::string & scope = "user");

//------------------------------------------------------------
//Func : qml_attach_get
//  in: a; who; id; meta (out); data (out, NULL = not read)
// out: QML_OK, QML_ERR_NOT_FOUND (none, or not the caller's), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_get(qml_attach_t * a, const qml_principal_t * who, const std::string & id, qml_attach_meta_t * meta,
                            std::string * data);

//------------------------------------------------------------
//Func : qml_attach_list
//  in: a; who; chat_id ("" = all); limit; out (out) — newest first
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_list(qml_attach_t * a, const qml_principal_t * who, const std::string & chat_id, uint32_t limit,
                             std::vector<qml_attach_meta_t> * out);

//------------------------------------------------------------
//Func : qml_attach_find
//the caller's attachments with filters, newest first, one page
//  in: a; who; f — filters; out (out); more (out) — another page follows (its cursor is the last row)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_find(qml_attach_t * a, const qml_principal_t * who, const qml_attach_filter_t & f,
                             std::vector<qml_attach_meta_t> * out, bool * more);

//------------------------------------------------------------
//Func : qml_attach_update
//name, tags or description of one of the caller's attachments (NULL keeps the value)
//  in: a; who; id; name, tags, description; out (out) — the row after the change
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG (bad name), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_update(qml_attach_t * a, const qml_principal_t * who, const std::string & id, const std::string * name,
                               const std::string * tags, const std::string * description, qml_attach_meta_t * out);

//------------------------------------------------------------
//Func : qml_attach_index_put
//state of the file's reference index (no owner check: the server's indexer, after qml_attach_get)
//  in: a; id; state; chunks; error
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_index_put(qml_attach_t * a, const std::string & id, const std::string & state, uint32_t chunks,
                                  const std::string & error);

//------------------------------------------------------------
//Func : qml_attach_copy
//a file into the other scope: one of the caller's files becomes a tenant file (write there needed), or a tenant
//file the caller reads becomes the caller's own; the original stays, the kept text goes along
//  in: a; who; id; scope — the target scope; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_INVALID_ARG (same scope), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_copy(qml_attach_t * a, const qml_principal_t * who, const std::string & id, const std::string & scope,
                             qml_attach_meta_t * out);

//------------------------------------------------------------
//Func : qml_attach_members_get / qml_attach_members_put
//the members of the tenant's shared files (none = every user of the tenant reads them); put replaces the list
//(tenant administrators of that tenant, root)
//  in: a; who; out (out) / members
// out: QML_OK, QML_ERR_DENIED (put), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_members_get(qml_attach_t * a, const qml_principal_t * who, std::vector<qml_attach_member_t> * out);
QML_API qml_status_t qml_attach_members_put(qml_attach_t * a, const qml_principal_t * who, const std::vector<qml_attach_member_t> & members);

//------------------------------------------------------------
//Func : qml_attach_changes
//the library's change log after a sequence number: tenant administrators and root their tenant's, a user the
//changes of their own files and the ones they made
//  in: a; who; after; limit; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_changes(qml_attach_t * a, const qml_principal_t * who, int64_t after, uint32_t limit,
                                std::vector<qml_attach_change_t> * out);

//------------------------------------------------------------
//Func : qml_attach_agent_get / qml_attach_agent_put / qml_attach_agent_delete
//an agent's default files: tenant files every chat of that agent (requests made as it) refers to. put / delete:
//tenant administrators of the tenant, root; every id must be a tenant file of the tenant
//  in: a; who; agent; ids (out / in)
// out: QML_OK, QML_ERR_NOT_FOUND (get: none set), QML_ERR_DENIED, QML_ERR_INVALID_ARG (not a tenant file), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_agent_get(qml_attach_t * a, const qml_principal_t * who, const std::string & agent, std::vector<std::string> * ids);
QML_API qml_status_t qml_attach_agent_put(qml_attach_t * a, const qml_principal_t * who, const std::string & agent, const std::vector<std::string> & ids);
QML_API qml_status_t qml_attach_agent_delete(qml_attach_t * a, const qml_principal_t * who, const std::string & agent);

//------------------------------------------------------------
//Func : qml_attach_usage
//  in: a; tenant; user — "" = the whole tenant (every scope), else that user's own files
// out: bytes stored
//------------------------------------------------------------
uint64_t qml_attach_usage(qml_attach_t * a, const std::string & tenant, const std::string & user);

//------------------------------------------------------------
//Func : qml_attach_quota_get / qml_attach_quota_put
//a tenant's attachment limits, 0 = no limit: max_bytes for every file of the tenant, max_bytes_user for the own files
//(scope user) of each user. An upload over a limit gets QML_ERR_QUOTA. put: the caller checks the right (tenant policy)
//  in: a; tenant; max_bytes, max_bytes_user (out / in)
// out: get: none; put: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API void qml_attach_quota_get(qml_attach_t * a, const std::string & tenant, uint64_t * max_bytes, uint64_t * max_bytes_user);
QML_API qml_status_t qml_attach_quota_put(qml_attach_t * a, const std::string & tenant, uint64_t max_bytes, uint64_t max_bytes_user);

//------------------------------------------------------------
//Func : qml_attach_set_crypto
//encryption at rest of the files of tenants whose policy says encrypt_at_rest:
//AES-256-GCM under one DEK per file, wrapped by the keyring's KEK (as sessions); the kept text too. A tenant that
//encrypts without a keyring: uploads refused (QML_ERR_UNSUPPORTED)
//  in: a; kr — keyring (NULL = none); encrypts — 1 when the tenant's files are encrypted; user — its argument
// out: none
//------------------------------------------------------------
void qml_attach_set_crypto(qml_attach_t * a, qml_keyring_t * kr, int (*encrypts)(void * user, const char * tenant), void * user);

//------------------------------------------------------------
//Func : qml_attach_label
//the name the model sees for a file (markers, reference lines, qml__read_attachment): FILE-<num>, an identifier of
//capital letters, a hyphen and digits that models copy whole (a 16-hex-digit id was sent back without its att_ prefix)
//  in: m — attachment
// out: "FILE-<num>" (the attachment id when it has no number)
//------------------------------------------------------------
QML_API std::string qml_attach_label(const qml_attach_meta_t & m);

//------------------------------------------------------------
//Func : qml_attach_resolve
//the attachment a model (or a client) named: a label FILE-<n> (any case, space or underscore for the hyphen) in the
//caller's tenant, an attachment id, the 16 hex digits of one, or a whole marker containing one of them
//  in: a; who; ref; id (out)
// out: QML_OK (id set; the caller's right to read is checked by qml_attach_get), QML_ERR_NOT_FOUND
//------------------------------------------------------------
QML_API qml_status_t qml_attach_resolve(qml_attach_t * a, const qml_principal_t * who, const std::string & ref, std::string * id);

//------------------------------------------------------------
//Func : qml_attach_can_write
//  in: a; who; m
// out: true when who may change or delete the file (user scope: its owner; tenant: administrators, members with write)
//------------------------------------------------------------
bool qml_attach_can_write(qml_attach_t * a, const qml_principal_t * who, const qml_attach_meta_t & m);

//------------------------------------------------------------
//Func : qml_attach_delete
//  in: a; who; id
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_delete(qml_attach_t * a, const qml_principal_t * who, const std::string & id);

//------------------------------------------------------------
//Func : qml_attach_text_get / qml_attach_text_put
//the extracted text kept with the row (put: no owner check, the caller read it with qml_attach_get)
//  in: a; id; text (out / in)
// out: QML_OK, QML_ERR_NOT_FOUND (no text yet), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_attach_text_get(qml_attach_t * a, const std::string & id, std::string * text);
QML_API qml_status_t qml_attach_text_put(qml_attach_t * a, const std::string & id, const std::string & text);

//------------------------------------------------------------
//Func : qml_attach_sniff
//  in: data, n; name
// out: MIME type by the leading bytes (PNG, JPEG, GIF, WebP, TIFF, BMP, PDF, ZIP office files by the
//      name's extension), else text/plain for UTF-8 text, else application/octet-stream
//------------------------------------------------------------
std::string qml_attach_sniff(const void * data, size_t n, const std::string & name);

#endif // QML_ATTACH_H
