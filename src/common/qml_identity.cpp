// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_identity.cpp — identity key: tenant::user[::agent]::session.

#include "qml/qml_identity.h"
#include "common/qml_common.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : part_ok
//validates one identity part
//  in: s — part (may be NULL)
//  in: max — size of the field
//  in: optional — empty part allowed
// out: true if usable
//------------------------------------------------------------
bool part_ok(const char * s, size_t max, bool optional)
{
    if (!s || !*s)
        return optional;
    size_t n = strlen(s);
    return n < max && !strstr(s, QML_IDENTITY_SEP);
}

//------------------------------------------------------------
//Func : copy_part
//copies a part into a fixed field (truncates to max - 1, NUL-terminates)
//  in: dst, max — field
//  in: src — part (may be NULL)
// out: none
//------------------------------------------------------------
void copy_part(char * dst, size_t max, const char * src)
{
    size_t n = src ? strlen(src) : 0;
    if (n >= max) n = max - 1;
    if (n) memcpy(dst, src, n);
    dst[n] = '\0';
}
} // namespace

//------------------------------------------------------------
//Func : qml_identity_format
//textual key tenant::user[::agent]::session
//  in: id — identity
//  in: buf (out), buf_size — destination
// out: characters written (excluding NUL), or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
extern "C" int qml_identity_format(const qml_identity_t * id, char * buf, size_t buf_size)
{
    int n = id->agent_id[0]
            ? snprintf(buf, buf_size, "%s::%s::%s::%s", id->tenant_id, id->user_id, id->agent_id, id->session_id)
            : snprintf(buf, buf_size, "%s::%s::%s", id->tenant_id, id->user_id, id->session_id);
    if (n < 0 || QML_CAST(size_t, n) >= buf_size)
        return QML_ERR_SHORT_BUFFER;
    return n;
}

//------------------------------------------------------------
//Func : qml_identity_hash
//64-bit FNV-1a over the textual key
//  in: id — identity (hash field ignored)
// out: hash
//------------------------------------------------------------
extern "C" uint64_t qml_identity_hash(const qml_identity_t * id)
{
    char key[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + QML_SESSION_ID_MAX + 8];
    int n = qml_identity_format(id, key, sizeof key);
    return qml_fnv1a64(QML_FNV1A64_INIT, key, n > 0 ? QML_CAST(size_t, n) : 0);
}

//------------------------------------------------------------
//Func : qml_identity_scope_hash
//  in: id — identity
// out: FNV-1a 64 of "tenant::user::agent"
//------------------------------------------------------------
extern "C" uint64_t qml_identity_scope_hash(const qml_identity_t * id)
{
    char key[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + 8];
    int n = snprintf(key, sizeof key, "%s::%s::%s", id->tenant_id, id->user_id, id->agent_id);
    return qml_fnv1a64(QML_FNV1A64_INIT, key, n > 0 ? QML_CAST(size_t, n) : 0);
}

//------------------------------------------------------------
//Func : qml_identity_set
//fills an identity from its parts and computes the hash
//  in: id (out) — identity
//  in: tenant_id, user_id, session_id — required parts
//  in: agent_id — optional part (NULL or "")
// out: QML_OK, QML_ERR_INVALID_ARG (empty, too long, or contains "::")
//------------------------------------------------------------
extern "C" qml_status_t qml_identity_set(qml_identity_t * id, const char * tenant_id, const char * user_id,
                                         const char * agent_id, const char * session_id)
{
    if (!id || !part_ok(tenant_id, QML_TENANT_ID_MAX, false) || !part_ok(user_id, QML_USER_ID_MAX, false)
        || !part_ok(agent_id, QML_AGENT_ID_MAX, true) || !part_ok(session_id, QML_SESSION_ID_MAX, false))
        return qml_error_set(QML_ERR_INVALID_ARG, "identity part empty, too long or contains '::'");
    memset(id, 0, sizeof *id);
    copy_part(id->tenant_id, QML_TENANT_ID_MAX, tenant_id);
    copy_part(id->user_id, QML_USER_ID_MAX, user_id);
    copy_part(id->agent_id, QML_AGENT_ID_MAX, agent_id);
    copy_part(id->session_id, QML_SESSION_ID_MAX, session_id);
    id->hash = qml_identity_hash(id);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_identity_parse
//parses a textual key: 4 parts (with agent), 3 parts, or the legacy 2-part qml-router key
//  in: id (out) — identity
//  in: key — textual key
//  in: default_tenant — tenant for the 2-part form
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
extern "C" qml_status_t qml_identity_parse(qml_identity_t * id, const char * key, const char * default_tenant)
{
    if (!id || !key)
        return qml_error_set(QML_ERR_INVALID_ARG, "identity_parse: null argument");
    std::vector<std::string> parts;
    std::string s(key);
    size_t start = 0;
    for (;;)
    {
        size_t p = s.find(QML_IDENTITY_SEP, start);
        parts.push_back(s.substr(start, p == std::string::npos ? std::string::npos : p - start));
        if (p == std::string::npos) break;
        start = p + 2;
    }
    switch (parts.size())
    {
    case 4: return qml_identity_set(id, parts[0].c_str(), parts[1].c_str(), parts[2].c_str(), parts[3].c_str());
    case 3: return qml_identity_set(id, parts[0].c_str(), parts[1].c_str(), "", parts[2].c_str());
    case 2: return qml_identity_set(id, default_tenant, parts[0].c_str(), "", parts[1].c_str());  // legacy qml-router
    default:
        return qml_error_set(QML_ERR_INVALID_ARG, "identity key '%s' must have 2..4 parts", key);
    }
}
