// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// security/qml_auth.h — who is calling (identity verification; docs/manual/accounts.md)
//
// Three modes (qml_server_params_t.auth_mode):
//   KEY      API keys: one key (api_key) and / or a key file with lines "KEY" or "TENANT KEY".
//            A key bound to a tenant fixes the tenant (another X-QML-Tenant is refused). The
//            identity headers are not verified in this mode, so a role above "user"
//            (X-QML-Role tenant / service / root) is refused unless trust_identity_headers is set
//            (development behind a trusted gateway only).
//   JWT      Authorization: Bearer <JWT> signed by a key of the JWKS file (RS256, ES256, EdDSA;
//            HS256 with an "oct" key). Checked: signature (alg must match the key type, "none"
//            refused), exp / nbf (60 s skew), iss and aud when configured. Identity from the
//            claims: "tenant" (required), "sub" -> user (required), "agent", "role" (default
//            user). X-QML-* identity headers are ignored.
//   GATEWAY  a gateway in front (mTLS ends there) passes X-QML-Tenant / User / Agent / Role with
//            X-QML-Auth-Time (unix seconds, 60 s window) and X-QML-Signature = hex
//            HMAC-SHA256(secret, method \n uri \n tenant \n user \n agent \n role \n time).

#ifndef QML_AUTH_H
#define QML_AUTH_H

#include "qml/qml_identity.h"

#include <functional>
#include <string>

typedef enum
{
    QML_AUTH_KEY     = 0,
    QML_AUTH_JWT     = 1,
    QML_AUTH_GATEWAY = 2,
} qml_auth_mode_t;

struct qml_auth;

//------------------------------------------------------------
//Type : qml_auth_config_t — what qml_auth_create reads
//------------------------------------------------------------
struct qml_auth_config_t
{
    int         mode = QML_AUTH_KEY;     // qml_auth_mode_t
    bool        trust_headers = false;   // KEY: accept X-QML-Role above user
    std::string api_key;                 // KEY: one key, "" = none
    std::string file;                    // KEY: key file / JWT: JWKS file / GATEWAY: secret file
    std::string issuer, audience;        // JWT: required values, "" = not checked
    std::string default_tenant;          // KEY: tenant when no header and no key binding
};

//------------------------------------------------------------
//Func : qml_auth_create
//  in: c — configuration; out (out) — verifier; err (out) — reason on failure
// out: true on success
//------------------------------------------------------------
QML_API bool qml_auth_create(const qml_auth_config_t & c, qml_auth ** out, std::string * err);

//------------------------------------------------------------
//Func : qml_auth_destroy
//  in: a — verifier (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_auth_destroy(qml_auth * a);

//------------------------------------------------------------
//Func : qml_auth_check
//the principal of one request
//  in: a — verifier; method — "GET" / "POST" ...; uri — request URI as received
//  in: header — request header by name ("" when absent); now — unix seconds
//  in: who (out) — principal; why (out) — reason when refused (no secrets in it)
// out: 0, or the HTTP status to answer (401 not authenticated, 403 not allowed, 400 malformed)
//------------------------------------------------------------
QML_API int qml_auth_check(const qml_auth * a, const char * method, const char * uri,
                   const std::function<std::string(const char *)> & header, uint64_t now, qml_principal_t * who,
                   std::string * why);

//------------------------------------------------------------
//Func : qml_auth_hmac_hex
//hex HMAC-SHA256 (gateway signatures; also used by tests and the gateway side)
//  in: key, msg
// out: 64 lowercase hex digits
//------------------------------------------------------------
std::string qml_auth_hmac_hex(const std::string & key, const std::string & msg);

#endif // QML_AUTH_H
