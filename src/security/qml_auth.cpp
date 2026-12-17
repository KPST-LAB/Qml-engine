// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// security/qml_auth.cpp — identity verification of requests (see qml_auth.h)

#include "security/qml_auth.h"
#include "common/qml_json.h"
#include "common/qml_common.h"

#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/crypto.h>
#include <openssl/ecdsa.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/param_build.h>

#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <sys/stat.h>
#include <fstream>
#include <sstream>
#include <vector>

namespace
{
const int64_t k_skew_s = 60;    // clock skew accepted on exp / nbf / gateway time

//------------------------------------------------------------
//Type : jwk_t — one verification key of the JWKS
//------------------------------------------------------------
struct jwk_t
{
    std::string kid;
    std::string kty;            // "RSA", "EC", "OKP", "oct"
    EVP_PKEY *  pk = nullptr;   // RSA / EC P-256 / Ed25519
    std::string secret;         // oct (HS256)
};

//------------------------------------------------------------
//Type : apikey_t — one API key (KEY mode)
//------------------------------------------------------------
struct apikey_t
{
    std::string tenant;         // "" = not bound
    uint8_t     hash[32] = {};  // SHA-256 of the key (the key file may hold only this: "sha256:<hex>")
    int         role = -1;      // qml_principal_role_t the key fixes (an administrator's key), -1 = user, or by header
    uint64_t    expires_at = 0; // unix seconds from which the key is refused, 0 = no expiry
    std::string id;             // name for logs instead of the key ("id=" of the key file), "" = none
};

const uint64_t k_key_reload_s = 10;   // the key file is looked at again at most this often

//------------------------------------------------------------
//Func : b64url
//base64url (also plain base64) to bytes, padding optional
//  in: s — text; out (out) — bytes
// out: true when well formed
//------------------------------------------------------------
bool b64url(const std::string & s, std::string & out)
{
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : s)
    {
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '-' || ch == '+') v = 62;
        else if (ch == '_' || ch == '/') v = 63;
        else if (ch == '=') break;
        else return false;
        acc = (acc << 6) | QML_CAST(uint32_t, v);
        bits += 6;
        if (bits >= 8)
        {
            bits -= 8;
            out.push_back(QML_CAST(char, (acc >> bits) & 0xFF));
        }
    }
    return true;
}

//------------------------------------------------------------
//Func : trim
//  in: s
// out: s without surrounding white space
//------------------------------------------------------------
std::string trim(const std::string & s)
{
    const size_t b = s.find_first_not_of(" \t\r\n"), e = s.find_last_not_of(" \t\r\n");
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

//------------------------------------------------------------
//Func : str_of
//  in: j — object; key
// out: string member, "" when absent or not a string
//------------------------------------------------------------
std::string str_of(const qml_json_t & j, const char * key)
{
    const qml_json_t * v = j.get(key);
    return v && v->kind == qml_json_t::STR ? v->str : std::string();
}

//------------------------------------------------------------
//Func : pkey_from_jwk
//public key of a JWK (RSA n / e, EC P-256 x / y, OKP Ed25519 x)
//  in: j — JWK object; out (out) — key
// out: true when the key is usable
//------------------------------------------------------------
bool pkey_from_jwk(const qml_json_t & j, EVP_PKEY ** out)
{
    *out = nullptr;
    const std::string kty = str_of(j, "kty");
    if (kty == "OKP")
    {
        std::string x;
        if (str_of(j, "crv") != "Ed25519" || !b64url(str_of(j, "x"), x) || x.size() != 32)
            return false;
        *out = EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, nullptr, QML_PTR_CAST(const unsigned char *, x.data()), x.size());
        return *out != nullptr;
    }
    OSSL_PARAM_BLD * bld = OSSL_PARAM_BLD_new();
    BIGNUM * n = nullptr, * e = nullptr;
    std::string pub;
    bool ok = bld != nullptr;
    const char * type = nullptr;
    if (ok && kty == "RSA")
    {
        std::string nb, eb;
        ok = b64url(str_of(j, "n"), nb) && b64url(str_of(j, "e"), eb) && nb.size() >= 256 && !eb.empty();
        if (ok)
        {
            n = BN_bin2bn(QML_PTR_CAST(const unsigned char *, nb.data()), QML_CAST(int, nb.size()), nullptr);
            e = BN_bin2bn(QML_PTR_CAST(const unsigned char *, eb.data()), QML_CAST(int, eb.size()), nullptr);
            ok = n && e && OSSL_PARAM_BLD_push_BN(bld, OSSL_PKEY_PARAM_RSA_N, n) && OSSL_PARAM_BLD_push_BN(bld, OSSL_PKEY_PARAM_RSA_E, e);
        }
        type = "RSA";
    }
    else if (ok && kty == "EC")
    {
        std::string x, y;
        ok = str_of(j, "crv") == "P-256" && b64url(str_of(j, "x"), x) && b64url(str_of(j, "y"), y) && x.size() == 32 && y.size() == 32;
        pub = std::string(1, '\x04') + x + y;
        ok = ok && OSSL_PARAM_BLD_push_utf8_string(bld, OSSL_PKEY_PARAM_GROUP_NAME, "prime256v1", 0) &&
             OSSL_PARAM_BLD_push_octet_string(bld, OSSL_PKEY_PARAM_PUB_KEY, pub.data(), pub.size());
        type = "EC";
    }
    else
        ok = false;
    OSSL_PARAM * params = ok ? OSSL_PARAM_BLD_to_param(bld) : nullptr;
    EVP_PKEY_CTX * ctx = params ? EVP_PKEY_CTX_new_from_name(nullptr, type, nullptr) : nullptr;
    ok = ctx && EVP_PKEY_fromdata_init(ctx) == 1 && EVP_PKEY_fromdata(ctx, out, EVP_PKEY_PUBLIC_KEY, params) == 1;
    EVP_PKEY_CTX_free(ctx);
    OSSL_PARAM_free(params);
    OSSL_PARAM_BLD_free(bld);
    BN_free(n);
    BN_free(e);
    return ok;
}

//------------------------------------------------------------
//Func : verify_sig
//JWS signature of signing input with a key; alg must match the key type
//  in: k — key; alg — JWS alg; data — "header.payload"; sig — signature bytes
// out: true when valid
//------------------------------------------------------------
bool verify_sig(const jwk_t & k, const std::string & alg, const std::string & data, const std::string & sig)
{
    if (alg == "HS256")
    {
        if (k.kty != "oct" || k.secret.empty())
            return false;
        unsigned char mac[32];
        unsigned int ml = 0;
        HMAC(EVP_sha256(), k.secret.data(), QML_CAST(int, k.secret.size()), QML_PTR_CAST(const unsigned char *, data.data()), data.size(), mac, &ml);
        return ml == 32 && sig.size() == 32 && CRYPTO_memcmp(mac, sig.data(), 32) == 0;
    }
    std::string der;
    const EVP_MD * md = EVP_sha256();
    if (alg == "RS256")
    {
        if (k.kty != "RSA")
            return false;
        der = sig;
    }
    else if (alg == "ES256")
    {
        // JWS ECDSA signatures are r || s (32 + 32 bytes); OpenSSL verifies DER
        if (k.kty != "EC" || sig.size() != 64)
            return false;
        ECDSA_SIG * es = ECDSA_SIG_new();
        BIGNUM * r = BN_bin2bn(QML_PTR_CAST(const unsigned char *, sig.data()), 32, nullptr);
        BIGNUM * s = BN_bin2bn(QML_PTR_CAST(const unsigned char *, sig.data()) + 32, 32, nullptr);
        if (!es || !r || !s || ECDSA_SIG_set0(es, r, s) != 1)
        {
            BN_free(r);
            BN_free(s);
            ECDSA_SIG_free(es);
            return false;
        }
        unsigned char * p = nullptr;
        const int len = i2d_ECDSA_SIG(es, &p);
        if (len > 0)
            der.assign(QML_PTR_CAST(const char *, p), QML_CAST(size_t, len));
        OPENSSL_free(p);
        ECDSA_SIG_free(es);
    }
    else if (alg == "EdDSA")
    {
        if (k.kty != "OKP")
            return false;
        der = sig;
        md = nullptr;
    }
    else
        return false;                                   // "none" and everything else
    EVP_MD_CTX * c = EVP_MD_CTX_new();
    const bool ok = c && k.pk && EVP_DigestVerifyInit(c, nullptr, md, nullptr, k.pk) == 1 &&
                    EVP_DigestVerify(c, QML_PTR_CAST(const unsigned char *, der.data()), der.size(), QML_PTR_CAST(const unsigned char *, data.data()), data.size()) == 1;
    EVP_MD_CTX_free(c);
    return ok;
}

//------------------------------------------------------------
//Func : role_of
//  in: s — role name ("" = user)
//  in: out (out) — role
// out: true when known
//------------------------------------------------------------
bool role_of(const std::string & s, uint8_t * out)
{
    if (s.empty() || s == "user")
        *out = QML_PRINCIPAL_USER;
    else if (s == "tenant")
        *out = QML_PRINCIPAL_TENANT;
    else if (s == "service")
        *out = QML_PRINCIPAL_SERVICE;
    else if (s == "root")
        *out = QML_PRINCIPAL_ROOT;
    else
        return false;
    return true;
}

//------------------------------------------------------------
//Func : fill
//the principal from verified parts
//  in: who (out); tenant, user, agent, role; now
// out: 0, or 400 (an identity part empty, too long or containing "::")
//------------------------------------------------------------
int fill(qml_principal_t * who, const std::string & tenant, const std::string & user, const std::string & agent, uint8_t role,
         uint64_t now, std::string * why)
{
    if (tenant.empty() || user.empty() || tenant.size() >= QML_TENANT_ID_MAX || user.size() >= QML_USER_ID_MAX ||
        agent.size() >= QML_AGENT_ID_MAX || tenant.find("::") != std::string::npos || user.find("::") != std::string::npos ||
        agent.find("::") != std::string::npos)
    {
        *why = "identity part empty, too long or containing '::'";
        return 400;
    }
    if (user[0] == '@')
    {
        *why = "user ids starting with '@' are the server's own (shared session assistants)";
        return 400;
    }
    memset(who, 0, sizeof *who);
    who->role = role;
    who->auth_time = now;
    snprintf(who->tenant_id, sizeof who->tenant_id, "%s", tenant.c_str());
    snprintf(who->user_id, sizeof who->user_id, "%s", user.c_str());
    snprintf(who->agent_id, sizeof who->agent_id, "%s", agent.c_str());
    return 0;
}
} // namespace

//------------------------------------------------------------
//Type : qml_auth — verifier state
//------------------------------------------------------------
namespace
{
//------------------------------------------------------------
//Func : sig_of
//  in: path — file
// out: inode, size and modification time as text ("" when the file cannot be looked at)
//------------------------------------------------------------
std::string sig_of(const std::string & path)
{
    struct stat st;
    if (stat(path.c_str(), &st) != 0)
        return std::string();
    return std::to_string(st.st_ino) + ":" + std::to_string(st.st_size) + ":" + std::to_string(st.st_mtim.tv_sec) + "." +
           std::to_string(st.st_mtim.tv_nsec);
}

//------------------------------------------------------------
//Func : expiry_of
//"YYYY-MM-DD" (00:00 UTC of that day) or unix seconds
//  in: v — text; out (out) — unix seconds
// out: true when well formed
//------------------------------------------------------------
bool expiry_of(const std::string & v, uint64_t * out)
{
    if (!v.empty() && v.find_first_not_of("0123456789") == std::string::npos && v.size() <= 12)
    {
        *out = strtoull(v.c_str(), nullptr, 10);
        return *out > 0;
    }
    struct tm t = {};
    int y = 0, mo = 0, d = 0;
    char tail = 0;
    if (v.size() != 10 || sscanf(v.c_str(), "%4d-%2d-%2d%c", &y, &mo, &d, &tail) != 3 || mo < 1 || mo > 12 || d < 1 || d > 31)
        return false;
    t.tm_year = y - 1900;
    t.tm_mon = mo - 1;
    t.tm_mday = d;
    const time_t s = timegm(&t);
    if (s <= 0)
        return false;
    *out = QML_CAST(uint64_t, s);
    return true;
}

//------------------------------------------------------------
//Func : keys_parse
//the key file: lines "KEY", "TENANT KEY" or "TENANT KEY ROLE", "#" comments; KEY may be "sha256:<64 hex>";
//"id=NAME" and "expires=YYYY-MM-DD|unix seconds" may follow anywhere on the line
//  in: text — file text; out (out) — keys; err (out) — reason (line number, no key text)
// out: true when every line is well formed
//------------------------------------------------------------
bool keys_parse(const std::string & text, std::vector<apikey_t> & out, std::string * err)
{
    std::istringstream in(text);
    std::string line;
    int no = 0;
    while (std::getline(in, line))
    {
        no++;
        line = trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        // "*" for the tenant of a service / root key = not bound
        std::istringstream ws(line);
        std::vector<std::string> f;
        apikey_t k;
        bool bad = false;
        for (std::string w; ws >> w;)
        {
            if (w.compare(0, 3, "id=") == 0)
                k.id = w.substr(3);
            else if (w.compare(0, 8, "expires=") == 0)
                bad = bad || !expiry_of(w.substr(8), &k.expires_at);
            else
                f.push_back(w);
        }
        std::string key;
        if (f.size() == 1)
            key = f[0];
        else if (f.size() == 2 || f.size() == 3)
        {
            k.tenant = f[0] == "*" ? "" : f[0];
            key = f[1];
        }
        uint8_t r = QML_PRINCIPAL_USER;
        bad = bad || f.empty() || f.size() > 3 || (f.size() == 3 && !role_of(f[2], &r)) ||
              (f.size() >= 2 && f[0] == "*" && (f.size() < 3 || (r != QML_PRINCIPAL_ROOT && r != QML_PRINCIPAL_SERVICE)));
        if (!bad && key.compare(0, 7, "sha256:") == 0)
        {
            const std::string hx = key.substr(7);
            bad = hx.size() != 64 || hx.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos;
            for (size_t i = 0; !bad && i < 32; i++)
                k.hash[i] = QML_CAST(uint8_t, strtoul(hx.substr(2 * i, 2).c_str(), nullptr, 16));
        }
        else if (!bad)
            qml_sha256(key.data(), key.size(), k.hash);
        if (bad)
        {
            *err = "key file line " + std::to_string(no) + ": lines are KEY, TENANT KEY or TENANT KEY ROLE (\"*\" as the tenant of a "
                   "service / root key only; KEY may be sha256:<64 hex>), then id=NAME and expires=YYYY-MM-DD or unix seconds";
            return false;
        }
        if (f.size() == 3)
            k.role = r;
        out.push_back(k);
    }
    return true;
}

//------------------------------------------------------------
//Func : keys_now
//the key set, read again when the key file changed (looked at most every k_key_reload_s); a file that no longer
//reads or parses leaves the keys as they were
//  in: a — verifier; now — unix seconds
// out: keys in force
//------------------------------------------------------------
std::shared_ptr<const std::vector<apikey_t>> keys_now(const qml_auth * a, uint64_t now);
}   // namespace

struct qml_auth
{
    qml_auth_config_t  c;
    mutable std::shared_ptr<const std::vector<apikey_t>> keys;   // KEY (replaced whole when the key file changes)
    bool               keys_from_file = false;            // KEY: a key file given (then an empty set refuses every key)
    std::vector<jwk_t> jwks;        // JWT
    std::string        gw_secret;   // GATEWAY
    mutable std::mutex key_mu;      // KEY: keys, checked_at, file_sig
    mutable uint64_t   checked_at = 0;                    // KEY: unix seconds of the last look at the key file
    mutable std::string file_sig;                         // KEY: inode, size and mtime of the key file read last

    ~qml_auth()
    {
        for (jwk_t & k : jwks)
            EVP_PKEY_free(k.pk);
    }
};

//------------------------------------------------------------
//Func : qml_auth_hmac_hex
//  in: key, msg
// out: hex HMAC-SHA256
//------------------------------------------------------------
std::string qml_auth_hmac_hex(const std::string & key, const std::string & msg)
{
    unsigned char mac[32];
    unsigned int ml = 0;
    HMAC(EVP_sha256(), key.data(), QML_CAST(int, key.size()), QML_PTR_CAST(const unsigned char *, msg.data()), msg.size(), mac, &ml);
    static const char * hx = "0123456789abcdef";
    std::string out;
    for (unsigned int i = 0; i < ml; i++)
    {
        out.push_back(hx[mac[i] >> 4]);
        out.push_back(hx[mac[i] & 15]);
    }
    return out;
}

//------------------------------------------------------------
//Func : qml_auth_create
//  in: c; out (out); err (out)
// out: true on success
//------------------------------------------------------------
bool qml_auth_create(const qml_auth_config_t & c, qml_auth ** out, std::string * err)
{
    *out = nullptr;
    qml_auth * a = new qml_auth;
    a->c = c;
    std::string text;
    if (c.mode == QML_AUTH_KEY)
    {
        auto ks = std::make_shared<std::vector<apikey_t>>();
        if (!c.api_key.empty())
        {
            apikey_t k;
            qml_sha256(c.api_key.data(), c.api_key.size(), k.hash);
            ks->push_back(k);
        }
        if (!c.file.empty())
        {
            a->file_sig = sig_of(c.file);
            if (!qml_file_read(c.file, text))
            {
                *err = "key file unreadable";
                delete a;
                return false;
            }
            if (!keys_parse(text, *ks, err))
            {
                delete a;
                return false;
            }
            a->keys_from_file = true;
            a->checked_at = QML_CAST(uint64_t, time(nullptr));
        }
        a->keys = ks;
    }
    else if (c.mode == QML_AUTH_JWT)
    {
        qml_json_t j;
        if (c.file.empty() || !qml_file_read(c.file, text) || !qml_json_parse(text.data(), text.size(), &j, nullptr) || !j.get("keys") ||
            j.get("keys")->kind != qml_json_t::ARR)
        {
            *err = "JWKS file missing or not {\"keys\": [...]}";
            delete a;
            return false;
        }
        for (const qml_json_t & k : j.get("keys")->arr)
        {
            jwk_t w;
            w.kid = str_of(k, "kid");
            w.kty = str_of(k, "kty");
            if (w.kty == "oct")
            {
                if (!b64url(str_of(k, "k"), w.secret) || w.secret.size() < 32)
                    continue;                                  // HS256 keys shorter than 256 bits refused
            }
            else if (!pkey_from_jwk(k, &w.pk))
                continue;
            a->jwks.push_back(w);
        }
        if (a->jwks.empty())
        {
            *err = "JWKS: no usable key (RSA >= 2048, EC P-256, Ed25519, oct >= 256 bits)";
            delete a;
            return false;
        }
    }
    else if (c.mode == QML_AUTH_GATEWAY)
    {
        if (c.file.empty() || !qml_file_read(c.file, text) || trim(text).size() < 32)
        {
            *err = "gateway secret file missing or shorter than 32 bytes";
            delete a;
            return false;
        }
        a->gw_secret = trim(text);
    }
    else
    {
        *err = "unknown auth mode";
        delete a;
        return false;
    }
    *out = a;
    return true;
}

//------------------------------------------------------------
//Func : qml_auth_destroy
//  in: a
// out: none
//------------------------------------------------------------
void qml_auth_destroy(qml_auth * a)
{
    delete a;
}

namespace
{
std::shared_ptr<const std::vector<apikey_t>> keys_now(const qml_auth * a, uint64_t now)
{
    std::lock_guard<std::mutex> lk(a->key_mu);
    // looked at again after k_key_reload_s, or when the clock went back (a time before the last look)
    if (!a->keys_from_file || (now >= a->checked_at && now < a->checked_at + k_key_reload_s))
        return a->keys;
    a->checked_at = now;
    const std::string sig = sig_of(a->c.file);
    if (sig.empty() || sig == a->file_sig)
        return a->keys;
    std::string text, err;
    auto ks = std::make_shared<std::vector<apikey_t>>();
    if (!a->c.api_key.empty())
    {
        apikey_t k;
        qml_sha256(a->c.api_key.data(), a->c.api_key.size(), k.hash);
        ks->push_back(k);
    }
    a->file_sig = sig;
    if (!qml_file_read(a->c.file, text) || !keys_parse(text, *ks, &err))
    {
        fprintf(stderr, "qml_serve: API key file changed but not taken (keys kept as they were): %s\n", err.empty() ? "unreadable" : err.c_str());
        return a->keys;
    }
    size_t n_dated = 0;
    for (const apikey_t & k : *ks)
        n_dated += k.expires_at != 0;
    fprintf(stderr, "qml_serve: API key file read again: %zu keys (%zu with expiry)\n", ks->size(), n_dated);
    a->keys = ks;
    return a->keys;
}
}   // namespace

//------------------------------------------------------------
//Func : qml_auth_check
//  in: a; method; uri; header; now; who (out); why (out)
// out: 0, 401, 403, 400
//------------------------------------------------------------
int qml_auth_check(const qml_auth * a, const char * method, const char * uri,
                   const std::function<std::string(const char *)> & header, uint64_t now, qml_principal_t * who,
                   std::string * why)
{
    uint8_t role = QML_PRINCIPAL_USER;
    if (a->c.mode == QML_AUTH_JWT)
    {
        const std::string h = header("Authorization");
        if (h.compare(0, 7, "Bearer ") != 0)
        {
            *why = "bearer token required";
            return 401;
        }
        const std::string tok = h.substr(7);
        const size_t d1 = tok.find('.'), d2 = d1 == std::string::npos ? d1 : tok.find('.', d1 + 1);
        std::string hj, pj, sig;
        qml_json_t jh, jp;
        if (d2 == std::string::npos || tok.find('.', d2 + 1) != std::string::npos || !b64url(tok.substr(0, d1), hj) ||
            !b64url(tok.substr(d1 + 1, d2 - d1 - 1), pj) || !b64url(tok.substr(d2 + 1), sig) ||
            !qml_json_parse(hj.data(), hj.size(), &jh, nullptr) || !qml_json_parse(pj.data(), pj.size(), &jp, nullptr) ||
            jh.kind != qml_json_t::OBJ || jp.kind != qml_json_t::OBJ)
        {
            *why = "malformed token";
            return 401;
        }
        const std::string alg = str_of(jh, "alg"), kid = str_of(jh, "kid");
        bool good = false;
        for (const jwk_t & k : a->jwks)
            if ((kid.empty() || k.kid == kid) && verify_sig(k, alg, tok.substr(0, d2), sig))
            {
                good = true;
                break;
            }
        if (!good)
        {
            *why = "token signature";
            return 401;
        }
        const qml_json_t * exp = jp.get("exp"), * nbf = jp.get("nbf");
        // compared as double: a claim outside int64 would make the integer conversion undefined
        if (!exp || exp->kind != qml_json_t::NUM || QML_CAST(double, now) > exp->num + QML_CAST(double, k_skew_s) ||
            (nbf && (nbf->kind != qml_json_t::NUM || QML_CAST(double, now) + QML_CAST(double, k_skew_s) < nbf->num)))
        {
            *why = "token expired or not yet valid";
            return 401;
        }
        if (!a->c.issuer.empty() && str_of(jp, "iss") != a->c.issuer)
        {
            *why = "token issuer";
            return 401;
        }
        if (!a->c.audience.empty())
        {
            const qml_json_t * aud = jp.get("aud");
            bool hit = aud && aud->kind == qml_json_t::STR && aud->str == a->c.audience;
            for (size_t i = 0; aud && aud->kind == qml_json_t::ARR && i < aud->arr.size(); i++)
                hit = hit || (aud->arr[i].kind == qml_json_t::STR && aud->arr[i].str == a->c.audience);
            if (!hit)
            {
                *why = "token audience";
                return 401;
            }
        }
        if (!role_of(str_of(jp, "role"), &role))
        {
            *why = "unknown role claim";
            return 403;
        }
        return fill(who, str_of(jp, "tenant"), str_of(jp, "sub"), str_of(jp, "agent"), role, now, why);
    }
    const std::string tenant = header("X-QML-Tenant"), user = header("X-QML-User"), agent = header("X-QML-Agent"),
                      rname = header("X-QML-Role");
    if (!role_of(rname, &role))
    {
        *why = "unknown role";
        return 400;
    }
    if (a->c.mode == QML_AUTH_GATEWAY)
    {
        const std::string t = header("X-QML-Auth-Time"), sig = header("X-QML-Signature");
        char * end = nullptr;
        const long long ts = t.empty() ? 0 : strtoll(t.c_str(), &end, 10);
        if (t.empty() || *end || llabs(QML_CAST(long long, now) - ts) > k_skew_s)
        {
            *why = "gateway time missing or outside the window";
            return 401;
        }
        const std::string want = qml_auth_hmac_hex(a->gw_secret, std::string(method) + "\n" + uri + "\n" + tenant + "\n" + user + "\n" +
                                                                     agent + "\n" + rname + "\n" + t);
        if (sig.size() != want.size() || CRYPTO_memcmp(sig.data(), want.data(), want.size()) != 0)
        {
            *why = "gateway signature";
            return 401;
        }
        return fill(who, tenant, user, agent, role, now, why);
    }
    // KEY: the SHA-256 of the key compared with every key's (no early exit on the first match)
    std::string bound;
    int key_role = -1;
    const std::shared_ptr<const std::vector<apikey_t>> keys = keys_now(a, now);
    bool matched = keys->empty() && !a->keys_from_file;
    const apikey_t * hit = nullptr;
    if (!keys->empty())
    {
        const std::string h = header("Authorization");
        const std::string got = h.compare(0, 7, "Bearer ") == 0 ? h.substr(7) : std::string();
        uint8_t gh[32];
        qml_sha256(got.data(), got.size(), gh);
        for (const apikey_t & k : *keys)
        {
            const bool eq = !got.empty() && CRYPTO_memcmp(gh, k.hash, sizeof gh) == 0;
            if (eq && !hit)
                hit = &k;
        }
    }
    if (hit && hit->expires_at && now >= hit->expires_at)
    {
        *why = "API key expired" + (hit->id.empty() ? std::string() : " (id " + hit->id + ")");
        return 401;
    }
    if (hit)
    {
        matched = true;
        bound = hit->tenant;
        key_role = hit->role;
    }
    if (!matched)
    {
        *why = "invalid API key";
        return 401;
    }
    if (key_role >= 0)
    {
        // an administrator's key: its role; a role header may only repeat it
        if (!rname.empty() && role != QML_CAST(uint8_t, key_role))
        {
            *why = "role not allowed for this key";
            return 403;
        }
        role = QML_CAST(uint8_t, key_role);
    }
    else if (role != QML_PRINCIPAL_USER && !a->c.trust_headers)
    {
        *why = "role header not accepted without a verified identity (auth mode jwt or gateway)";
        return 403;
    }
    const std::string ten = !bound.empty() ? bound : !tenant.empty() ? tenant : a->c.default_tenant;
    if (!bound.empty() && !tenant.empty() && tenant != bound)
    {
        *why = "tenant not allowed for this key";
        return 403;
    }
    return fill(who, ten, user.empty() ? std::string("anonymous") : user, agent, role, now, why);
}
