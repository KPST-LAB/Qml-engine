// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// security/qml_keyring_pkcs11.cpp — KEK source through a PKCS#11 HSM (qml_keyring.h, 2026-12-02)
//
// The KEKs are kept outside the HSM only wrapped: one line per KEK in the wrapped file, "<kek id 32 hex>:<iv 24 hex>:
// <ciphertext and tag 96 hex>", AES-256-GCM by the HSM's AES key (label --kek-pkcs11-key, never leaves the HSM), associated
// data "qml-kek-v1". The first line is the current KEK, the others earlier ones (rotation). At start every line is
// unwrapped by the HSM once; the KEKs stay in locked memory. The kek id is the first 16 bytes of SHA-256(KEK) as for a KEK
// file, so rows of the store keep their meaning whichever source wrote them.
// The PKCS#11 types and the function list below are the ones of the standard (v2.40) the engine calls; the HSM maker's
// module is loaded with dlopen (no build dependency).

#include "security/qml_keyring.h"
#include "common/qml_common.h"

#include <openssl/crypto.h>

#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace
{
// PKCS#11 v2.40: the parts the engine uses (names as in the standard)
typedef unsigned long CK_ULONG;
typedef CK_ULONG      CK_RV;
typedef CK_ULONG      CK_SLOT_ID;
typedef CK_ULONG      CK_SESSION_HANDLE;
typedef CK_ULONG      CK_OBJECT_HANDLE;

struct ck_attribute
{
    CK_ULONG type;
    void *   value;
    CK_ULONG value_len;
};

struct ck_mechanism
{
    CK_ULONG mechanism;
    void *   parameter;
    CK_ULONG parameter_len;
};

struct ck_gcm_params
{
    unsigned char * iv;
    CK_ULONG        iv_len;
    CK_ULONG        iv_bits;
    unsigned char * aad;
    CK_ULONG        aad_len;
    CK_ULONG        tag_bits;
};

struct ck_function_list
{
    unsigned char version[2];
    void *        fn[68];          // C_Initialize ... C_WaitForSlotEvent, in the standard's order
};

const CK_RV    CKR_OK = 0, CKR_ALREADY_INITIALIZED = 0x191, CKR_USER_ALREADY_LOGGED_IN = 0x100;
const CK_ULONG CKF_SERIAL_SESSION = 4, CKU_USER = 1, CKA_CLASS = 0, CKA_LABEL = 3, CKO_SECRET_KEY = 4, CKM_AES_GCM = 0x1087;
enum { F_INITIALIZE = 0, F_FINALIZE = 1, F_GET_SLOT_LIST = 4, F_GET_TOKEN_INFO = 6, F_OPEN_SESSION = 12, F_CLOSE_SESSION = 13,
       F_LOGIN = 18, F_LOGOUT = 19, F_FIND_INIT = 26, F_FIND = 27, F_FIND_FINAL = 28, F_ENCRYPT_INIT = 29, F_ENCRYPT = 30,
       F_DECRYPT_INIT = 33, F_DECRYPT = 34, F_GENERATE_RANDOM = 64 };

const char   k_aad[] = "qml-kek-v1";
const size_t k_iv_bytes = 12, k_tag_bytes = 16;

//------------------------------------------------------------
//Type : hsm_t — one open use of the module: logged-in session and the wrapping key
//------------------------------------------------------------
struct hsm_t
{
    void *             lib = nullptr;
    ck_function_list * f = nullptr;
    bool               inited = false;   // C_Initialize done by this use (C_Finalize at the end)
    CK_SESSION_HANDLE  h = 0;
    bool               open = false, logged = false;
    CK_OBJECT_HANDLE   key = 0;
};

//------------------------------------------------------------
//Type : pk_kek_t — the unwrapped KEKs (locked memory)
//------------------------------------------------------------
struct pk_kek_t
{
    std::vector<std::array<uint8_t, QML_KEK_BYTES>> kek;
    std::vector<std::array<uint8_t, 16>>            id;
};

template <typename F>
F fn_of(const hsm_t & m, int i)
{
    return QML_PTR_CAST(F, m.f->fn[i]);
}

//------------------------------------------------------------
//Func : rv_error
//  in: what — step; rv — PKCS#11 return value
// out: QML_ERR_IO with the step and the value
//------------------------------------------------------------
qml_status_t rv_error(const char * what, CK_RV rv)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "PKCS#11 %s: CKR 0x%lx", what, rv);
}

//------------------------------------------------------------
//Func : hsm_close
//  in: m — use (logged out, session closed, module finalized and unloaded)
// out: none
//------------------------------------------------------------
void hsm_close(hsm_t & m)
{
    if (m.logged)
        fn_of<CK_RV (*)(CK_SESSION_HANDLE)>(m, F_LOGOUT)(m.h);
    if (m.open)
        fn_of<CK_RV (*)(CK_SESSION_HANDLE)>(m, F_CLOSE_SESSION)(m.h);
    if (m.inited)
        fn_of<CK_RV (*)(void *)>(m, F_FINALIZE)(nullptr);
    if (m.lib)
        dlclose(m.lib);
    m = hsm_t();
}

//------------------------------------------------------------
//Func : hsm_open
//loads the module, finds the token by label, logs in with the PIN file, finds the AES key by label
//  in: c — configuration; m (out) — use
// out: QML_OK, QML_ERR_IO, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t hsm_open(const qml_kek_pkcs11_t * c, hsm_t & m)
{
    m.lib = dlopen(c->module, RTLD_NOW | RTLD_LOCAL);
    if (!m.lib)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "PKCS#11 module %s: %s", c->module, dlerror());
    auto get = QML_PTR_CAST(CK_RV (*)(ck_function_list **), dlsym(m.lib, "C_GetFunctionList"));
    CK_RV rv = get ? get(&m.f) : 1;
    if (rv != CKR_OK || !m.f)
    {
        hsm_close(m);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "PKCS#11 module %s: no function list", c->module);
    }
    rv = fn_of<CK_RV (*)(void *)>(m, F_INITIALIZE)(nullptr);
    if (rv != CKR_OK && rv != CKR_ALREADY_INITIALIZED)
    {
        hsm_close(m);
        return rv_error("C_Initialize", rv);
    }
    m.inited = rv == CKR_OK;
    CK_ULONG n = 0;
    auto slots_of = fn_of<CK_RV (*)(unsigned char, CK_SLOT_ID *, CK_ULONG *)>(m, F_GET_SLOT_LIST);
    std::vector<CK_SLOT_ID> slots;
    rv = slots_of(1, nullptr, &n);
    if (rv == CKR_OK && n)
    {
        slots.resize(n);
        rv = slots_of(1, slots.data(), &n);
        slots.resize(rv == CKR_OK ? n : 0);
    }
    // the token whose label (32 bytes, blank-padded at the start of CK_TOKEN_INFO) is c->token
    char want[32];
    memset(want, ' ', sizeof want);
    memcpy(want, c->token, std::min(strlen(c->token), sizeof want));
    bool found = false;
    CK_SLOT_ID slot = 0;
    for (CK_SLOT_ID sl : slots)
    {
        alignas(8) unsigned char info[512] = { 0 };
        if (fn_of<CK_RV (*)(CK_SLOT_ID, void *)>(m, F_GET_TOKEN_INFO)(sl, info) == CKR_OK && memcmp(info, want, sizeof want) == 0)
        {
            slot = sl;
            found = true;
            break;
        }
    }
    if (!found)
    {
        hsm_close(m);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_NOT_FOUND), "PKCS#11: no token labelled %s", c->token);
    }
    rv = fn_of<CK_RV (*)(CK_SLOT_ID, CK_ULONG, void *, void *, CK_SESSION_HANDLE *)>(m, F_OPEN_SESSION)(slot, CKF_SERIAL_SESSION, nullptr,
                                                                                                    nullptr, &m.h);
    if (rv != CKR_OK)
    {
        hsm_close(m);
        return rv_error("C_OpenSession", rv);
    }
    m.open = true;
    std::string pin;
    {
        FILE * pf = fopen(c->pin_path, "rb");
        char buf[256];
        size_t r;
        while (pf && (r = fread(buf, 1, sizeof buf, pf)) > 0 && pin.size() < 1024)
            pin.append(buf, r);
        if (pf)
            fclose(pf);
        OPENSSL_cleanse(buf, sizeof buf);
        if (!pf)
        {
            hsm_close(m);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "PKCS#11 PIN file %s: cannot open", c->pin_path);
        }
    }
    while (!pin.empty() && isspace(QML_CAST(unsigned char, pin.back())))
        pin.pop_back();
    rv = fn_of<CK_RV (*)(CK_SESSION_HANDLE, CK_ULONG, unsigned char *, CK_ULONG)>(m, F_LOGIN)(
        m.h, CKU_USER, QML_PTR_CAST(unsigned char *, &pin[0]), pin.size());
    OPENSSL_cleanse(&pin[0], pin.size());
    if (rv != CKR_OK && rv != CKR_USER_ALREADY_LOGGED_IN)
    {
        hsm_close(m);
        return rv_error("C_Login", rv);
    }
    m.logged = rv == CKR_OK;
    CK_ULONG cls = CKO_SECRET_KEY;
    ck_attribute t[2] = { { CKA_CLASS, &cls, sizeof cls }, { CKA_LABEL, const_cast<char *>(c->key), strlen(c->key) } };
    CK_ULONG got = 0;
    rv = fn_of<CK_RV (*)(CK_SESSION_HANDLE, ck_attribute *, CK_ULONG)>(m, F_FIND_INIT)(m.h, t, 2);
    if (rv == CKR_OK)
    {
        rv = fn_of<CK_RV (*)(CK_SESSION_HANDLE, CK_OBJECT_HANDLE *, CK_ULONG, CK_ULONG *)>(m, F_FIND)(m.h, &m.key, 1, &got);
        fn_of<CK_RV (*)(CK_SESSION_HANDLE)>(m, F_FIND_FINAL)(m.h);
    }
    if (rv != CKR_OK || got != 1)
    {
        hsm_close(m);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_NOT_FOUND), "PKCS#11: no secret key labelled %s on token %s", c->key, c->token);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : hsm_gcm
//AES-GCM by the HSM's key
//  in: m — use; enc — 1 encrypt / 0 decrypt; iv (12); src, n; dst (out), dst_cap; out_n (out)
// out: QML_OK, QML_ERR_IO (decrypt: also a wrong tag)
//------------------------------------------------------------
qml_status_t hsm_gcm(hsm_t & m, int enc, const uint8_t * iv, const uint8_t * src, size_t n, uint8_t * dst, size_t dst_cap, size_t * out_n)
{
    ck_gcm_params g = { const_cast<uint8_t *>(iv), k_iv_bytes, k_iv_bytes * 8,
                        QML_PTR_CAST(unsigned char *, const_cast<char *>(k_aad)), sizeof k_aad - 1, k_tag_bytes * 8 };
    ck_mechanism mech = { CKM_AES_GCM, &g, sizeof g };
    CK_RV rv = fn_of<CK_RV (*)(CK_SESSION_HANDLE, ck_mechanism *, CK_OBJECT_HANDLE)>(m, enc ? F_ENCRYPT_INIT : F_DECRYPT_INIT)(m.h, &mech, m.key);
    CK_ULONG len = dst_cap;
    if (rv == CKR_OK)
        rv = fn_of<CK_RV (*)(CK_SESSION_HANDLE, unsigned char *, CK_ULONG, unsigned char *, CK_ULONG *)>(m, enc ? F_ENCRYPT : F_DECRYPT)(
            m.h, const_cast<uint8_t *>(src), n, dst, &len);
    if (rv != CKR_OK)
        return rv_error(enc ? "C_Encrypt (AES-GCM)" : "C_Decrypt (AES-GCM; wrong key or altered line)", rv);
    *out_n = len;
    return QML_OK;
}

//------------------------------------------------------------
//Func : hex_of / bytes_of
//  in: p, n — bytes / s — hex text; out (out)
// out: lowercase hex / true when s is n bytes of hex
//------------------------------------------------------------
std::string hex_of(const uint8_t * p, size_t n)
{
    static const char * hx = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; i++)
    {
        s.push_back(hx[p[i] >> 4]);
        s.push_back(hx[p[i] & 15]);
    }
    return s;
}

bool bytes_of(const std::string & s, uint8_t * out, size_t n)
{
    if (s.size() != 2 * n)
        return false;
    for (size_t i = 0; i < n; i++)
    {
        unsigned v = 0;
        if (!isxdigit(QML_CAST(unsigned char, s[2 * i])) || !isxdigit(QML_CAST(unsigned char, s[2 * i + 1])) ||
            sscanf(s.c_str() + 2 * i, "%2x", &v) != 1)
            return false;
        out[i] = QML_CAST(uint8_t, v);
    }
    return true;
}

//------------------------------------------------------------
//Func : id_of
//  in: kek; id (out) — first 16 bytes of SHA-256(KEK)
// out: none
//------------------------------------------------------------
void id_of(const uint8_t kek[QML_KEK_BYTES], uint8_t id[16])
{
    uint8_t d[32];
    qml_sha256(kek, QML_KEK_BYTES, d);
    memcpy(id, d, 16);
}

//------------------------------------------------------------
//Func : pk_get / pk_close (qml_kek_source_t)
//  in: user — pk_kek_t; kek_id — wanted (all zero = current); kek (out); kek_id_out (out, may be NULL)
// out: QML_OK, QML_ERR_DENIED (that KEK is not in the wrapped file)
//------------------------------------------------------------
qml_status_t pk_get(void * user, const uint8_t kek_id[16], uint8_t kek[QML_KEK_BYTES], uint8_t kek_id_out[16])
{
    const pk_kek_t * p = QML_PTR_CAST(const pk_kek_t *, user);
    static const uint8_t zero[16] = { 0 };
    size_t i = 0;
    if (kek_id && memcmp(kek_id, zero, 16) != 0)
    {
        for (i = 0; i < p->id.size() && memcmp(kek_id, p->id[i].data(), 16) != 0; i++)
            ;
        if (i == p->id.size())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_DENIED), "key wrapped by a KEK that is not in the wrapped KEK file");
    }
    memcpy(kek, p->kek[i].data(), QML_KEK_BYTES);
    if (kek_id_out)
        memcpy(kek_id_out, p->id[i].data(), 16);
    return QML_OK;
}

void pk_close(void * user)
{
    pk_kek_t * p = QML_PTR_CAST(pk_kek_t *, user);
    for (auto & k : p->kek)
    {
        OPENSSL_cleanse(k.data(), k.size());
        munlock(k.data(), k.size());
    }
    delete p;
}
} // namespace

//------------------------------------------------------------
//Func : qml_keyring_open_pkcs11
//  in: c; out (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_FORMAT, QML_ERR_NOT_FOUND, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t qml_keyring_open_pkcs11(const qml_kek_pkcs11_t * c, qml_keyring_t ** out)
{
    *out = nullptr;
    std::string text;
    {
        FILE * f = fopen(c->wrapped_path, "rb");
        if (!f)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "wrapped KEK file %s: cannot open", c->wrapped_path);
        char buf[4096];
        size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0 && text.size() < (1u << 20))
            text.append(buf, r);
        fclose(f);
    }
    std::vector<std::string> lines;
    for (size_t at = 0; at < text.size();)
    {
        size_t e = text.find('\n', at);
        if (e == std::string::npos)
            e = text.size();
        std::string l;
        for (size_t i = at; i < e; i++)
            if (!isspace(QML_CAST(unsigned char, text[i])))
                l.push_back(text[i]);
        if (!l.empty() && l[0] != '#')
            lines.push_back(l);
        at = e + 1;
    }
    if (lines.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_FORMAT), "wrapped KEK file %s: no KEK line", c->wrapped_path);
    hsm_t m;
    qml_status_t r = hsm_open(c, m);
    if (r != QML_OK)
        return r;
    pk_kek_t * p = new pk_kek_t;
    for (size_t i = 0; r == QML_OK && i < lines.size(); i++)
    {
        const std::string & l = lines[i];
        const size_t a = l.find(':'), b = a == std::string::npos ? a : l.find(':', a + 1);
        uint8_t id[16], iv[k_iv_bytes], ct[QML_KEK_BYTES + k_tag_bytes];
        if (b == std::string::npos || !bytes_of(l.substr(0, a), id, sizeof id) || !bytes_of(l.substr(a + 1, b - a - 1), iv, sizeof iv) ||
            !bytes_of(l.substr(b + 1), ct, sizeof ct))
        {
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_FORMAT), "wrapped KEK file %s line %zu: <kek id 32 hex>:<iv 24 hex>:<96 hex> expected",
                              c->wrapped_path, i + 1);
            break;
        }
        std::array<uint8_t, QML_KEK_BYTES> k {};
        mlock(k.data(), k.size());
        uint8_t plain[QML_KEK_BYTES + k_tag_bytes];
        size_t n = 0;
        r = hsm_gcm(m, 0, iv, ct, sizeof ct, plain, sizeof plain, &n);
        uint8_t got[16];
        if (r == QML_OK && n == QML_KEK_BYTES)
        {
            memcpy(k.data(), plain, QML_KEK_BYTES);
            id_of(k.data(), got);
        }
        OPENSSL_cleanse(plain, sizeof plain);
        if (r == QML_OK && (n != QML_KEK_BYTES || memcmp(got, id, 16) != 0))
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INTEGRITY), "wrapped KEK file %s line %zu: the KEK does not match its id",
                              c->wrapped_path, i + 1);
        if (r != QML_OK)
        {
            OPENSSL_cleanse(k.data(), k.size());
            break;
        }
        p->kek.push_back(k);
        OPENSSL_cleanse(k.data(), k.size());
        munlock(k.data(), k.size());
        mlock(p->kek.back().data(), QML_KEK_BYTES);
        std::array<uint8_t, 16> ia;
        memcpy(ia.data(), id, 16);
        p->id.push_back(ia);
    }
    hsm_close(m);
    if (r != QML_OK)
    {
        pk_close(p);
        return r;
    }
    qml_kek_source_t src = { pk_get, pk_close, p };
    return qml_keyring_open_source(&src, out);
}

//------------------------------------------------------------
//Func : qml_keyring_new_pkcs11
//  in: c (wrapped_path not used); line (out)
// out: QML_OK, HSM errors
//------------------------------------------------------------
qml_status_t qml_keyring_new_pkcs11(const qml_kek_pkcs11_t * c, std::string * line)
{
    hsm_t m;
    qml_status_t r = hsm_open(c, m);
    if (r != QML_OK)
        return r;
    uint8_t kek[QML_KEK_BYTES], iv[k_iv_bytes], ct[QML_KEK_BYTES + k_tag_bytes], id[16];
    mlock(kek, sizeof kek);
    auto rnd = fn_of<CK_RV (*)(CK_SESSION_HANDLE, unsigned char *, CK_ULONG)>(m, F_GENERATE_RANDOM);
    CK_RV rv = rnd(m.h, kek, sizeof kek);
    if (rv == CKR_OK)
        rv = rnd(m.h, iv, sizeof iv);
    size_t n = 0;
    r = rv != CKR_OK ? rv_error("C_GenerateRandom", rv) : hsm_gcm(m, 1, iv, kek, sizeof kek, ct, sizeof ct, &n);
    if (r == QML_OK && n != sizeof ct)
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_IO), "PKCS#11 AES-GCM: %zu bytes, %zu expected", n, sizeof ct);
    if (r == QML_OK)
    {
        id_of(kek, id);
        *line = hex_of(id, sizeof id) + ":" + hex_of(iv, sizeof iv) + ":" + hex_of(ct, sizeof ct);
    }
    OPENSSL_cleanse(kek, sizeof kek);
    munlock(kek, sizeof kek);
    hsm_close(m);
    return r;
}
