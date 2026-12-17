// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/gguf/qml_gguf_file.cpp — the qml GGUF reader (qml_gguf_file.h). Layout (little-endian):
//   magic "GGUF", u32 version (2, 3), u64 n_tensors, u64 n_kv
//   n_kv x { string key, u32 type, value }          string = u64 length + bytes; array = u32 type, u64 n, n values
//   n_tensors x { string name, u32 n_dims, n_dims x i64 ne, u32 type, u64 offset }
//   padding to general.alignment (default 32), then the tensor data: tensor i at offset i, in order, each padded
// Every length and count is checked against what is left of the file before it is used.

#include "model/gguf/qml_gguf_file.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : kv_t — one metadata entry
//------------------------------------------------------------
struct kv_t
{
    std::string              key;
    int                      type = -1;
    uint64_t                 bits = 0;              // a scalar's value (its bytes, little-endian)
    std::string              str;                   // STRING
    int                      arr_type = -1;         // ARRAY: element type
    uint64_t                 arr_n = 0;
    std::vector<uint8_t>     arr;                   // ARRAY of numbers / bools: the values as stored
    std::vector<std::string> arr_str;               // ARRAY of strings
};

//------------------------------------------------------------
//Type : ti_t — one tensor info
//------------------------------------------------------------
struct ti_t
{
    std::string name;
    uint32_t    n_dims = 0;
    int64_t     ne[QML_GGUF_MAX_DIMS] = { 1, 1, 1, 1 };
    int         type = -1;
    uint64_t    offset = 0;
    uint64_t    size = 0;
};
} // namespace

struct qml_gguf_t
{
    uint32_t                       version = 0;
    size_t                         alignment = 32;
    size_t                         data_offset = 0;
    std::vector<kv_t>              kv;
    std::map<std::string, int64_t> by_key;
    std::vector<ti_t>              t;
};

namespace
{
//------------------------------------------------------------
//Type : rd_t — bounded sequential reader of the file
//------------------------------------------------------------
struct rd_t
{
    FILE *   f = nullptr;
    uint64_t pos = 0, size = 0;
    char *   err = nullptr;
    size_t   err_len = 0;
    bool     bad = false;
};

//------------------------------------------------------------
//Func : fail
//  in: r; fmt, ... — the reason
// out: false (r->bad set, the first reason kept)
//------------------------------------------------------------
bool fail(rd_t * r, const char * fmt, ...)
{
    if (!r->bad && r->err && r->err_len)
    {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(r->err, r->err_len, fmt, ap);
        va_end(ap);
    }
    r->bad = true;
    return false;
}

//------------------------------------------------------------
//Func : get
//  in: r; dst; n — bytes
// out: true when n bytes were left and read
//------------------------------------------------------------
bool get(rd_t * r, void * dst, uint64_t n)
{
    if (r->bad)
        return false;
    if (n > r->size - r->pos)
        return fail(r, "truncated at byte %llu (%llu more wanted)", QML_CAST(unsigned long long, r->pos), QML_CAST(unsigned long long, n));
    if (n && fread(dst, 1, QML_CAST(size_t, n), r->f) != n)
        return fail(r, "read error at byte %llu", QML_CAST(unsigned long long, r->pos));
    r->pos += n;
    return true;
}

template <class T> bool get_v(rd_t * r, T * v) { return get(r, v, sizeof(T)); }

//------------------------------------------------------------
//Func : get_str
//  in: r; s (out)
// out: true when the length fits the file and the bytes were read
//------------------------------------------------------------
bool get_str(rd_t * r, std::string * s)
{
    uint64_t n = 0;
    if (!get_v(r, &n))
        return false;
    if (n > r->size - r->pos)
        return fail(r, "string of %llu bytes past the end of the file", QML_CAST(unsigned long long, n));
    s->resize(QML_CAST(size_t, n));
    return get(r, n ? &(*s)[0] : nullptr, n);
}

//------------------------------------------------------------
//Func : scalar_size
//  in: type — a metadata value type
// out: its bytes, 0 for STRING, ARRAY and unknown types
//------------------------------------------------------------
size_t scalar_size(int type)
{
    switch (type)
    {
    case QML_GGUF_TYPE_UINT8: case QML_GGUF_TYPE_INT8: case QML_GGUF_TYPE_BOOL: return 1;
    case QML_GGUF_TYPE_UINT16: case QML_GGUF_TYPE_INT16: return 2;
    case QML_GGUF_TYPE_UINT32: case QML_GGUF_TYPE_INT32: case QML_GGUF_TYPE_FLOAT32: return 4;
    case QML_GGUF_TYPE_UINT64: case QML_GGUF_TYPE_INT64: case QML_GGUF_TYPE_FLOAT64: return 8;
    default: return 0;
    }
}

//------------------------------------------------------------
//Func : get_kv
//  in: r; k (out) — one metadata entry
// out: true when read
//------------------------------------------------------------
bool get_kv(rd_t * r, kv_t * k)
{
    uint32_t type = 0;
    if (!get_str(r, &k->key) || !get_v(r, &type))
        return false;
    k->type = QML_CAST(int, type);
    if (type == QML_GGUF_TYPE_STRING)
        return get_str(r, &k->str);
    if (type == QML_GGUF_TYPE_ARRAY)
    {
        uint32_t at = 0;
        if (!get_v(r, &at) || !get_v(r, &k->arr_n))
            return false;
        k->arr_type = QML_CAST(int, at);
        if (at == QML_GGUF_TYPE_STRING)
        {
            // at least the 8-byte length per string must be left
            if (k->arr_n > (r->size - r->pos) / 8)
                return fail(r, "key %s: %llu strings past the end of the file", k->key.c_str(), QML_CAST(unsigned long long, k->arr_n));
            k->arr_str.resize(QML_CAST(size_t, k->arr_n));
            for (std::string & s : k->arr_str)
                if (!get_str(r, &s))
                    return false;
            return true;
        }
        const size_t es = scalar_size(QML_CAST(int, at));
        if (!es)
            return fail(r, "key %s: array of type %u", k->key.c_str(), at);
        if (k->arr_n > (r->size - r->pos) / es)
            return fail(r, "key %s: %llu values past the end of the file", k->key.c_str(), QML_CAST(unsigned long long, k->arr_n));
        k->arr.resize((k->arr_n * es));
        return get(r, k->arr.data(), k->arr_n * es);
    }
    const size_t es = scalar_size(QML_CAST(int, type));
    if (!es)
        return fail(r, "key %s: value type %u", k->key.c_str(), type);
    return get(r, &k->bits, es);
}

//------------------------------------------------------------
//Func : kv_at
//  in: g; id; type — the type the caller reads (-1: any)
// out: the entry when id is a key of that type, else NULL
//------------------------------------------------------------
const kv_t * kv_at(const qml_gguf_t * g, int64_t id, int type)
{
    if (!g || id < 0 || id >= QML_CAST(int64_t, g->kv.size()))
        return nullptr;
    const kv_t & k = g->kv[QML_CAST(size_t, id)];
    return type < 0 || k.type == type ? &k : nullptr;
}

//------------------------------------------------------------
//Func : ti_at
//  in: g; i
// out: the tensor info, NULL past the table
//------------------------------------------------------------
const ti_t * ti_at(const qml_gguf_t * g, int64_t i)
{
    return g && i >= 0 && i < QML_CAST(int64_t, g->t.size()) ? &g->t[QML_CAST(size_t, i)] : nullptr;
}

template <class T> T scalar_of(const qml_gguf_t * g, int64_t id, int type)
{
    const kv_t * k = kv_at(g, id, type);
    T v{};
    if (k)
        memcpy(&v, &k->bits, sizeof v);
    return v;
}
} // namespace

//------------------------------------------------------------
//Func : qml_gguf_type_layout
//the GGUF tensor types (ggml_type numbers) and their blocks: values per block, bytes per block
//  in: type; blck, size (out)
// out: true for a type with a layout
//------------------------------------------------------------
bool qml_gguf_type_layout(int type, int64_t * blck, size_t * size)
{
    struct lay_t { int64_t blck; size_t size; };
    static const lay_t k[] = {
        { 1, 4 },     // 0  F32
        { 1, 2 },     // 1  F16
        { 32, 18 },   // 2  Q4_0
        { 32, 20 },   // 3  Q4_1
        { 0, 0 },     // 4  (removed Q4_2)
        { 0, 0 },     // 5  (removed Q4_3)
        { 32, 22 },   // 6  Q5_0
        { 32, 24 },   // 7  Q5_1
        { 32, 34 },   // 8  Q8_0
        { 32, 36 },   // 9  Q8_1
        { 256, 84 },  // 10 Q2_K
        { 256, 110 }, // 11 Q3_K
        { 256, 144 }, // 12 Q4_K
        { 256, 176 }, // 13 Q5_K
        { 256, 210 }, // 14 Q6_K
        { 256, 292 }, // 15 Q8_K
        { 256, 66 },  // 16 IQ2_XXS
        { 256, 74 },  // 17 IQ2_XS
        { 256, 98 },  // 18 IQ3_XXS
        { 256, 50 },  // 19 IQ1_S
        { 32, 18 },   // 20 IQ4_NL
        { 256, 110 }, // 21 IQ3_S
        { 256, 82 },  // 22 IQ2_S
        { 256, 136 }, // 23 IQ4_XS
        { 1, 1 },     // 24 I8
        { 1, 2 },     // 25 I16
        { 1, 4 },     // 26 I32
        { 1, 8 },     // 27 I64
        { 1, 8 },     // 28 F64
        { 256, 56 },  // 29 IQ1_M
        { 1, 2 },     // 30 BF16
        { 0, 0 },     // 31 (removed Q4_0_4_4)
        { 0, 0 },     // 32 (removed Q4_0_4_8)
        { 0, 0 },     // 33 (removed Q4_0_8_8)
        { 256, 54 },  // 34 TQ1_0
        { 256, 66 },  // 35 TQ2_0
        { 0, 0 },     // 36 (removed IQ4_NL_4_4)
        { 0, 0 },     // 37 (removed IQ4_NL_4_8)
        { 0, 0 },     // 38 (removed IQ4_NL_8_8)
        { 32, 17 },   // 39 MXFP4
        { 64, 36 },   // 40 NVFP4
        { 128, 18 },  // 41 Q1_0
        { 64, 18 },   // 42 Q2_0
    };
    if (type < 0 || type >= QML_CAST(int, sizeof k / sizeof k[0]) || !k[type].blck)
        return false;
    *blck = k[type].blck, *size = k[type].size;
    return true;
}

//------------------------------------------------------------
//Func : qml_gguf_read
//  in: path; err, err_len (out)
// out: the parsed file, NULL when refused
//------------------------------------------------------------
qml_gguf_t * qml_gguf_read(const char * path, char * err, size_t err_len)
{
    if (err && err_len)
        err[0] = 0;
    rd_t r;
    r.err = err, r.err_len = err_len;
    struct stat stb;
    if (!path || stat(path, &stb) != 0 || !(r.f = fopen(path, "rb")))
    {
        fail(&r, "cannot open %s", path ? path : "(null)");
        return nullptr;
    }
    r.size = QML_CAST(uint64_t, stb.st_size);
    qml_gguf_t * g = new qml_gguf_t;
    char magic[4];
    uint64_t n_tensors = 0, n_kv = 0;
    if (get(&r, magic, 4) && memcmp(magic, "GGUF", 4) != 0)
        fail(&r, "not a GGUF file (magic)");
    if (get_v(&r, &g->version) && g->version != 2 && g->version != 3)
        fail(&r, "GGUF version %u (2 or 3 read)", g->version);
    get_v(&r, &n_tensors);
    get_v(&r, &n_kv);
    // every entry takes at least 8 + 4 bytes (empty key and a type), every tensor 8 + 4 + 4 + 8
    if (!r.bad && (n_kv > (r.size - r.pos) / 12 || n_tensors > (r.size - r.pos) / 24))
        fail(&r, "%llu keys and %llu tensors do not fit the file", QML_CAST(unsigned long long, n_kv), QML_CAST(unsigned long long, n_tensors));
    if (!r.bad)
        g->kv.resize(QML_CAST(size_t, n_kv));
    for (uint64_t i = 0; i < n_kv && !r.bad; i++)
    {
        kv_t & k = g->kv[QML_CAST(size_t, i)];
        if (get_kv(&r, &k) && !g->by_key.emplace(k.key, QML_CAST(int64_t, i)).second)
            fail(&r, "key %s twice", k.key.c_str());
    }
    if (!r.bad)
    {
        const auto it = g->by_key.find("general.alignment");
        if (it != g->by_key.end())
        {
            const kv_t & k = g->kv[QML_CAST(size_t, it->second)];
            uint32_t a = 0;
            memcpy(&a, &k.bits, 4);
            if (k.type != QML_GGUF_TYPE_UINT32 || !a || (a & (a - 1)))
                fail(&r, "general.alignment is not a power of two (u32)");
            else
                g->alignment = a;
        }
    }
    if (!r.bad)
        g->t.resize(QML_CAST(size_t, n_tensors));
    std::map<std::string, int> names;
    uint64_t expect = 0;                         // the data section so far: tensor i starts here
    for (uint64_t i = 0; i < n_tensors && !r.bad; i++)
    {
        ti_t & t = g->t[QML_CAST(size_t, i)];
        uint32_t type = 0;
        if (!get_str(&r, &t.name) || !get_v(&r, &t.n_dims))
            break;
        if (t.n_dims > QML_GGUF_MAX_DIMS)
        {
            fail(&r, "tensor %s: %u dims", t.name.c_str(), t.n_dims);
            break;
        }
        for (uint32_t d = 0; d < t.n_dims; d++)
            if (get_v(&r, &t.ne[d]) && t.ne[d] < 0)
                fail(&r, "tensor %s: dim %u is %lld", t.name.c_str(), d, QML_CAST(long long, t.ne[d]));
        if (!get_v(&r, &type) || !get_v(&r, &t.offset))
            break;
        t.type = QML_CAST(int, type);
        if (!names.emplace(t.name, 1).second)
        {
            fail(&r, "tensor %s twice", t.name.c_str());
            break;
        }
        int64_t blck = 0;
        size_t bsz = 0;
        if (!qml_gguf_type_layout(t.type, &blck, &bsz))
        {
            fail(&r, "tensor %s: type %u", t.name.c_str(), type);
            break;
        }
        if (t.ne[0] % blck)
        {
            fail(&r, "tensor %s: %lld values per row, not a multiple of the type's block %lld", t.name.c_str(), QML_CAST(long long, t.ne[0]),
                 QML_CAST(long long, blck));
            break;
        }
        // bytes = ne0 / blck * bsz * ne1 * ne2 * ne3, each step checked against 2^63
        uint64_t sz = QML_CAST(uint64_t, t.ne[0] / blck) * bsz;
        for (int d = 1; d < QML_GGUF_MAX_DIMS && !r.bad; d++)
            if (t.ne[d] && sz > (uint64_t) INT64_MAX / QML_CAST(uint64_t, t.ne[d]))
                fail(&r, "tensor %s: size overflows", t.name.c_str());
            else
                sz *= QML_CAST(uint64_t, t.ne[d]);
        t.size = sz;
        if (!r.bad && t.offset != expect)
            fail(&r, "tensor %s at offset %llu, %llu expected (tensors in order, each padded to %zu)", t.name.c_str(),
                 QML_CAST(unsigned long long, t.offset), QML_CAST(unsigned long long, expect), g->alignment);
        if (!r.bad && sz > (uint64_t) INT64_MAX - expect - g->alignment)
            fail(&r, "tensor %s: data section overflows", t.name.c_str());
        expect += (sz + g->alignment - 1) / g->alignment * g->alignment;
    }
    if (!r.bad)
    {
        // the data section starts on the alignment; a file without tensors (the first part of a split model) has none,
        // and its offset is where the tensor infos end (as ggml's gguf reports it)
        g->data_offset = n_tensors ? ((r.pos + g->alignment - 1) / g->alignment * g->alignment) : QML_CAST(size_t, r.pos);
        if (g->data_offset > r.size)
            fail(&r, "data section starts past the end of the file");
    }
    fclose(r.f);
    if (r.bad)
    {
        delete g;
        return nullptr;
    }
    return g;
}

//------------------------------------------------------------
//Func : qml_gguf_free
//  in: g
// out: none
//------------------------------------------------------------
void qml_gguf_free(qml_gguf_t * g)
{
    delete g;
}

//------------------------------------------------------------
//Func : qml_gguf_get_version / _alignment / _data_offset / _n_kv / _n_tensors
//  in: g
// out: the header value
//------------------------------------------------------------
uint32_t qml_gguf_get_version(const qml_gguf_t * g) { return g ? g->version : 0; }
size_t qml_gguf_get_alignment(const qml_gguf_t * g) { return g ? g->alignment : 0; }
size_t qml_gguf_get_data_offset(const qml_gguf_t * g) { return g ? g->data_offset : 0; }
int64_t qml_gguf_get_n_kv(const qml_gguf_t * g) { return g ? QML_CAST(int64_t, g->kv.size()) : 0; }
int64_t qml_gguf_get_n_tensors(const qml_gguf_t * g) { return g ? QML_CAST(int64_t, g->t.size()) : 0; }

//------------------------------------------------------------
//Func : qml_gguf_find_key / _get_key / _get_kv_type
//  in: g; key or id
// out: the key's id (-1 when absent), its name, its value type (-1 for no such id)
//------------------------------------------------------------
int64_t qml_gguf_find_key(const qml_gguf_t * g, const char * key)
{
    if (!g || !key)
        return -1;
    const auto it = g->by_key.find(key);
    return it == g->by_key.end() ? -1 : it->second;
}
const char * qml_gguf_get_key(const qml_gguf_t * g, int64_t id) { const kv_t * k = kv_at(g, id, -1); return k ? k->key.c_str() : nullptr; }
int qml_gguf_get_kv_type(const qml_gguf_t * g, int64_t id) { const kv_t * k = kv_at(g, id, -1); return k ? k->type : -1; }

//------------------------------------------------------------
//Func : qml_gguf_get_val_*
//  in: g; id
// out: the key's value when it has that type, else 0 / false / NULL
//------------------------------------------------------------
uint8_t qml_gguf_get_val_u8(const qml_gguf_t * g, int64_t id) { return scalar_of<uint8_t>(g, id, QML_GGUF_TYPE_UINT8); }
int8_t qml_gguf_get_val_i8(const qml_gguf_t * g, int64_t id) { return scalar_of<int8_t>(g, id, QML_GGUF_TYPE_INT8); }
uint16_t qml_gguf_get_val_u16(const qml_gguf_t * g, int64_t id) { return scalar_of<uint16_t>(g, id, QML_GGUF_TYPE_UINT16); }
int16_t qml_gguf_get_val_i16(const qml_gguf_t * g, int64_t id) { return scalar_of<int16_t>(g, id, QML_GGUF_TYPE_INT16); }
uint32_t qml_gguf_get_val_u32(const qml_gguf_t * g, int64_t id) { return scalar_of<uint32_t>(g, id, QML_GGUF_TYPE_UINT32); }
int32_t qml_gguf_get_val_i32(const qml_gguf_t * g, int64_t id) { return scalar_of<int32_t>(g, id, QML_GGUF_TYPE_INT32); }
float qml_gguf_get_val_f32(const qml_gguf_t * g, int64_t id) { return scalar_of<float>(g, id, QML_GGUF_TYPE_FLOAT32); }
uint64_t qml_gguf_get_val_u64(const qml_gguf_t * g, int64_t id) { return scalar_of<uint64_t>(g, id, QML_GGUF_TYPE_UINT64); }
int64_t qml_gguf_get_val_i64(const qml_gguf_t * g, int64_t id) { return scalar_of<int64_t>(g, id, QML_GGUF_TYPE_INT64); }
double qml_gguf_get_val_f64(const qml_gguf_t * g, int64_t id) { return scalar_of<double>(g, id, QML_GGUF_TYPE_FLOAT64); }
bool qml_gguf_get_val_bool(const qml_gguf_t * g, int64_t id) { return scalar_of<uint8_t>(g, id, QML_GGUF_TYPE_BOOL) != 0; }
const char * qml_gguf_get_val_str(const qml_gguf_t * g, int64_t id)
{
    const kv_t * k = kv_at(g, id, QML_GGUF_TYPE_STRING);
    return k ? k->str.c_str() : nullptr;
}

//------------------------------------------------------------
//Func : qml_gguf_get_arr_type / _arr_n / _arr_data / _arr_str
//  in: g; id; i — element
// out: the array's element type (-1), count (0), values as stored (NULL for strings), its i-th string (NULL)
//------------------------------------------------------------
int qml_gguf_get_arr_type(const qml_gguf_t * g, int64_t id) { const kv_t * k = kv_at(g, id, QML_GGUF_TYPE_ARRAY); return k ? k->arr_type : -1; }
size_t qml_gguf_get_arr_n(const qml_gguf_t * g, int64_t id) { const kv_t * k = kv_at(g, id, QML_GGUF_TYPE_ARRAY); return k ? QML_CAST(size_t, k->arr_n) : 0; }
const void * qml_gguf_get_arr_data(const qml_gguf_t * g, int64_t id)
{
    const kv_t * k = kv_at(g, id, QML_GGUF_TYPE_ARRAY);
    return k && k->arr_type != QML_GGUF_TYPE_STRING ? QML_PTR_CAST(const void *, k->arr.data()) : nullptr;
}
const char * qml_gguf_get_arr_str(const qml_gguf_t * g, int64_t id, size_t i)
{
    const kv_t * k = kv_at(g, id, QML_GGUF_TYPE_ARRAY);
    return k && k->arr_type == QML_GGUF_TYPE_STRING && i < k->arr_str.size() ? k->arr_str[i].c_str() : nullptr;
}

//------------------------------------------------------------
//Func : qml_gguf_get_tensor_*
//  in: g; i — tensor
// out: its name (NULL), type (-1), ne (NULL), dims (0), offset in the data section, bytes (0)
//------------------------------------------------------------
const char * qml_gguf_get_tensor_name(const qml_gguf_t * g, int64_t i) { const ti_t * t = ti_at(g, i); return t ? t->name.c_str() : nullptr; }
int qml_gguf_get_tensor_type(const qml_gguf_t * g, int64_t i) { const ti_t * t = ti_at(g, i); return t ? t->type : -1; }
const int64_t * qml_gguf_get_tensor_ne(const qml_gguf_t * g, int64_t i) { const ti_t * t = ti_at(g, i); return t ? t->ne : nullptr; }
uint32_t qml_gguf_get_tensor_n_dims(const qml_gguf_t * g, int64_t i) { const ti_t * t = ti_at(g, i); return t ? t->n_dims : 0; }
size_t qml_gguf_get_tensor_offset(const qml_gguf_t * g, int64_t i) { const ti_t * t = ti_at(g, i); return t ? QML_CAST(size_t, t->offset) : 0; }
size_t qml_gguf_get_tensor_size(const qml_gguf_t * g, int64_t i) { const ti_t * t = ti_at(g, i); return t ? QML_CAST(size_t, t->size) : 0; }
