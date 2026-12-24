// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// qml_runner_cpu.cpp — the CPU expert workers of qml_serve --expert-host-cpu
//
// Built with -ffp-contract=off: every fp32 step rounds on its own as the device's __fadd_rn / __fmul_rn do.
#include "runner/qml_runner_cpu.h"
#include "tensor/qml_tensor_math.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <cuda_runtime.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

namespace
{
//------------------------------------------------------------
//Func : h2f
//  in: h — f16 bits
// out: its value (exact)
//------------------------------------------------------------
float h2f(uint16_t h)
{
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0)
        v = QML_CAST(float, m) * 0x1p-24f;
    else if (e == 31)
    {
        const uint32_t u = 0x7F800000u | (m << 13);
        memcpy(&v, &u, 4);
    }
    else
    {
        const uint32_t u = ((e + 112) << 23) | (m << 13);
        memcpy(&v, &u, 4);
    }
    return (h & 0x8000u) ? -v : v;
}
float ld16(const uint8_t * p)
{
    uint16_t h;
    memcpy(&h, p, 2);
    return h2f(h);
}
//------------------------------------------------------------
//Func : e8m0_half
//  in: x — E8M0 byte
// out: 2^(x - 128) as the device's e8m0_half
//------------------------------------------------------------
float e8m0_half(uint8_t x)
{
    const uint32_t bits = x < 2 ? 0x00200000u << x : QML_CAST(uint32_t, x - 1) << 23;
    float v;
    memcpy(&v, &bits, 4);
    return v;
}
//------------------------------------------------------------
//Func : fp4_value
//  in: c — E2M1 code
// out: its value times 2 (as the device's fp4_value)
//------------------------------------------------------------
int fp4_value(uint32_t c)
{
    const int m = QML_CAST(int, c & 7), e = m >> 1;
    const int a = e ? (2 + (m & 1)) << (e - 1) : m;
    return (c & 8) ? -a : a;
}
void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m)
{
    if (j < 4)
        d = q[j] & 63, m = q[j + 4] & 63;
    else
        d = QML_CAST(uint8_t, (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)), m = QML_CAST(uint8_t, (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

// one 32-value group decoded as the device's gdec: codes in value order and the block's scales
struct grp_t
{
    int8_t c[32];
    float  a = 0.f, b = 0.f;
    int    ia = 0, ib = 0;
};

//------------------------------------------------------------
//Func : block_of
//  in: type; bb (out) — bytes of a block; bv (out) — values of a block
// out: true for the types the workers take
//------------------------------------------------------------
bool block_of(int type, uint32_t & bb, uint32_t & bv)
{
    switch (type)
    {
    case QML_TENSOR_T_Q4_0: bb = 18, bv = 32; return true;
    case QML_TENSOR_T_Q8_0: bb = 34, bv = 32; return true;
    case QML_TENSOR_T_MXFP4: bb = 17, bv = 32; return true;
    case QML_TENSOR_T_Q3_K: bb = 110, bv = 256; return true;
    case QML_TENSOR_T_Q4_K: bb = 144, bv = 256; return true;
    case QML_TENSOR_T_Q5_K: bb = 176, bv = 256; return true;
    case QML_TENSOR_T_Q6_K: bb = 210, bv = 256; return true;
    default: return false;
    }
}

//------------------------------------------------------------
//Func : gdec_group
//one 32-value group of a block row as the device's gdec (values in order 0 .. 31)
//  in: type; blk — the block; p0 — first value in the block (a multiple of 32); w (out)
// out: none
//------------------------------------------------------------
void gdec_group(int type, const uint8_t * blk, uint32_t p0, grp_t & w)
{
    w.a = w.b = 0.f, w.ia = w.ib = 0;
    if (type == QML_TENSOR_T_Q8_0)
    {
        memcpy(w.c, blk + 2, 32);
        w.a = ld16(blk);
    }
    else if (type == QML_TENSOR_T_Q4_0 || type == QML_TENSOR_T_MXFP4)
    {
        const uint8_t * qs = blk + (type == QML_TENSOR_T_MXFP4 ? 1 : 2);
        for (int i = 0; i < 16; i++)
        {
            const uint32_t lo = qs[i] & 0xFu, hi = qs[i] >> 4;
            if (type == QML_TENSOR_T_Q4_0)
                w.c[i] = QML_CAST(int8_t, QML_CAST(int, lo) - 8), w.c[16 + i] = QML_CAST(int8_t, QML_CAST(int, hi) - 8);
            else
                w.c[i] = QML_CAST(int8_t, fp4_value(lo)), w.c[16 + i] = QML_CAST(int8_t, fp4_value(hi));
        }
        w.a = type == QML_TENSOR_T_MXFP4 ? e8m0_half(blk[0]) : ld16(blk);
    }
    else if (type == QML_TENSOR_T_Q4_K || type == QML_TENSOR_T_Q5_K)
    {
        const uint32_t j = p0 / 64, hi = (p0 % 64) / 32;
        uint8_t sc, mn;
        scale_min_k4(QML_CAST(int, 2 * j + hi), blk + 4, sc, mn);
        w.a = ld16(blk) * QML_CAST(float, sc), w.b = ld16(blk + 2) * QML_CAST(float, mn);
        const uint8_t * qs = blk + (type == QML_TENSOR_T_Q4_K ? 16 : 48) + j * 32;
        for (int v = 0; v < 32; v++)
        {
            uint32_t c = (qs[v] >> (hi ? 4 : 0)) & 0xFu;
            if (type == QML_TENSOR_T_Q5_K)
                c |= ((blk[16 + v] >> (2 * j + hi)) & 1u) << 4;
            w.c[v] = QML_CAST(int8_t, c);
        }
    }
    else if (type == QML_TENSOR_T_Q6_K)
    {
        const uint32_t n = p0 / 128, g = (p0 % 128) / 32;
        const uint8_t * ql = blk + n * 64 + ((g & 1) ? 32 : 0), * qh = blk + 128 + n * 32;
        for (int v = 0; v < 32; v++)
            w.c[v] = QML_CAST(int8_t, QML_CAST(int, ((ql[v] >> (g < 2 ? 0 : 4)) & 0xFu) | (((qh[v] >> (2 * g)) & 3u) << 4)) - 32);
        const int8_t * scv = QML_PTR_CAST(const int8_t *, blk + 192) + n * 8 + 2 * g;
        w.a = ld16(blk + 208), w.ia = scv[0], w.ib = scv[1];
    }
    else   // Q3_K
    {
        const uint32_t n = p0 / 128, j = (p0 % 128) / 32, hb = n * 4 + j;
        int scv[2];
        for (int h = 0; h < 2; h++)
        {
            const int is = QML_CAST(int, n * 8 + j * 2 + h);
            const int lo = is < 8 ? (blk[96 + (is & 7)] & 0xF) : (blk[96 + (is & 7)] >> 4);
            const int hh = (blk[104 + (is & 3)] >> (2 * (is >> 2))) & 3;
            scv[h] = (lo | (hh << 4)) - 32;
        }
        const uint8_t * qs = blk + 32 + n * 32;
        for (int v = 0; v < 32; v++)
            w.c[v] = QML_CAST(int8_t, QML_CAST(int, ((qs[v] >> (2 * j)) & 3u) | (((blk[v] >> hb) & 1u) << 2)) - 4);
        w.a = ld16(blk + 108), w.ia = scv[0], w.ib = scv[1];
    }
}

//------------------------------------------------------------
//Func : gscale_of
//the group's integer sums times its scales in fp32, as the device's gscale
//  in: type; w; s0, s1 — sums of values 0..15 and 16..31 times the input codes; dx; xs
// out: the group's sum
//------------------------------------------------------------
float gscale_of(int type, const grp_t & w, int s0, int s1, float dx, float xs)
{
    if (type == QML_TENSOR_T_Q6_K || type == QML_TENSOR_T_Q3_K)
    {
        const float d = w.a * dx;
        return (d * QML_CAST(float, w.ia)) * QML_CAST(float, s0) + (d * QML_CAST(float, w.ib)) * QML_CAST(float, s1);
    }
    if (type == QML_TENSOR_T_Q4_K || type == QML_TENSOR_T_Q5_K)
        return (w.a * dx) * QML_CAST(float, s0 + s1) - w.b * xs;
    return (w.a * dx) * QML_CAST(float, s0 + s1);
}

//------------------------------------------------------------
//Func : row_dot
//a block row times int8 input groups as the device's per-warp sum: group q into lane q mod 32 in order, then warp_sum's
//butterfly
//  in: type; bb, bv; row; K — values; x — codes [K]; xd, xs — [K / 32]
// out: the sum
//------------------------------------------------------------
bool g_vnni = false;   // AVX-512 VNNI (with VL, BW): rows_dot_vnni for MXFP4 and Q8_0 (cpu_pool_start)

#if defined(__x86_64__)   // AVX2 / AVX-512 VNNI path: x86 only (aarch64, e.g. Jetson, uses row_dot)
//------------------------------------------------------------
//Func : rows_dot_vnni
//row_dot of one MXFP4 or Q8_0 row against nm input rows (the pairs of one expert) with AVX2 / AVX-512 VNNI: each group
//decoded once; per input a group's exact integer sum by vpdpbusd on |codes| and the input with the codes' signs (8 groups at
//a time, their sums by horizontal adds), then for 8 groups at once (a d) is in fp32 added to lanes q mod 32: element by
//element the same steps and order as row_dot (the same bits)
//  in: type; row; K; nm (1 .. 8); x, xd — [nm] the inputs' codes and scales; out (out) — [nm]
// out: none
//------------------------------------------------------------
__attribute__((target("avx2,avx512f,avx512bw,avx512vl,avx512vnni"))) void rows_dot_vnni(int type, const uint8_t * row, uint32_t K, uint32_t nm,
                                                                                          const int8_t * const * x, const float * const * xd, float * out)
{
    const bool mx = type == QML_TENSOR_T_MXFP4;
    const uint32_t bb = mx ? 17 : 34, G = K / 32;
    const __m128i m4 = _mm_set1_epi8(0x0F), tbl = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256 part[8][4];
    for (uint32_t m = 0; m < nm; m++)
        for (int i = 0; i < 4; i++)
            part[m][i] = _mm256_setzero_ps();
    alignas(32) float av[8];
    uint32_t q = 0;
    for (; q + 8 <= G; q += 8)
    {
        // the row two rows ahead (the next rows of this worker's range; the hardware streamer stops at 4 KB pages)
        for (uint32_t o = 0; o < 8 * bb; o += 64)
            _mm_prefetch(QML_PTR_CAST(const char *, row) + 2 * QML_CAST(uint64_t, G) * bb + QML_CAST(uint64_t, q) * bb + o, _MM_HINT_T0);
        __m256i cw[8], aw[8];
        for (int k = 0; k < 8; k++)
        {
            const uint8_t * blk = row + QML_CAST(uint64_t, q + k) * bb;
            if (mx)
            {
                const __m128i qs = _mm_loadu_si128(QML_PTR_CAST(const __m128i *, blk + 1));
                cw[k] = _mm256_set_m128i(_mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(qs, 4), m4)), _mm_shuffle_epi8(tbl, _mm_and_si128(qs, m4)));
                av[k] = e8m0_half(blk[0]);
            }
            else
                cw[k] = _mm256_loadu_si256(QML_PTR_CAST(const __m256i *, blk + 2)), av[k] = ld16(blk);
            aw[k] = _mm256_abs_epi8(cw[k]);
        }
        const __m256 a8 = _mm256_load_ps(av);
        for (uint32_t m = 0; m < nm; m++)
        {
            __m256i d[8];
            for (int k = 0; k < 8; k++)
                d[k] = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw[k],
                                           _mm256_sign_epi8(_mm256_loadu_si256(QML_PTR_CAST(const __m256i *, x[m] + QML_CAST(uint64_t, q + k) * 32)), cw[k]));
            // a group's 8 partial sums: two horizontal adds leave its halves' sums, the halves added
            const __m256i b0 = _mm256_hadd_epi32(_mm256_hadd_epi32(d[0], d[1]), _mm256_hadd_epi32(d[2], d[3]));
            const __m256i b1 = _mm256_hadd_epi32(_mm256_hadd_epi32(d[4], d[5]), _mm256_hadd_epi32(d[6], d[7]));
            const __m256i is = _mm256_set_m128i(_mm_add_epi32(_mm256_castsi256_si128(b1), _mm256_extracti128_si256(b1, 1)),
                                                _mm_add_epi32(_mm256_castsi256_si128(b0), _mm256_extracti128_si256(b0, 1)));
            const __m256 v = _mm256_mul_ps(_mm256_mul_ps(a8, _mm256_loadu_ps(xd[m] + q)), _mm256_cvtepi32_ps(is));
            part[m][(q % 32) / 8] = _mm256_add_ps(part[m][(q % 32) / 8], v);
        }
    }
    for (uint32_t m = 0; m < nm; m++)
    {
        alignas(32) float pt[32];
        for (int i = 0; i < 4; i++)
            _mm256_store_ps(pt + 8 * i, part[m][i]);
        for (uint32_t g = q; g < G; g++)
        {
            const uint8_t * blk = row + QML_CAST(uint64_t, g) * bb;
            int8_t c[32];
            if (mx)
                for (int i = 0; i < 16; i++)
                    c[i] = QML_CAST(int8_t, fp4_value(blk[1 + i] & 0xFu)), c[16 + i] = QML_CAST(int8_t, fp4_value(blk[1 + i] >> 4));
            else
                memcpy(c, blk + 2, 32);
            int sum = 0;
            for (int i = 0; i < 32; i++)
                sum += QML_CAST(int, c[i]) * x[m][QML_CAST(uint64_t, g) * 32 + i];
            const float a = mx ? e8m0_half(blk[0]) : ld16(blk);
            pt[g % 32] = pt[g % 32] + (a * xd[m][g]) * QML_CAST(float, sum);
        }
        for (int o = 16; o > 0; o >>= 1)
        {
            float t[32];
            for (int l = 0; l < 32; l++)
                t[l] = pt[l] + pt[l ^ o];
            memcpy(pt, t, sizeof pt);
        }
        out[m] = pt[0];
    }
}

#endif

//------------------------------------------------------------
//Func : rows_dot
//row_dot of one row against nm input rows (rows_dot_vnni where it applies)
//  in: type; bb, bv; row; K; nm; x, xd, xs — [nm]; out (out) — [nm]
// out: none
//------------------------------------------------------------
void rows_dot(int type, uint32_t bb, uint32_t bv, const uint8_t * row, uint32_t K, uint32_t nm, const int8_t * const * x, const float * const * xd,
              const float * const * xs, float * out);

float row_dot(int type, uint32_t bb, uint32_t bv, const uint8_t * row, uint32_t K, const int8_t * x, const float * xd, const float * xs)
{
    float part[32] = {};
    grp_t w;
    for (uint32_t q = 0; q < K / 32; q++)
    {
        const uint32_t k0 = q * 32;
        gdec_group(type, row + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv, w);
        int s0 = 0, s1 = 0;
        for (int i = 0; i < 16; i++)
            s0 += QML_CAST(int, w.c[i]) * x[k0 + i], s1 += QML_CAST(int, w.c[16 + i]) * x[k0 + 16 + i];
        part[q % 32] = part[q % 32] + gscale_of(type, w, s0, s1, xd[q], xs[q]);
    }
    for (int o = 16; o > 0; o >>= 1)
    {
        float t[32];
        for (int l = 0; l < 32; l++)
            t[l] = part[l] + part[l ^ o];
        memcpy(part, t, sizeof part);
    }
    return part[0];
}

void rows_dot(int type, uint32_t bb, uint32_t bv, const uint8_t * row, uint32_t K, uint32_t nm, const int8_t * const * x, const float * const * xd,
              const float * const * xs, float * out)
{
#if defined(__x86_64__)
    if (g_vnni && (type == QML_TENSOR_T_MXFP4 || type == QML_TENSOR_T_Q8_0))
        return rows_dot_vnni(type, row, K, nm, x, xd, out);
#endif
    for (uint32_t m = 0; m < nm; m++)
        out[m] = row_dot(type, bb, bv, row, K, x[m], xd[m], xs[m]);
}

//------------------------------------------------------------
//Func : glu_of
//the activation of a (gate, up) pair after their biases, as the device's glu<true> (glu_portable: the same bits)
//  in: L — the layer; e — expert; r — row; g, u — the sums
// out: activation
//------------------------------------------------------------
float glu_of(const cpu_layer_t & L, uint32_t e, uint32_t r, float g, float u)
{
    if (!L.gate_b.empty())
        g = g + L.gate_b[QML_CAST(uint64_t, e) * L.F + r];
    if (!L.up_b.empty())
        u = u + L.up_b[QML_CAST(uint64_t, e) * L.F + r];
    return glu_portable(L.act, L.alpha, L.limit, L.beta, L.value_beta, g, u);
}

//------------------------------------------------------------
//Func : quant_group
//32 values as int8 codes as the device's quant32 (d = max |v| / 127, q = round(v / d), s = d * sum q)
//  in: v — [32]; q (out) — [32]; d, s (out)
// out: none
//------------------------------------------------------------
void quant_group(const float * v, int8_t * q, float & d, float & s)
{
    float a = 0.f;
    for (int i = 0; i < 32; i++)
        a = fmaxf(a, fabsf(v[i]));
    d = a / 127.0f;
    int sum = 0;
    for (int i = 0; i < 32; i++)
    {
        const int qi = a == 0.0f ? 0 : QML_CAST(int, roundf(v[i] / d));
        q[i] = QML_CAST(int8_t, qi), sum += qi;
    }
    s = d * QML_CAST(float, sum);
}

double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

struct cpu_pool_t
{
    qml_tensor_cpu_job_t *   job = nullptr;
    uint32_t                 n_expert = 0, E = 0, F_max = 0;
    std::vector<cpu_layer_t> layers;
    std::vector<std::thread> th;
    uint32_t                 nw = 0;
    std::atomic<bool>        stop{false};
    std::atomic<unsigned>    gen{0}, bar_cnt{0}, bar_phase{0};
    unsigned                 seen = 0;
    // the job being computed (set by the lead before gen moves)
    uint32_t                 n = 0, S = 0, top_k = 0, layer = 0;
    std::vector<uint32_t>    pr, ex, tok;               // [n] pair index, expert, token of the job's k-th pair
    std::vector<uint32_t>    gs;                        // the job's pairs grouped by expert: order of k, group starts
    std::vector<uint32_t>    gk, g0;
    uint32_t                 ng = 0;
    std::vector<float>       act;                       // [pairs_max][F_max] activations
    std::vector<int8_t>      aq;                        // [pairs_max][F_max] their codes
    std::vector<float>       ad, as;                    // [pairs_max][F_max / 32]
    // counts (lead): jobs, pairs, seconds
    uint64_t                 jobs = 0, pairs = 0;
    double                   busy = 0.;
};

namespace
{
void barrier(cpu_pool_t * c)
{
    const unsigned ph = c->bar_phase.load(std::memory_order_acquire);
    if (c->bar_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == c->nw)
    {
        c->bar_cnt.store(0, std::memory_order_relaxed);
        c->bar_phase.store(ph + 1, std::memory_order_release);
    }
    else
        while (c->bar_phase.load(std::memory_order_acquire) == ph)
            qml_cpu_pause();
}
void part_of(uint32_t w, uint32_t nw, uint64_t total, uint64_t & a, uint64_t & b)
{
    a = total * w / nw, b = total * (w + 1) / nw;
}

//------------------------------------------------------------
//Func : job_work
//worker w's share of the job: gate / up rows of every pair (by expert), the activations' int8 groups, the down rows into
//the board's y
//  in: c; w — worker index
// out: none
//------------------------------------------------------------
void job_work(cpu_pool_t * c, uint32_t w)
{
    qml_tensor_cpu_job_t * j = c->job;
    uint8_t * b = QML_PTR_CAST(uint8_t *, j);
    const cpu_layer_t & L = c->layers[c->layer];
    const uint32_t E = j->E, F = L.F, em = j->e_max, nw = c->nw;
    const int8_t * xq = QML_PTR_CAST(const int8_t *, b + j->o_xq);
    const float * xd = QML_PTR_CAST(const float *, b + j->o_xd), * xs = QML_PTR_CAST(const float *, b + j->o_xs);
    float * y = QML_PTR_CAST(float *, b + j->o_y);
    uint32_t gbb = 0, gbv = 1, dbb = 0, dbv = 1;
    block_of(L.gate_type, gbb, gbv), block_of(L.down_type, dbb, dbv);
    uint64_t a, e;
    // gate / up: rows of each pair group
    part_of(w, nw, QML_CAST(uint64_t, c->ng) * F, a, e);
    for (uint64_t i = a; i < e; i++)
    {
        const uint32_t g = QML_CAST(uint32_t, i / F), r = QML_CAST(uint32_t, i % F);
        const uint32_t ex = c->ex[c->gk[c->g0[g]]];
        const uint8_t * grow = L.gate + QML_CAST(uint64_t, ex) * L.gate_nb2 + QML_CAST(uint64_t, r) * L.gate_nb1;
        const uint8_t * urow = L.up + QML_CAST(uint64_t, ex) * L.up_nb2 + QML_CAST(uint64_t, r) * L.up_nb1;
        // the expert's pairs, 8 at a time: each group of the rows decoded once for them
        for (uint32_t m0 = c->g0[g]; m0 < c->g0[g + 1]; m0 += 8)
        {
            const uint32_t nm = std::min<uint32_t>(8, c->g0[g + 1] - m0);
            const int8_t * xs8[8];
            const float * dx8[8], * sx8[8];
            float gv[8], uv[8];
            for (uint32_t m = 0; m < nm; m++)
            {
                const uint32_t s = c->tok[c->gk[m0 + m]];
                xs8[m] = xq + QML_CAST(uint64_t, s) * em, dx8[m] = xd + QML_CAST(uint64_t, s) * (em / 32), sx8[m] = xs + QML_CAST(uint64_t, s) * (em / 32);
            }
            if (L.act == 4)                                    // ReLU^2 without a gate (Amazon Ergo): no gate rows
                std::fill(gv, gv + nm, 0.0f);
            else
                rows_dot(L.gate_type, gbb, gbv, grow, E, nm, xs8, dx8, sx8, gv);
            rows_dot(L.up_type, gbb, gbv, urow, E, nm, xs8, dx8, sx8, uv);
            for (uint32_t m = 0; m < nm; m++)
                c->act[QML_CAST(uint64_t, c->gk[m0 + m]) * c->F_max + r] = glu_of(L, ex, r, gv[m], uv[m]);
        }
    }
    barrier(c);
    // the activations' int8 groups
    part_of(w, nw, QML_CAST(uint64_t, c->n) * (F / 32), a, e);
    for (uint64_t i = a; i < e; i++)
    {
        const uint32_t k = QML_CAST(uint32_t, i / (F / 32)), q = QML_CAST(uint32_t, i % (F / 32));
        quant_group(&c->act[QML_CAST(uint64_t, k) * c->F_max + q * 32], &c->aq[QML_CAST(uint64_t, k) * c->F_max + q * 32],
                    c->ad[QML_CAST(uint64_t, k) * (c->F_max / 32) + q], c->as[QML_CAST(uint64_t, k) * (c->F_max / 32) + q]);
    }
    barrier(c);
    // down rows into y
    part_of(w, nw, QML_CAST(uint64_t, c->ng) * E, a, e);
    for (uint64_t i = a; i < e; i++)
    {
        const uint32_t g = QML_CAST(uint32_t, i / E), r = QML_CAST(uint32_t, i % E);
        const uint32_t ex = c->ex[c->gk[c->g0[g]]];
        const uint8_t * drow = L.down + QML_CAST(uint64_t, ex) * L.down_nb2 + QML_CAST(uint64_t, r) * L.down_nb1;
        for (uint32_t m0 = c->g0[g]; m0 < c->g0[g + 1]; m0 += 8)
        {
            const uint32_t nm = std::min<uint32_t>(8, c->g0[g + 1] - m0);
            const int8_t * a8[8];
            const float * d8[8] = {}, * s8[8] = {};
            float v[8];
            for (uint32_t m = 0; m < nm; m++)
            {
                const uint64_t k = c->gk[m0 + m];
                a8[m] = &c->aq[k * c->F_max], d8[m] = &c->ad[k * (c->F_max / 32)], s8[m] = &c->as[k * (c->F_max / 32)];
            }
            rows_dot(L.down_type, dbb, dbv, drow, F, nm, a8, d8, s8, v);
            for (uint32_t m = 0; m < nm; m++)
                y[QML_CAST(uint64_t, c->gk[m0 + m]) * em + r] = L.down_b.empty() ? v[m] : v[m] + L.down_b[QML_CAST(uint64_t, ex) * E + r];
        }
    }
    barrier(c);
}

//------------------------------------------------------------
//Func : pool_worker
//a worker: the lead (w 0) watches the board's seq, reads the job and groups its pairs by expert; all do their share; the lead
//sets done = seq. Idle: spinning for 2 ms after the last job, then polling every 50 us
//  in: c; w; cpu — the CPU to pin to (-1: none)
// out: none
//------------------------------------------------------------
void pool_worker(cpu_pool_t * c, uint32_t w, int cpu)
{
    if (cpu >= 0)
    {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        sched_setaffinity(0, sizeof one, &one);
    }
    unsigned my = 0;
    double last = now_s();
    while (!c->stop.load(std::memory_order_relaxed))
    {
        if (w == 0)
        {
            const unsigned s = c->job->seq;
            if (s == c->seen)
            {
                if (now_s() - last > 0.002)
                {
                    const struct timespec ts{0, 50000};
                    nanosleep(&ts, nullptr);
                }
                else
                    qml_cpu_pause();
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            c->seen = s;
            qml_tensor_cpu_job_t * j = c->job;
            c->n = j->n, c->S = j->S, c->top_k = j->top_k, c->layer = j->key0 / c->n_expert;
            const int32_t * jp = QML_PTR_CAST(const int32_t *, QML_PTR_CAST(uint8_t *, j) + j->o_pair);
            for (uint32_t k = 0; k < c->n; k++)
            {
                const uint32_t v = QML_CAST(uint32_t, jp[k]);
                c->pr[k] = v & 0xFFFFu, c->ex[k] = v >> 16, c->tok[k] = (v & 0xFFFFu) / c->top_k, c->gk[k] = k;
            }
            std::stable_sort(c->gk.begin(), c->gk.begin() + c->n, [c](uint32_t x, uint32_t y) { return c->ex[x] < c->ex[y]; });
            c->ng = 0;
            for (uint32_t m = 0; m < c->n; m++)
                if (m == 0 || c->ex[c->gk[m]] != c->ex[c->gk[m - 1]])
                    c->g0[c->ng++] = m;
            c->g0[c->ng] = c->n;
            last = now_s();
            c->gen.fetch_add(1, std::memory_order_release);
        }
        else
        {
            if (c->gen.load(std::memory_order_acquire) == my)
            {
                if (now_s() - last > 0.002)
                {
                    const struct timespec ts{0, 50000};
                    nanosleep(&ts, nullptr);
                }
                else
                    qml_cpu_pause();
                continue;
            }
        }
        my = c->gen.load(std::memory_order_acquire);
        const double t0 = now_s();
        if (c->n && c->layer < c->layers.size() && c->layers[c->layer].on)
            job_work(c, w);
        else
            barrier(c);
        last = now_s();
        if (w == 0)
        {
            std::atomic_thread_fence(std::memory_order_release);
            c->job->done = c->seen;
            c->jobs++, c->pairs += c->n, c->busy += last - t0;
        }
    }
}

//------------------------------------------------------------
//Func : node_cpus
//the CPUs of the GPU's NUMA node the process may use (all the process may use when the node is unknown)
//  in: gpu — CUDA device index
// out: CPU numbers
//------------------------------------------------------------
std::vector<int> node_cpus(int gpu)
{
    cpu_set_t cs;
    std::vector<int> mine, near;
    if (sched_getaffinity(0, sizeof cs, &cs) == 0)
        for (int i = 0; i < CPU_SETSIZE; i++)
            if (CPU_ISSET(i, &cs))
                mine.push_back(i);
    char bus[64] = {};
    int node = -1;
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, gpu) == cudaSuccess)
    {
        for (char * p = bus; *p; p++)
            *p = QML_CAST(char, tolower(*p));
        FILE * f = fopen((std::string("/sys/bus/pci/devices/") + bus + "/numa_node").c_str(), "r");
        if (f)
        {
            if (fscanf(f, "%d", &node) != 1)
                node = -1;
            fclose(f);
        }
    }
    cudaGetLastError();
    if (node >= 0)
    {
        FILE * f = fopen(("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist").c_str(), "r");
        char line[4096] = {};
        if (f && fgets(line, sizeof line, f))
        {
            std::vector<bool> on(CPU_SETSIZE, false);
            for (char * p = line; *p && *p != '\n';)
            {
                int lo = QML_CAST(int, strtol(p, &p, 10)), hi = lo;
                if (*p == '-')
                    hi = QML_CAST(int, strtol(p + 1, &p, 10));
                for (int i = lo; i <= hi && i < CPU_SETSIZE; i++)
                    on[i] = true;
                if (*p == ',')
                    p++;
                else if (*p && *p != '\n')
                    break;
            }
            for (int i : mine)
                if (on[i])
                    near.push_back(i);
        }
        if (f)
            fclose(f);
    }
    return near.empty() ? mine : near;
}
} // namespace

bool cpu_type_ok(int type)
{
    uint32_t bb, bv;
    return block_of(type, bb, bv);
}

cpu_pool_t * cpu_pool_start(qml_tensor_cpu_job_t * job, uint32_t n_expert, uint32_t E, std::vector<cpu_layer_t> layers, uint32_t workers, int gpu)
{
    if (!job || !n_expert || !workers)
        return nullptr;
    cpu_pool_t * c = new cpu_pool_t;
    c->job = job, c->n_expert = n_expert, c->E = E, c->layers = std::move(layers);
    for (const cpu_layer_t & L : c->layers)
        c->F_max = std::max(c->F_max, L.F);
    const uint32_t P = job->pairs_max;
    c->pr.assign(P, 0), c->ex.assign(P, 0), c->tok.assign(P, 0), c->gk.assign(P, 0), c->g0.assign(P + 1, 0);
    c->act.assign(QML_CAST(size_t, P) * c->F_max, 0.f), c->aq.assign(QML_CAST(size_t, P) * c->F_max, 0);
    c->ad.assign(QML_CAST(size_t, P) * (c->F_max / 32), 0.f), c->as.assign(QML_CAST(size_t, P) * (c->F_max / 32), 0.f);
    c->seen = job->seq;
#if defined(__x86_64__)
    g_vnni = __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx2");
#endif
    const std::vector<int> cpus = node_cpus(gpu);
    c->nw = std::max<uint32_t>(1, std::min<uint32_t>(workers, QML_CAST(uint32_t, cpus.size())));
    for (uint32_t w = 0; w < c->nw; w++)
        c->th.emplace_back(pool_worker, c, w, cpus.empty() ? -1 : cpus[cpus.size() - c->nw + w]);
    qml_log(QML_LOG_INFO, "runner", "--expert-host-cpu: %u CPU workers on CPUs %d .. %d (the GPU's NUMA node: %zu CPUs); MXFP4 / Q8_0 rows by %s", c->nw,
            cpus.empty() ? -1 : cpus[cpus.size() - c->nw], cpus.empty() ? -1 : cpus.back(), cpus.size(), g_vnni ? "AVX-512 VNNI" : "plain C++");
    return c;
}

void cpu_pool_stop(cpu_pool_t * c)
{
    if (!c)
        return;
    c->stop = true;
    for (std::thread & t : c->th)
        t.join();
    if (c->jobs)
        qml_log(QML_LOG_INFO, "runner", "--expert-host-cpu: %llu jobs, %.2f pairs a job, %.0f us a job", QML_CAST(unsigned long long, c->jobs),
                QML_CAST(double, c->pairs) / QML_CAST(double, c->jobs), c->busy * 1e6 / QML_CAST(double, c->jobs));
    delete c;
}
