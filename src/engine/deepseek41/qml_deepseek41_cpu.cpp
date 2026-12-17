// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// engine/deepseek41/qml_deepseek41_cpu.cpp — DeepSeek-V4.1-Flash on one H200: routed experts that are not on the GPU computed by the
// CPU where they lie (the pinned RAM tier), instead of being swapped over PCIe (--expert-cpu N).
// Only activations cross PCIe. The GPU posts a job in mapped host memory (cx_job_t: pairs, RAM slots, routing weights,
// the pass's fp8 rows) and bumps seq; CPU workers spinning on seq compute up (gate / up) -> SwiGLU (clamp 10, routing
// weight) -> bf16 -> fp8 per 32 (as act_qw_k) -> down -> bf16 rows, then set done = seq; the GPU's wait kernel copies the rows
// into its expert outputs. Sums run in another order than exp_up_k / exp_down_k (products exact, fp32 sums): not the same
// bits. Unit check against a plain reference of exp_up_k -> act_qw_k -> exp_down_k: output error 2.9e-3 of the largest (bf16).
// Products by AVX512-BF16 dot products (e2m1 and fp8-times-scale values are exact in bf16); the RAM tier on 2 MB pages.
// Built with g++ -O3 -march=native (AVX-512 F / BW / BF16); linked into the engine.
#if defined(__x86_64__)
#include <immintrin.h>
#include <sched.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <thread>
#include <vector>
#include <chrono>

#include "engine/deepseek41/qml_deepseek41_cpu.h"

namespace
{
constexpr int D = CX_D, I = CX_I, NBU = D / 32, NBD = I / 32;
// the expert layout of the store / the RAM tier: [w1 fp4 [I][D/2] | s1 [I][D/32] sf_at | w3 | s3 | w2 [D][I/2] | s2 sf_at]
constexpr long EW1 = (long)I * D / 2, ES1 = (long)I * D / 32, EW2 = (long)D * I / 2;
constexpr long O_S1 = EW1, O_W3 = EW1 + ES1, O_S3 = 2 * EW1 + ES1, O_W2 = 2 * EW1 + 2 * ES1, O_S2 = O_W2 + EW2;
inline long sf_at(long n, int kb, int nb) { return (((n >> 7) * (nb >> 2) + (kb >> 2)) << 9) + ((n & 31) << 4) + (((n >> 5) & 3) << 2) + (kb & 3); }
inline float e8m0(uint8_t b) { uint32_t u = b == 0 ? 0x00400000u : (uint32_t)b << 23; float f; memcpy(&f, &u, 4); return f; }
float FP8[256];   // e4m3 -> float
inline float bfr(float x)   // round to bf16 (nearest even), as __float2bfloat16
{
    uint32_t u; memcpy(&u, &x, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return x;
    u += 0x7fff + ((u >> 16) & 1);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}
inline uint16_t bf16_bits(float x) { x = bfr(x); uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }
inline float round_scale(float amax)   // 2 ^ ceil(log2(amax / 448)), as round_scale
{
    float v = amax * (1.f / 448.f);
    uint32_t b; memcpy(&b, &v, 4);
    int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) ? 1 : 0);
    uint32_t r = (uint32_t)(e + 127) << 23;
    float f; memcpy(&f, &r, 4);
    return f;
}
uint8_t f_e4m3(float x)   // float -> e4m3, nearest even, finite saturation (x already in [-448, 448]); the reference of act_fp8_bf16
{
    uint8_t best = 0;
    float bd = INFINITY;
    // magnitude by search over the 127 finite codes (the act row is 2,304 values a pair: cheap enough)
    const float a = fabsf(x);
    int lo = 0, hi = 126;
    while (lo < hi) { int m = (lo + hi + 1) / 2; if (FP8[m] <= a) lo = m; else hi = m - 1; }
    for (int c = lo; c <= std::min(lo + 1, 126); c++) {
        float d = fabsf(FP8[c] - a);
        if (d < bd || (d == bd && !(c & 1))) bd = d, best = (uint8_t)c;
    }
    return best | (x < 0 && best ? 0x80 : 0);
}

// 32 values y (one K block) -> fp8 e4m3 per the block scale sc (a power of two) -> bf16 operands with sc, in kx order at ap
// (block kb): the same values as f2bf(FP8[f_e4m3(clamp(y / sc))] * sc) (nearest even, the subnormals in steps of 2^-9,
// -0 as +0), by float bit operations instead of a search
inline void act_fp8_bf16(const float * y, float sc, uint16_t * ap, int kb)
{
    const __m512 inv = _mm512_set1_ps(1.f / sc), scv = _mm512_set1_ps(sc), lim = _mm512_set1_ps(448.f), mlim = _mm512_set1_ps(-448.f);
    const __m512 sub = _mm512_set1_ps(0x1p-6f), s512 = _mm512_set1_ps(512.f), i512 = _mm512_set1_ps(1.f / 512.f), zero = _mm512_setzero_ps();
    const __m512i one = _mm512_set1_epi32(1), bias = _mm512_set1_epi32(0x7ffff), keep = _mm512_set1_epi32((int)0xfff00000u),
                  absm = _mm512_set1_epi32(0x7fffffff), sgn = _mm512_set1_epi32((int)0x80000000u);
    __m256i w[2];
    for (int h = 0; h < 2; h++) {
        const __m512 x = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(y + 16 * h), inv), mlim), lim);
        const __m512i u = _mm512_castps_si512(x), a = _mm512_and_si512(u, absm);
        const __m512i rn = _mm512_and_si512(_mm512_add_epi32(a, _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(a, 20), one))), keep);
        const __m512 af = _mm512_castsi512_ps(a);
        const __m512 rs = _mm512_mul_ps(_mm512_roundscale_ps(_mm512_mul_ps(af, s512), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), i512);
        const __m512 r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(af, sub, _CMP_LT_OQ), _mm512_castsi512_ps(rn), rs);
        const __m512i rv = _mm512_or_si512(_mm512_castps_si512(r), _mm512_maskz_and_epi32(_mm512_cmp_ps_mask(r, zero, _CMP_NEQ_OQ), u, sgn));
        w[h] = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(_mm512_mul_ps(_mm512_castsi512_ps(rv), scv)), 16));
    }
    // value v of the block -> word (v & 3) * 8 + v / 4, then 8 words to each of its four places
    static const __m512i P = [] {
        alignas(64) uint16_t t[32];
        for (int j = 0; j < 4; j++) for (int i = 0; i < 8; i++) t[j * 8 + i] = (uint16_t)(4 * i + j);
        return _mm512_load_si512(t);
    }();
    const __m512i z = _mm512_permutexvar_epi16(P, _mm512_inserti64x4(_mm512_castsi256_si512(w[0]), w[1], 1));
    uint16_t * base = ap + (kb >> 2) * 128 + (kb & 3) * 8;
    _mm_storeu_si128((__m128i *)(base), _mm512_extracti32x4_epi32(z, 0));
    _mm_storeu_si128((__m128i *)(base + 32), _mm512_extracti32x4_epi32(z, 1));
    _mm_storeu_si128((__m128i *)(base + 64), _mm512_extracti32x4_epi32(z, 2));
    _mm_storeu_si128((__m128i *)(base + 96), _mm512_extracti32x4_epi32(z, 3));
}

struct pool_t
{
    cx_job_t * job = nullptr;           // the job being computed
    cx_job_t * boards[CX_BOARDS] = {};  // the job boards watched (two with --two-batch-overlap: one a half of the pass)
    unsigned seen_b[CX_BOARDS] = {};
    int nboard = 0, next = 0, cur = 0;
    const uint8_t * ram = nullptr;
    long estride = 0;
    int nw = 0;
    std::vector<std::thread> th;
    std::atomic<unsigned> gen{0}, arrive{0};
    std::atomic<bool> stop{false};
    unsigned seen = 0;
    // bf16 operands (exact: e4m3 values times a power of two) in the order row_dots decodes the weights: per 128 values
    // (64 weight bytes = 32 words), value k at (k & 3) * 32 + (k & 127) / 4 (kx)
    std::vector<uint16_t> x;            // [pair][D] the FFN input
    std::vector<float> g, u;            // [pair][I] up sums
    std::vector<uint16_t> a;            // [pair][I] the act after SwiGLU and fp8
    int n = 0;
    // pairs grouped by expert (the RAM slot): a group's weights are decoded once for all its pairs
    int ng = 0, gstart[CX_MAX + 1], gpair[CX_MAX];
    int spare = -1;   // a CPU left for the caller's other threads
    // job times (the lead worker): count, pairs, seconds from seeing seq to done, the longest
    long jobs = 0, pairs = 0;
    double busy = 0, longest = 0, t_seen = 0;
    double st[5] = {};   // the lead worker's time in each stage (grouping, input, up, act, down)
};
pool_t P;
inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// e2m1 code -> bf16 bits (sign included), for _mm512_permutexvar_epi16: entries 16..31 repeat 0..15, so an index word's
// bit 4 (the next nibble's low bit) is ignored and a word shifted by 0 / 4 / 8 / 12 needs no mask
__m512i LUTW;   // built in cx_start
inline int kx(int k) { return (k & ~127) | ((k & 3) << 5) | ((k & 127) >> 2); }   // value k's place in a bf16 operand
inline uint16_t f2bf(float x) { uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }   // exact values only
// one weight row against NP pairs' bf16 operands: sum over K of e2m1 weight times x, a scale per 32 (sf_at); a step = 128
// values: 64 bytes = 32 words, each word's four nibbles (values 4w .. 4w + 3) looked up by vpermw after shifts of 0 / 4 / 8 /
// 12; four bf16 dot products (products exact, fp32 sums) leave lane l the sum of values 8l .. 8l + 7 (block l / 4), times
// a scale vector made from the four ue8m0 bytes of the step's blocks (consecutive in sf_at), added up
template <int NP>
inline void row_dots(const uint8_t * w, const uint8_t * sc, long n, int nb, const uint16_t * const * x, float * out)
{
    __m512 acc[NP];
#pragma GCC unroll 8
    for (int p = 0; p < NP; p++) acc[p] = _mm512_setzero_ps();
    const __m512i L = LUTW, SH = _mm512_set_epi32(24, 24, 24, 24, 16, 16, 16, 16, 8, 8, 8, 8, 0, 0, 0, 0), FF = _mm512_set1_epi32(0xff),
                  SUB = _mm512_set1_epi32(0x00400000);   // ue8m0 0 -> 2^-127 as e8m0()
    const uint8_t * s4 = sc + ((((n >> 7) * (nb >> 2)) << 9) + ((n & 31) << 4) + (((n >> 5) & 3) << 2));
    for (int c = 0; c < nb / 4; c++) {
        _mm_prefetch((const char *)w + 5120 + c * 64, _MM_HINT_T0);   // two up rows ahead (the streamer stops at 4 KB pages)
        const __m512i b = _mm512_loadu_si512(w + c * 64);
        const __m512i z0 = _mm512_permutexvar_epi16(b, L), z1 = _mm512_permutexvar_epi16(_mm512_srli_epi16(b, 4), L),
                      z2 = _mm512_permutexvar_epi16(_mm512_srli_epi16(b, 8), L), z3 = _mm512_permutexvar_epi16(_mm512_srli_epi16(b, 12), L);
        int d;
        memcpy(&d, s4 + c * 512, 4);
        const __m512 sv = _mm512_castsi512_ps(_mm512_max_epu32(_mm512_slli_epi32(_mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(d), SH), FF), 23), SUB));
#pragma GCC unroll 8
        for (int p = 0; p < NP; p++) {
            const uint16_t * xp = x[p] + c * 128;
            __m512 t = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)z0, (__m512bh)_mm512_loadu_si512(xp));
            t = _mm512_dpbf16_ps(t, (__m512bh)z1, (__m512bh)_mm512_loadu_si512(xp + 32));
            t = _mm512_dpbf16_ps(t, (__m512bh)z2, (__m512bh)_mm512_loadu_si512(xp + 64));
            t = _mm512_dpbf16_ps(t, (__m512bh)z3, (__m512bh)_mm512_loadu_si512(xp + 96));
            acc[p] = _mm512_fmadd_ps(t, sv, acc[p]);
        }
    }
#pragma GCC unroll 8
    for (int p = 0; p < NP; p++) out[p] = _mm512_reduce_add_ps(acc[p]);
}
inline void row_dots_n(int np, const uint8_t * w, const uint8_t * sc, long n, int nb, const uint16_t * const * x, float * out)
{
    switch (np) {
    case 1: row_dots<1>(w, sc, n, nb, x, out); break;
    case 2: row_dots<2>(w, sc, n, nb, x, out); break;
    case 3: row_dots<3>(w, sc, n, nb, x, out); break;
    case 4: row_dots<4>(w, sc, n, nb, x, out); break;
    case 5: row_dots<5>(w, sc, n, nb, x, out); break;
    case 6: row_dots<6>(w, sc, n, nb, x, out); break;
    case 7: row_dots<7>(w, sc, n, nb, x, out); break;
    default: row_dots<8>(w, sc, n, nb, x, out); break;
    }
}
// split [0, total) over the workers
inline void part(int w, int nw, long total, long & a, long & b) { a = total * w / nw; b = total * (w + 1) / nw; }
void barrier(int nw)
{
    static std::atomic<unsigned> cnt{0}, phase{0};
    const unsigned ph = phase.load(std::memory_order_acquire);
    if (cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == (unsigned)nw) {
        cnt.store(0, std::memory_order_relaxed);
        phase.store(ph + 1, std::memory_order_release);
    } else
        while (phase.load(std::memory_order_acquire) == ph) _mm_pause();
}
void work(int w)
{
    cx_job_t & j = *P.job;
    const int nw = P.nw, n = P.n;
    long a, b;
    // 0: pairs grouped by RAM slot (the lead worker; pair order within a group; at most 8 pairs a group)
    if (w == 0) {
        int idx[CX_MAX];
        for (int p = 0; p < n; p++) idx[p] = p;
        std::stable_sort(idx, idx + n, [&](int x, int y) { return j.ram[x] < j.ram[y]; });
        int ng = 0;
        for (int i = 0; i < n; i++) {
            if (i == 0 || j.ram[idx[i]] != j.ram[idx[i - 1]] || i - P.gstart[ng - 1] >= 8) P.gstart[ng++] = i;
            P.gpair[i] = idx[i];
        }
        P.gstart[ng] = n, P.ng = ng;
    }
    double tq = now_s();
    auto mark = [&](int k) { if (w == 0) { const double t = now_s(); P.st[k] += t - tq; tq = t; } };
    barrier(nw);
    mark(0);
    const int ng = P.ng;
    // 1: fp8 rows of the pairs' tokens -> bf16 with the block scale (exact), in the weight order of row_dots
    part(w, nw, (long)n * NBU, a, b);
    for (long i = a; i < b; i++) {
        const int p = (int)(i / NBU), kb = (int)(i % NBU), t = j.tok[p];
        const float s = j.xs[t][kb];
        uint16_t * xp = &P.x[(long)p * D];
        for (int v = 0; v < 32; v++) xp[kx(kb * 32 + v)] = f2bf(FP8[j.xq[t][kb * 32 + v]] * s);
    }
    barrier(nw);
    mark(1);
    // 2: gate / up rows, a group's pairs together
    part(w, nw, (long)ng * I * 2, a, b);
    for (long i = a; i < b; i++) {
        const int gi = (int)(i / (2L * I)), r = (int)(i % (2L * I)), row = r >> 1, up = r & 1;
        const int g0 = P.gstart[gi], np = P.gstart[gi + 1] - g0;
        const uint8_t * e = P.ram + (long)j.ram[P.gpair[g0]] * P.estride;
        const uint16_t * xs[8];
        float o[8];
        for (int k = 0; k < np; k++) xs[k] = &P.x[(long)P.gpair[g0 + k] * D];
        row_dots_n(np, e + (up ? O_W3 : 0) + (long)row * (D / 2), e + (up ? O_S3 : O_S1), row, NBU, xs, o);
        for (int k = 0; k < np; k++) (up ? P.u : P.g)[(long)P.gpair[g0 + k] * I + row] = o[k];
    }
    barrier(nw);
    mark(2);
    // 3: SwiGLU (as exp_up_k), bf16, fp8 per 32 (as act_qw_k) -> bf16 operands with the scale
    part(w, nw, (long)n * NBD, a, b);
    for (long i = a; i < b; i++) {
        const int p = (int)(i / NBD), kb = (int)(i % NBD);
        float y[32], amax = 0.f;
        for (int v = 0; v < 32; v++) {
            float gf = bfr(P.g[(long)p * I + kb * 32 + v]), uf = bfr(P.u[(long)p * I + kb * 32 + v]);
            uf = fminf(fmaxf(uf, -10.f), 10.f), gf = fminf(gf, 10.f);
            y[v] = bfr(gf / (1.f + expf(-gf)) * uf * j.wt[p]);
            amax = fmaxf(amax, fabsf(y[v]));
        }
        act_fp8_bf16(y, round_scale(fmaxf(amax, 1e-4f)), &P.a[(long)p * I], kb);
    }
    barrier(nw);
    mark(3);
    // 4: down rows -> bf16 into the job, a group's pairs together
    part(w, nw, (long)ng * D, a, b);
    for (long i = a; i < b; i++) {
        const int gi = (int)(i / D), row = (int)(i % D);
        const int g0 = P.gstart[gi], np = P.gstart[gi + 1] - g0;
        const uint8_t * e = P.ram + (long)j.ram[P.gpair[g0]] * P.estride;
        const uint16_t * as[8];
        float o[8];
        for (int k = 0; k < np; k++) as[k] = &P.a[(long)P.gpair[g0 + k] * I];
        row_dots_n(np, e + O_W2 + (long)row * (I / 2), e + O_S2, row, NBD, as, o);
        for (int k = 0; k < np; k++) j.out[P.gpair[g0 + k]][row] = bf16_bits(o[k]);
    }
    barrier(nw);
    mark(4);
}
void worker(int w, int cpu)
{
    if (cpu >= 0) { cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu, &one); sched_setaffinity(0, sizeof one, &one); }
    unsigned my = 0;
    while (!P.stop.load(std::memory_order_relaxed)) {
        if (w == 0) {   // the lead worker watches the boards, from the one after the last served
            int b = -1;
            for (int k = 0; k < P.nboard && b < 0; k++) {
                const int c = (P.next + k) % P.nboard;
                if (P.boards[c]->seq != P.seen_b[c]) b = c;
            }
            if (b < 0) { _mm_pause(); continue; }
            std::atomic_thread_fence(std::memory_order_acquire);
            P.cur = b, P.next = (b + 1) % P.nboard, P.job = P.boards[b];
            P.seen = P.seen_b[b] = P.job->seq;
            P.n = P.job->n;
            P.t_seen = now_s();
            P.gen.fetch_add(1, std::memory_order_release);
        } else {
            if (P.gen.load(std::memory_order_acquire) == my) { _mm_pause(); continue; }
        }
        my = P.gen.load(std::memory_order_acquire);
        if (P.n > 0) work(w);
        barrier(P.nw);
        if (w == 0) {
            std::atomic_thread_fence(std::memory_order_release);
            P.job->done = P.seen;
            const double d = now_s() - P.t_seen;
            P.jobs++, P.pairs += P.n, P.busy += d, P.longest = std::max(P.longest, d);
        }
    }
}
}   // namespace

//Func : cx_start
//CPU workers for the experts not on the GPU: one per CPU of this process's set (the first `workers`), spinning on the boards'
//seq (a board's jobs in order; the boards in turn)
//  in: jobs, njobs — the job boards (mapped host memory, at most CX_BOARDS); ram — the RAM tier (expert slots of estride
//      bytes); workers
// out: 0, or -1 when no CPUs
int cx_start(cx_job_t * const * jobs, int njobs, const uint8_t * ram, long estride, int workers)
{
    for (int c = 0; c < 256; c++) { uint8_t e = (c >> 3) & 15, m = c & 7; float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6); FP8[c] = (c & 0x80) ? -v : v; }
    FP8[0x7f] = FP8[0xff] = NAN;
    cpu_set_t cs;
    sched_getaffinity(0, sizeof cs, &cs);
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &cs)) cpus.push_back(c);
    if (cpus.empty()) return -1;
    P.nboard = std::min(njobs, CX_BOARDS);
    for (int b = 0; b < P.nboard; b++) P.boards[b] = jobs[b], P.seen_b[b] = jobs[b]->seq;
    P.job = jobs[0], P.ram = ram, P.estride = estride, P.nw = std::min<int>(workers, (int)cpus.size());
    P.x.assign((long)CX_MAX * D, 0), P.g.assign((long)CX_MAX * I, 0.f), P.u.assign((long)CX_MAX * I, 0.f), P.a.assign((long)CX_MAX * I, 0);
    {
        static const float v[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        alignas(64) uint16_t t[32] = {};
        for (int c = 0; c < 32; c++) t[c] = f2bf(v[c & 15]);
        LUTW = _mm512_load_si512(t);
    }
    // the last CPUs of the set; the calling (main, CUDA host) thread on the first one, the CPUs between for the driver's threads
    // (unpinned, the main thread shared a CPU with a spinning worker: the GPU sat 6.5 ms a step waiting for the next launch)
    if ((int)cpus.size() > P.nw + 1) P.spare = cpus[1];
    if ((int)cpus.size() > P.nw) {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpus[0], &one);
        sched_setaffinity(0, sizeof one, &one);
    }
    for (int w = 0; w < P.nw; w++) P.th.emplace_back(worker, w, cpus[cpus.size() - P.nw + w]);
    atexit(cx_stop);   // before the thread objects are destroyed
    return 0;
}
//Func : cx_spare_cpu
//  in: none
// out: a CPU of the set the workers and the calling thread left (-1: none)
int cx_spare_cpu() { return P.spare; }
//Func : cx_stop
//  in: none
// out: none (workers joined)
void cx_stop()
{
    if (P.th.empty()) return;
    P.stop = true;
    for (auto & t : P.th) t.join();
    fprintf(stderr, "CPU experts: %ld jobs, %.2f pairs a job, %.0f us a job (longest %.0f us), %.0f us a pair\n", P.jobs, P.pairs / (double)std::max(1L, P.jobs),
            P.busy * 1e6 / std::max(1L, P.jobs), P.longest * 1e6, P.busy * 1e6 / std::max(1L, P.pairs));
    fprintf(stderr, "CPU experts, us a job: grouping %.1f, input %.1f, up %.1f, act %.1f, down %.1f\n", P.st[0] * 1e6 / std::max(1L, P.jobs),
            P.st[1] * 1e6 / std::max(1L, P.jobs), P.st[2] * 1e6 / std::max(1L, P.jobs), P.st[3] * 1e6 / std::max(1L, P.jobs), P.st[4] * 1e6 / std::max(1L, P.jobs));
    P.th.clear();
}
#else   // aarch64 (Jetson AGX Thor): no CPU expert workers; --expert-store-cpu is refused

#include "engine/deepseek41/qml_deepseek41_cpu.h"
//Func : cx_start / cx_spare_cpu / cx_stop
//  in: as above
// out: -1 (not on this CPU) / -1 / none
int cx_start(cx_job_t * const *, int, const uint8_t *, long, int) { return -1; }
int cx_spare_cpu() { return -1; }
void cx_stop() {}
#endif
