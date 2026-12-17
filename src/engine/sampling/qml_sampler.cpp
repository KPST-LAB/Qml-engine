// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/sampling/qml_sampler.cpp — host token sampler (see qml_sampler.h)

#include "engine/sampling/qml_sampler.h"
#include "engine/sampling/qml_grammar.h"
#include "common/cpu/qml_cpu_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

//------------------------------------------------------------
//Type : qml_sampler — sampler state
//------------------------------------------------------------
struct qml_sampler
{
    qml_sampling_params_t p;
    uint32_t              n_vocab = 0;
    uint64_t              rng[4] = { 0, 0, 0, 0 };
    int32_t               recent[QML_SAMPLER_PENALTY_LAST];
    uint32_t              n_recent = 0;     // total accepted (ring index = n_recent % LAST)
    std::vector<int32_t>  idx;              // candidate ids
    std::vector<float>    prob;             // candidate probabilities (same order as idx)
    std::vector<int32_t>  idx2;             // top-p: candidates of the bucket where the mass crosses top_p
    std::vector<float>    full;             // e^((logit - max) / T) of every token
    qml_grammar_state_t * gr = nullptr;     // constrained decoding (NULL = none)
    const std::vector<std::string> * pieces = nullptr;
    std::vector<int32_t>  eog;
};

namespace
{
//------------------------------------------------------------
//Func : splitmix64
//  in: x (in/out) — state
// out: next value
//------------------------------------------------------------
uint64_t splitmix64(uint64_t & x)
{
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

//------------------------------------------------------------
//Func : rotl
//  in: x — value; k — bits
// out: x rotated left by k
//------------------------------------------------------------
inline uint64_t rotl(uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

//------------------------------------------------------------
//Func : xoshiro_next
//xoshiro256** step
//  in: s — state
// out: 64 random bits
//------------------------------------------------------------
uint64_t xoshiro_next(uint64_t * s)
{
    const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
}

//------------------------------------------------------------
//Func : argmax
//  in: v, n — values
// out: index of the largest (first on ties)
//------------------------------------------------------------
inline int32_t argmax(const float * v, uint32_t n)
{
    return qml_argmax_f32(v, n);
}
} // namespace

//------------------------------------------------------------
//Func : qml_argmax_f32_scalar
//  in: v, n — values
// out: index of the largest (first on ties)
//------------------------------------------------------------
int32_t qml_argmax_f32_scalar(const float * v, uint32_t n)
{
    return qml_cpu_argmax_scalar(v, n);
}

//------------------------------------------------------------
//Func : qml_argmax_f32
//through the CPU tier table (common/cpu: AVX2 / AVX-512 when the CPU has them)
//  in: v, n — values (finite)
// out: index of the largest (first on ties)
//------------------------------------------------------------
int32_t qml_argmax_f32(const float * v, uint32_t n)
{
    return qml_cpu_ops()->argmax_f32(v, n);
}

//------------------------------------------------------------
//Func : qml_sampler_create
//  in: p — sampling parameters (copied)
//  in: n_vocab — logits per step
//  in: out (out) — sampler
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_sampler_create(const qml_sampling_params_t * p, uint32_t n_vocab, qml_sampler_t ** out)
{
    *out = nullptr;
    if (!p || !n_vocab || p->top_p < 0.0f || p->min_p < 0.0f || p->repeat_penalty < 0.0f)
        return QML_ERR_INVALID_ARG;
    qml_sampler * s = new (std::nothrow) qml_sampler;
    if (!s)
        return QML_ERR_NO_MEMORY;
    s->p = *p;
    s->n_vocab = n_vocab;
    uint64_t x = p->seed;
    for (int i = 0; i < 4; i++)
        s->rng[i] = splitmix64(x);
    *out = s;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sampler_destroy
//  in: s — sampler (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_sampler_destroy(qml_sampler_t * s)
{
    delete s;
}

//------------------------------------------------------------
//Func : qml_sampler_accept
//records a token of the context for the repeat penalty
//  in: s — sampler; token — id
// out: none
//------------------------------------------------------------
void qml_sampler_accept(qml_sampler_t * s, int32_t token)
{
    s->recent[s->n_recent % QML_SAMPLER_PENALTY_LAST] = token;
    s->n_recent++;
}

namespace
{
//------------------------------------------------------------
//Func : top_p_keep
//top-p over unsorted candidates: the smallest set of the highest logits whose mass reaches top_p,
//found without sorting: probabilities go to buckets of (lmax - logit) / T (2,048 buckets over 0 ..
//32, the rest in the last), the bucket where the running mass crosses top_p is sorted alone. The
//kept candidates are moved to the front of idx / prob (the set equals a full sort's prefix)
//  in: s — sampler (idx / prob: candidates and probabilities, s->full: every token's); logits;
//  in: lmax; inv_t; sum — mass of the candidates
// out: number kept
//------------------------------------------------------------
size_t top_p_keep(qml_sampler_t * s, const float * logits, float lmax, float inv_t, double sum)
{
    constexpr int NB = 2048;
    constexpr float XMAX = 32.0f;
    const size_t k = s->idx.size();
    auto bucket = [&](int32_t id) {
        const float x = (lmax - logits[id]) * inv_t * (NB / XMAX);
        return x >= QML_CAST(float, NB - 1) ? NB - 1 : QML_CAST(int, x);
    };
    double mass[NB] = {};
    for (size_t i = 0; i < k; i++)
        mass[bucket(s->idx[i])] += QML_CAST(double, s->prob[i]);
    const double want = QML_CAST(double, s->p.top_p) * sum;
    double c = 0.0;
    int b = 0;
    for (; b < NB - 1 && c + mass[b] < want; b++)
        c += mass[b];
    // buckets before b are kept whole; bucket b is sorted and cut where the mass reaches top_p
    s->idx2.clear();
    size_t n_whole = 0, n_edge = 0;
    for (size_t i = 0; i < k; i++)
    {
        const int bi = bucket(s->idx[i]);
        if (bi < b)
        {
            s->idx[n_whole] = s->idx[i];
            s->prob[n_whole++] = s->prob[i];
        }
        else if (bi == b)
            s->idx2.push_back(s->idx[i]);
    }
    // collected in vocabulary order: already sorted when the bucket holds one logit value (flat logits)
    const bool one_value = std::all_of(s->idx2.begin(), s->idx2.end(), [&](int32_t x) { return QML_FLOAT_EQ(logits[x], logits[s->idx2[0]]); });
    if (!one_value)
        std::sort(s->idx2.begin(), s->idx2.end(),
                  [&](int32_t x, int32_t y) { return logits[x] > logits[y] || (QML_FLOAT_EQ(logits[x], logits[y]) && x < y); });
    for (int32_t id : s->idx2)
    {
        const float pr = s->full[QML_CAST(size_t, id)];
        s->idx[n_whole + n_edge] = id;
        s->prob[n_whole + n_edge++] = pr;
        c += QML_CAST(double, pr);
        if (c >= want)
            break;
    }
    return n_whole + n_edge;
}

//------------------------------------------------------------
//Func : choose
//draw after the penalties: temperature, top-k, softmax, top-p, min-p. The numerators of every token
//come from one CPU-tier kernel (AVX2 / AVX-512); no full sort of the vocabulary (a 150k-entry
//sort per token cost ~17 ms): top-k is a partial sort, top-p a bucket pass, and without a cut the
//draw runs over the vocabulary in order
//  in: s — sampler; logits — n_vocab floats (masked entries -INFINITY)
// out: token id
//------------------------------------------------------------
int32_t choose(qml_sampler_t * s, float * logits)
{
    const qml_sampling_params_t & p = s->p;
    const uint32_t nv = s->n_vocab;
    if (p.temperature <= 0.0f)
        return argmax(logits, nv);
    const float lmax = logits[argmax(logits, nv)];
    const float inv_t = 1.0f / p.temperature;
    s->full.resize(nv);
    const double all = qml_cpu_ops()->exp_sum_f32(logits, nv, lmax, inv_t, s->full.data());
    const bool cut_m = p.min_p > 0.0f && p.min_p < 1.0f;
    const bool cut_p = p.top_p > 0.0f && p.top_p < 1.0f;
    if (!cut_m && p.top_k <= 0 && !cut_p)
    {
        // no cut: draw over the vocabulary in order
        double u = QML_CAST(double, xoshiro_next(s->rng) >> 11) * (1.0 / 9007199254740992.0) * all;
        int32_t last = 0;
        for (uint32_t i = 0; i < nv; i++)
            if (s->full[i] > 0.0f)
            {
                last = QML_CAST(int32_t, i);
                u -= QML_CAST(double, s->full[i]);
                if (u < 0.0)
                    return last;
            }
        return last;
    }
    // candidates: top-k (k <= 0 = all), but at most those above the min-p bound of the max logit
    const float lmin = cut_m ? lmax + logf(p.min_p) * p.temperature : -INFINITY;
    s->idx.clear();
    for (uint32_t i = 0; i < nv; i++)
        if (logits[i] >= lmin)
            s->idx.push_back(QML_CAST(int32_t, i));
    size_t k = s->idx.size();
    const bool cut_k = p.top_k > 0 && QML_CAST(size_t, p.top_k) < k;
    if (cut_k)
    {
        k = QML_CAST(size_t, p.top_k);
        std::partial_sort(s->idx.begin(), s->idx.begin() + QML_CAST(ptrdiff_t, k), s->idx.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b] || (QML_FLOAT_EQ(logits[a], logits[b]) && a < b); });
        s->idx.resize(k);
    }
    s->prob.resize(k);
    double sum = 0.0;
    for (size_t i = 0; i < k; i++)
    {
        s->prob[i] = s->full[QML_CAST(size_t, s->idx[i])];
        sum += QML_CAST(double, s->prob[i]);
    }
    // top-p: smallest set of the highest logits whose mass reaches top_p
    size_t keep = k;
    if (cut_p && cut_k)
    {
        double c = 0.0;                                         // already sorted
        for (size_t i = 0; i < k; i++)
        {
            c += QML_CAST(double, s->prob[i]);
            if (c >= QML_CAST(double, p.top_p) * sum)
            {
                keep = i + 1;
                break;
            }
        }
    }
    else if (cut_p)
        keep = std::max<size_t>(1, top_p_keep(s, logits, lmax, inv_t, sum));
    double mass = 0.0;
    for (size_t i = 0; i < keep; i++)
        mass += QML_CAST(double, s->prob[i]);
    // draw: 53-bit uniform in [0, mass)
    double u = QML_CAST(double, xoshiro_next(s->rng) >> 11) * (1.0 / 9007199254740992.0) * mass;
    for (size_t i = 0; i < keep; i++)
    {
        u -= QML_CAST(double, s->prob[i]);
        if (u < 0.0)
            return s->idx[i];
    }
    return s->idx[keep - 1];
}

//------------------------------------------------------------
//Func : grammar_ok
//  in: s — sampler with a grammar; tok — drawn token
// out: true when the grammar accepts it (end of generation: when the grammar can end)
//------------------------------------------------------------
bool grammar_ok(qml_sampler_t * s, int32_t tok)
{
    if (std::find(s->eog.begin(), s->eog.end(), tok) != s->eog.end())
        return qml_grammar_can_end(s->gr) != 0;
    const std::string & t = (*s->pieces)[QML_CAST(size_t, tok)];
    return !t.empty() && qml_grammar_accepts(s->gr, t.data(), t.size());
}

} // namespace

//------------------------------------------------------------
//Func : qml_sampler_sample
//draws the next token (logits are modified in place by the penalty)
//  in: s — sampler
//  in: logits — n_vocab floats of the last position
// out: token id
//------------------------------------------------------------
int32_t qml_sampler_sample(qml_sampler_t * s, float * logits)
{
    const qml_sampling_params_t & p = s->p;
    const uint32_t nv = s->n_vocab;
    // penalties over the last tokens, each distinct token once (llama.cpp llama_sampler_penalties):
    // repeat divides a positive logit (multiplies a negative one), then
    // logit -= count * frequency_penalty + presence_penalty
    const bool rep = p.repeat_penalty > 0.0f && QML_FLOAT_NOT_EQ(p.repeat_penalty, 1.0f);
    if (rep || QML_FLOAT_NOT_EQ(p.frequency_penalty, 0.0f) || QML_FLOAT_NOT_EQ(p.presence_penalty, 0.0f))
    {
        const uint32_t n = std::min<uint32_t>(s->n_recent, QML_SAMPLER_PENALTY_LAST);
        int32_t seen[QML_SAMPLER_PENALTY_LAST];
        uint32_t count[QML_SAMPLER_PENALTY_LAST];
        uint32_t n_seen = 0;
        for (uint32_t i = 0; i < n; i++)
        {
            int32_t t = s->recent[i];
            if (t < 0 || QML_CAST(uint32_t, t) >= nv)
                continue;
            int32_t * f = std::find(seen, seen + n_seen, t);
            if (f != seen + n_seen)
            {
                count[f - seen]++;
                continue;
            }
            seen[n_seen] = t;
            count[n_seen++] = 1;
        }
        for (uint32_t i = 0; i < n_seen; i++)
        {
            float & l = logits[seen[i]];
            if (rep)
                l = l > 0.0f ? l / p.repeat_penalty : l * p.repeat_penalty;
            l -= QML_CAST(float, count[i]) * p.frequency_penalty + p.presence_penalty;
        }
    }
    if (!s->gr)
        return choose(s, logits);
    // constrained decoding. The grammar's time budget spent: the answer ends here, whatever the request asked (ignore_eos
    // as well: the grammar reads nothing more, so the tokens after it would not be checked)
    if ((qml_grammar_must_end(s->gr) || qml_grammar_over_budget(s->gr)) && !s->eog.empty())
        return s->eog[0];
    int32_t tok = choose(s, logits);
    if (!grammar_ok(s, tok))
    {
        std::vector<const std::string *> cand(nv, nullptr);
        for (uint32_t i = 0; i < nv; i++)
            if (std::find(s->eog.begin(), s->eog.end(), QML_CAST(int32_t, i)) == s->eog.end())
                cand[i] = &(*s->pieces)[i];
        std::vector<uint8_t> rej;
        qml_grammar_filter(s->gr, cand, rej);
        const bool can_end = qml_grammar_can_end(s->gr) != 0;
        bool any = false;
        for (uint32_t i = 0; i < nv; i++)
        {
            const bool is_eog = !cand[i];
            if (is_eog ? !can_end : rej[i] != 0)
                logits[i] = -INFINITY;
            else
                any = true;
        }
        if (!any)
            return s->eog.empty() ? tok : s->eog[0];        // nothing can follow: end here
        tok = choose(s, logits);
    }
    if (std::find(s->eog.begin(), s->eog.end(), tok) == s->eog.end())
    {
        const std::string & t = (*s->pieces)[QML_CAST(size_t, tok)];
        qml_grammar_advance(s->gr, t.data(), t.size());
    }
    return tok;
}

//------------------------------------------------------------
//Func : qml_sampler_set_grammar
//  in: s; g; pieces; eog, n_eog
// out: none
//------------------------------------------------------------
void qml_sampler_set_grammar(qml_sampler_t * s, qml_grammar_state_t * g, const std::vector<std::string> * pieces,
                             const int32_t * eog, uint32_t n_eog)
{
    s->gr = g;
    s->pieces = pieces;
    s->eog.assign(eog, eog + n_eog);
}
