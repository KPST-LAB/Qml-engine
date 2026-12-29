// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/runtime/qml_draft_lookup.h — proposals copied from the conversation (qml_serve --draft-lookup)
//
// An answer that repeats text of its conversation (a file with one name changed, a corrected letter) draws tokens that
// stand there in the same order. Where the last k_match tokens stood before, the tokens that followed them are proposed for
// the next step; the model checks them as rows of one decode step (qml_exec.cpp draft_step), so the answer is the one
// without proposals. The width follows the results: all kept, about twice as many the next time; some dropped, back to
// k_width; none kept, k_wait steps without proposals.
//
// With --mtp-tokens 1 the model's MTP layer proposes one token a step where nothing is repeated.
//
// The rows of proposals make a step longer. A request's account holds what they brought it: the time its other steps take
// for as many tokens (lookup_times_t and per(), both measured), less the time of its steps with proposals. Below minus
// 1 / k_loss of its decode time it goes on without proposals until the account allows one again, so text that only looks
// alike costs a request about that share at most.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct draft_lookup_t
{
    static constexpr uint32_t k_match = 4;    // tokens that must be equal before a copy starts
    static constexpr uint32_t k_width = 3;    // proposals at first
    static constexpr uint32_t k_wait = 4;     // steps without proposals after a step that kept none

    std::vector<int32_t>  tok;                // the conversation's tokens, the answer's as they are drawn
    std::vector<uint32_t> at;                 // hash of k_match tokens -> the place after them, the latest one (0: none)
    size_t                n_log = 0, n_gen = 0;   // rows of the token log and of the answer in tok
    uint32_t              width = k_width, wait = 0;
    static constexpr double k_loss = 100.0;   // 1 / the share of the decode time that proposals may lose
    double                saved_us = 0.0, decode_us = 0.0;   // the account, the steps' time without proposals
    uint64_t              n_other = 0, tok_other = 0;        // steps without the conversation's proposals, their tokens

    //------------------------------------------------------------
    //Func : draft_lookup_t::per
    // out: tokens of a step without the conversation's proposals (1; with an MTP layer 1 .. 2)
    //------------------------------------------------------------
    double per() const
    {
        return n_other ? static_cast<double>(tok_other) / static_cast<double>(n_other) : 1.0;
    }

    //------------------------------------------------------------
    //Func : draft_lookup_t::slot_of
    //  in: end — a place in tok (>= k_match)
    // out: the entry of the k_match tokens before it
    //------------------------------------------------------------
    size_t slot_of(size_t end) const
    {
        uint64_t h = 0;
        for (size_t i = end - k_match; i < end; i++)
            h = (h ^ static_cast<uint32_t>(tok[i])) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
        return static_cast<size_t>(h) & (at.size() - 1);
    }

    //------------------------------------------------------------
    //Func : draft_lookup_t::clear
    //  in: n — tokens expected
    // out: none (empty, room for them; the width starts again)
    //------------------------------------------------------------
    void clear(size_t n)
    {
        tok.clear(), tok.reserve(n + 1024);
        size_t c = 4096;
        while (c < 2 * n)
            c *= 2;
        at.assign(c, 0);
        n_log = n_gen = 0, width = k_width, wait = 0;
    }

    //------------------------------------------------------------
    //Func : draft_lookup_t::add
    //  in: t — the next token (the tokens before it now have one after them: they can be found)
    // out: none
    //------------------------------------------------------------
    void add(int32_t t)
    {
        if (tok.size() >= at.size())
        {
            at.assign(at.size() * 2, 0);
            for (size_t e = k_match; e < tok.size(); e++)
                at[slot_of(e)] = static_cast<uint32_t>(e);
        }
        if (tok.size() >= k_match)
            at[slot_of(tok.size())] = static_cast<uint32_t>(tok.size());
        tok.push_back(t);
    }

    //------------------------------------------------------------
    //Func : draft_lookup_t::find
    //  in: out (out) — [n] the proposals after the last token, -1 past them; n; last(t) — a token no proposal goes to or past
    // out: proposals given
    //------------------------------------------------------------
    template <class F> uint32_t find(int32_t * out, uint32_t n, F last)
    {
        std::fill(out, out + n, -1);
        if (wait)
            return wait--, 0;
        if (saved_us + decode_us / k_loss < 0.0)
            return 0;
        const size_t T = tok.size();
        const size_t p = T >= k_match ? at[slot_of(T)] : 0;
        if (!p || !std::equal(tok.end() - k_match, tok.end(), tok.begin() + static_cast<std::ptrdiff_t>(p - k_match)))
            return 0;
        uint32_t k = 0;
        for (; k < std::min(n, width) && p + k < T && !last(tok[p + k]); k++)
            out[k] = tok[p + k];
        return k;
    }

    //------------------------------------------------------------
    //Func : draft_lookup_t::result
    //  in: checked, kept — a step's proposals and those kept; n — proposals of a step at most
    // out: none (the next width)
    //------------------------------------------------------------
    void result(uint32_t checked, uint32_t kept, uint32_t n)
    {
        if (!checked)
            return;
        width = kept == checked ? std::min(n, std::max(width, 2 * checked + 1)) : k_width;
        wait = kept ? 0 : k_wait;
    }
};

//------------------------------------------------------------
//Type : lookup_times_t — the time of a decode step without proposals, by its sequences (the smallest of the first k_first
//steps, whose graphs may still be made, then a moving average)
//------------------------------------------------------------
struct lookup_times_t
{
    static constexpr uint32_t k_seqs = 16, k_first = 8;
    double   us[k_seqs + 1] = {};
    uint32_t n[k_seqs + 1] = {};

    //------------------------------------------------------------
    //Func : lookup_times_t::of
    //  in: S — sequences
    // out: the time (us), 0: not measured yet
    //------------------------------------------------------------
    double of(size_t S) const
    {
        return S <= k_seqs ? us[S] : 0.0;
    }

    //------------------------------------------------------------
    //Func : lookup_times_t::add
    //  in: S — sequences of a step without proposals; t — its time (us)
    // out: none
    //------------------------------------------------------------
    void add(size_t S, double t)
    {
        if (S > k_seqs)
            return;
        us[S] = !n[S] ? t : n[S] < k_first ? std::min(us[S], t) : us[S] + (t - us[S]) / 8.0;
        n[S]++;
    }
};
