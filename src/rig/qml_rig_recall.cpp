// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_rig_recall.cpp — one turn of RIG (see qml_rig_recall.h). Moved from engine/runtime/qml_engine.cpp
// prepare_fn and qml_engine_rig.inc without a change of behaviour.

#include "rig/qml_rig_recall.h"
#include "common/qml_common.h"
#include "common/qml_unicode.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
const uint32_t k_recall_budget = 1024;      // tokens of recalled turns per turn by default (qml-router recall budget)
const uint32_t k_recall_reserve = 1024;     // tokens of the window kept free of recalled turns besides the answer's quarter
                                             // (system prefix, the turn's template)
const int      k_recall_rows_max = 128;     // qml_request_t recall_range: exchanges looked up (its budget decides how many go in)

//------------------------------------------------------------
//Func : pairs_of
//  in: t — text (UTF-8)
// out: the distinct pairs of consecutive letters / digits (white space and punctuation split them)
//------------------------------------------------------------
std::vector<std::string> pairs_of(const std::string & t)
{
    std::vector<std::string> cps, out;
    for (size_t i = 0; i < t.size();)
    {
        const unsigned char c = QML_CAST(unsigned char, t[i]);
        const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        const bool word = c >= 0x80 || isalnum(c);
        cps.push_back(word ? t.substr(i, n) : std::string());
        i += n;
    }
    for (size_t i = 0; i + 1 < cps.size(); i++)
        if (!cps[i].empty() && !cps[i + 1].empty())
        {
            std::string p = cps[i] + cps[i + 1];
            for (char & ch : p)
                ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
            if (std::find(out.begin(), out.end(), p) == out.end())
                out.push_back(p);
        }
    return out;
}

//------------------------------------------------------------
//Func : part_of
//the part of a long text that shares the most letter pairs with the question, cut at UTF-8 boundaries (line starts
//preferred), at most max_tok tokens (--rig-long-turn part)
//  in: t — text; q — question; max_tok — tokens; n_tok — token count of a text
// out: the part ("" when max_tok is too small)
//------------------------------------------------------------
template <typename F>
std::string part_of(const std::string & t, const std::string & q, int64_t max_tok, F n_tok)
{
    const int64_t all = n_tok(t);
    if (all <= max_tok)
        return t;
    if (max_tok < 16)
        return std::string();
    size_t win = QML_CAST(size_t, QML_CAST(double, t.size()) * QML_CAST(double, max_tok) / QML_CAST(double, all) * 0.95);
    win = std::max<size_t>(win, 16);
    const std::vector<std::string> qp = pairs_of(q);
    std::string low = t;
    for (char & ch : low)
        ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
    auto at_char = [&](size_t p) {
        while (p < t.size() && (QML_CAST(unsigned char, t[p]) & 0xC0) == 0x80)
            p++;
        return p;
    };
    std::vector<size_t> starts { 0 };
    for (size_t p = 0; p < t.size(); p = at_char(p + std::max<size_t>(1, win / 4)))
        starts.push_back(p);
    for (size_t p = t.find('\n'); p != std::string::npos && p + 1 < t.size(); p = t.find('\n', p + 1))
        starts.push_back(p + 1);
    size_t best = 0;
    int best_score = -1;
    std::sort(starts.begin(), starts.end());
    for (size_t s : starts)
    {
        const size_t e = std::min(t.size(), s + win);
        int score = 0;
        for (const std::string & p : qp)
        {
            const size_t f = low.find(p, s);
            score += f != std::string::npos && f + p.size() <= e;
        }
        if (score > best_score)
        {
            best_score = score;
            best = s;
        }
    }
    size_t end = std::min(t.size(), best + win);
    while (end > best && end < t.size() && (QML_CAST(unsigned char, t[end]) & 0xC0) == 0x80)
        end--;
    std::string part = t.substr(best, end - best);
    while (!part.empty() && n_tok(part) > max_tok)
    {
        size_t cut = part.size() * 9 / 10;
        while (cut > 0 && (QML_CAST(unsigned char, part[cut]) & 0xC0) == 0x80)
            cut--;
        part.resize(cut);
    }
    return part;
}

//------------------------------------------------------------
//Func : now_us
// out: monotonic microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : recall_head
//the head of a memory row's user text (160 bytes) looked for in the slot's recalled keys
//  in: u — user text
// out: head
//------------------------------------------------------------
std::string recall_head(const std::string & u)
{
    size_t a = 0;
    while (a < u.size() && isspace(QML_CAST(unsigned char, u[a])))
        a++;
    return qml_utf8_cut(u.substr(a), 160);
}

//------------------------------------------------------------
//Func : recall_rows
//the RIG rows of this session's exchanges that ended within the request's time range (qml_request_t recall_range), oldest
//first
//  in: in — store, session and range
// out: the rows as RIG hits (score 0), at most k_recall_rows_max
//------------------------------------------------------------
std::vector<qml_rig_hit_t> recall_rows(const qml_rig_recall_in_t * in)
{
    std::vector<qml_rig_hit_t> out;
    int64_t ids[k_recall_rows_max], turns[k_recall_rows_max], created[k_recall_rows_max];
    int n = 0;
    if (!in->store->ops->rig_time_rows ||
        in->store->ops->rig_time_rows(in->store, in->id->hash, in->from_us, in->to_us, k_recall_rows_max, ids, turns, created, &n) != QML_OK)
        return out;
    for (int k = 0; k < n; k++)
    {
        qml_rig_hit_t h;
        memset(&h, 0, sizeof h);
        h.mem_id = ids[k], h.owner_hash = in->id->hash, h.created_us = created[k], h.turn_no = turns[k];
        out.push_back(h);
    }
    return out;
}

//------------------------------------------------------------
//Func : rig_decide
//RIG decision selection: the decision model reads the question and the filtered
//rows (one or more) and picks one, which alone goes in, or "none", and then no row goes in (the look-alike exchanges of
//an ongoing job, 85 % of its calls in the robot operation). A pick below decide_min puts in no row either: the
//filtered rows it was unsure about were the step reports' remaining injections. A failure leaves the filtered
//rows
//  in: in; rq — the memory question; hits, n (in/out) — the filtered rows
// out: none
//------------------------------------------------------------
void rig_decide(const qml_rig_recall_in_t * in, const std::string & rq, std::vector<qml_rig_hit_t> & hits, int & n)
{
    if (n < 1)
        return;
    const uint32_t K = std::min<uint32_t>(QML_CAST(uint32_t, n), in->decide_k ? std::min<uint32_t>(in->decide_k, 10) : 10);
    const float pmin = in->decide_min > 0.f ? in->decide_min : 0.5f;
    std::vector<std::string> texts;
    std::vector<int> at;                                       // index in hits of each candidate read
    for (int k = 0; k < n && texts.size() < K; k++)
    {
        uint64_t oh = 0;
        int64_t tn = 0, cu = 0;
        char * t = nullptr;
        if (in->store->ops->rig_row(in->store, hits[QML_CAST(size_t, k)].mem_id, &oh, &tn, &cu, &t) != QML_OK || !t)
        {
            free(t);
            continue;
        }
        texts.emplace_back(t);
        free(t);
        at.push_back(k);
    }
    if (texts.empty())
        return;
    std::vector<const char *> tp;
    for (const auto & t : texts)
        tp.push_back(t.c_str());
    std::vector<float> probs(texts.size() + 1);
    int choice = -1;
    float ms = 0.f;
    const qml_status_t r = qml_decide_pick(in->decide, rq.c_str(), tp.data(), QML_CAST(uint32_t, texts.size()), probs.data(), &choice, &ms);
    if (r != QML_OK)
    {
        qml_log(QML_LOG_WARN, "engine", "RIG decide %s: failed (%s), filtered rows kept", in->id->session_id, qml_last_error_detail());
        return;
    }
    const bool none = choice == QML_CAST(int, texts.size()), use = probs[QML_CAST(size_t, choice)] >= pmin;
    qml_log(QML_LOG_INFO, "engine", "RIG decide %s: %s%s p %.3f of %zu filtered rows, %.1f ms%s", in->id->session_id, none ? "none" : "row ",
            none ? "" : std::to_string(choice + 1).c_str(), QML_CAST(double, probs[QML_CAST(size_t, choice)]), texts.size(), QML_CAST(double, ms),
            !use ? " (below min: no row)" : none ? " (no row)" : "");
    if (!use || none)
    {
        n = 0;
        return;
    }
    hits[0] = hits[QML_CAST(size_t, at[QML_CAST(size_t, choice)])];
    n = 1;
}

//------------------------------------------------------------
//Func : text_dup
//  in: s — text
// out: malloc copy, NULL when out of memory
//------------------------------------------------------------
char * text_dup(const std::string & s)
{
    char * p = QML_PTR_CAST(char *, malloc(s.size() + 1));
    if (p)
        memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

//------------------------------------------------------------
//Func : fill_out
//copies the result into the C arrays of out
//  in: block, ids, turns — the result; out (out)
// out: QML_OK, QML_ERR_NO_MEMORY (out partly filled: qml_rig_recall_release frees it)
//------------------------------------------------------------
qml_status_t fill_out(const std::string & block, const std::vector<int64_t> & ids,
                      const std::vector<std::pair<std::string, std::string>> & turns, qml_rig_recall_out_t * out)
{
    const qml_status_t nomem = QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NO_MEMORY);
    if (!block.empty() && !(out->block = text_dup(block)))
        return nomem;
    if (!ids.empty())
    {
        if (!(out->ids = QML_PTR_CAST(int64_t *, malloc(ids.size() * sizeof(int64_t)))))
            return nomem;
        memcpy(out->ids, ids.data(), ids.size() * sizeof(int64_t));
        out->n_ids = QML_CAST(uint32_t, ids.size());
    }
    if (!turns.empty())
    {
        if (!(out->turns = QML_PTR_CAST(qml_rig_turn_t *, calloc(turns.size(), sizeof(qml_rig_turn_t)))))
            return nomem;
        for (const auto & t : turns)
        {
            qml_rig_turn_t & d = out->turns[out->n_turns++];
            if (!(d.user = text_dup(t.first)) || !(d.assistant = text_dup(t.second)))
                return nomem;
        }
    }
    return QML_OK;
}
//------------------------------------------------------------
//Func : recall_run
//the turn's RIG (qml_rig_recall) in C++ containers
//  in: in; out (out) — flags, counts, stage times; block, ids, turns (out) — the result
// out: none
//------------------------------------------------------------
void recall_run(const qml_rig_recall_in_t * in, qml_rig_recall_out_t * out, std::string & block_out, std::vector<int64_t> & ids_out,
                std::vector<std::pair<std::string, std::string>> & turns_out)
{
    // time range recall: the exchanges of the caller's range, in turn mode only (a records
    // block would carry them as text with marks)
    std::vector<qml_rig_hit_t> forced;
    if (in->range)
        forced = recall_rows(in);
    const bool rig_on = in->search;
    if (!rig_on && forced.empty())
        return;
    out->ran = 1;
    // RIG: the user's earlier turns for this question (other sessions, archived turns of this one)
    const int64_t t1 = now_us();
    const int64_t live = in->live;
    const qml_identity_t * id = in->id;
    std::vector<qml_rig_hit_t> hits(in->params.top_k);
    int n = 0;
    qml_rig_params_t rp = in->params;
    const std::string rq = in->question ? in->question : "";   // the memory question
    const std::string user_text = in->user_text ? in->user_text : "";
    const std::vector<int64_t> skip_mem(in->skip_mem, in->skip_mem + (in->skip_mem ? in->n_skip_mem : 0));
    std::vector<std::string> skip_text;
    for (uint32_t k = 0; in->skip_text && k < in->n_skip_text; k++)
        skip_text.emplace_back(in->skip_text[k] ? in->skip_text[k] : "");
    rp.question = rq.c_str();
    // TAWT logic (turn mode): rows in this session's context are no candidates (qml_rig_select leaves them out before
    // ranking, the identifier rule and the threshold); ranked in, the earlier questions of the same form took every
    // place and raised the gate, and nothing was left to inject (web UI memstress run 4, H200: injected for 22 of
    // the first 50 questions, 0 of the last 50; 41 / 300)
    rp.skip_live = in->keep_blocks ? 0 : 1;
    rp.english = QML_CAST(uint8_t, qml_rig_english(user_text.c_str()));
    out->english = rp.english != 0 ? 1 : 0;
    // rows injected into this session lately are left out, except the best match of this question: a row that
    // went in with an unrelated turn is not used by the model a few turns later (a code asked after
    // filler questions whose blocks carried it was answered "I do not know")
    rp.top_k = in->params.top_k + QML_CAST(uint32_t, skip_mem.size());
    hits.resize(std::max({ rp.top_k, rp.segments, rp.entities }));
    const int64_t t_sel = now_us();
    const bool sel_ok = rig_on && qml_rig_select(in->store, in->emb, in->cache, id, rq.c_str(), live, nullptr, 0, &rp, hits.data(), &n) == QML_OK;
    const int64_t t_sel_end = now_us();
    if (sel_ok && n > 0)
    {
        // the exception is the best row. It used to be the best row with an answer, because the same question asked
        // before (its row the user's text alone, commit_turn) ranked first and pushed the fact out (test_forget_blocks:
        // "내 차 번호를 다시 알려 줘" got only "내 차 번호가 뭐였지?"); qml_rig_select leaves such rows out now, and a
        // fact told while records stood in front is the user's text alone as well: taken as "no answer", it was
        // skipped after an earlier turn had it injected, and a filler row went in instead (memcont_split years data,
        // Llama-3.3-70B: 36-token blocks, another company's name answered)
        const int best = in->keep_blocks ? 0 : -1;           // turn mode: a row still in the context is never put in again
        int kept = 0;
        const int cap = hits[0].score < 0.0f ? n : QML_CAST(int, in->params.top_k);   // a segment (score -1): all its rows
        for (int k = 0; k < n && kept < cap; k++)
            if (k == best || hits[QML_CAST(size_t, k)].score < 0.0f ||           // a segment's rows go in whole (two recalls got part)
                std::find(skip_mem.begin(), skip_mem.end(), hits[QML_CAST(size_t, k)].mem_id) == skip_mem.end())
                hits[QML_CAST(size_t, kept++)] = hits[QML_CAST(size_t, k)];
        n = kept;
        rp.top_k = in->params.top_k;
    }
    // the fact asked about in the context (--rig-live-fact): the identifier rule found it, the only row, in the context
    const bool live_fact = rp.live_fact && n == 1 && hits[0].owner_hash == id->hash && hits[0].turn_no >= live;
    if (rig_on && in->decide && !in->keep_blocks && !(n > 0 && hits[0].score < 0.0f) && !live_fact)   // not a segment's rows
        rig_decide(in, rq, hits, n);
    // time range recall first (the window's room is taken in this order), a row RIG found as well only once
    const int n_forced = QML_CAST(int, forced.size());
    if (n_forced)
    {
        std::vector<qml_rig_hit_t> all(forced);
        for (int k = 0; k < n; k++)
            if (std::none_of(forced.begin(), forced.end(), [&](const qml_rig_hit_t & f) { return f.mem_id == hits[QML_CAST(size_t, k)].mem_id; }))
                all.push_back(hits[QML_CAST(size_t, k)]);
        hits.swap(all);
        n = QML_CAST(int, hits.size());
    }
    if (n > 0 && !in->keep_blocks)
    {
        // TAWT logic, as the qml-router 20,000-turn run ([FTS-RECALL]): the archived turns themselves, user and
        // assistant, oldest first, between the history and the question; no header, no marks, no instructions.
        // A row still in this session's context is there already and stays out
        // Taken in rank order within a token budget: the window less the answer's quarter, the prefix reserve and
        // the question (a 32,000-character exchange is some 20,000 tokens: two do not fit, and TAWT cannot cut what
        // this turn puts in). A row whose text is in the context already (skip_text: recalled turns of the slot,
        // by the head of the user text) stays out: it is in the conversation
        const uint32_t W = in->window;
        int32_t scratch[8];
        auto n_tok = [&](const std::string & t) {
            const int32_t c = t.empty() ? 0 : qml_tokenize(in->tok, t.data(), t.size(), QML_SRC_RETRIEVAL, 0, scratch, 8);
            return c < 0 ? QML_CAST(int64_t, t.size()) : QML_CAST(int64_t, c);
        };
        int64_t room = QML_CAST(int64_t, W) - QML_CAST(int64_t, W) / 4 - QML_CAST(int64_t, std::min<uint32_t>(k_recall_reserve, W / 8)) - n_tok(user_text);
        int64_t budget = std::min<int64_t>(room, in->budget ? in->budget : k_recall_budget);
        int64_t fbudget = std::min<int64_t>(room, in->range_budget);   // time range recall: its own budget, oldest first
        std::vector<std::tuple<int64_t, int64_t, int>> order;
        std::vector<std::pair<std::string, std::string>> texts(QML_CAST(size_t, n));
        uint32_t dropped = 0;
        for (int k = 0; k < n; k++)
        {
            const qml_rig_hit_t & h = hits[QML_CAST(size_t, k)];
            if (h.owner_hash == id->hash && h.turn_no >= live && !live_fact)
                continue;
            uint64_t oh = 0;
            int64_t tn = 0, cu = 0;
            char * t = nullptr;
            if (in->store->ops->rig_row(in->store, h.mem_id, &oh, &tn, &cu, &t) != QML_OK || !t)
            {
                free(t);
                continue;
            }
            // the indexed form (commit_turn): "user: U\nassistant: A", or "user: U" for a turn answered from memory
            std::string s(t), u, a;
            free(t);
            const size_t at = s.find("\nassistant: ");
            u = s.substr(0, at);
            if (at != std::string::npos)
                a = s.substr(at + 12);
            if (u.compare(0, 6, "user: ") == 0)
                u = u.substr(6);
            const std::string head = recall_head(u);
            bool in_ctx = false;
            // a segment's rows (score -1) go in whole and in order even when a recalled copy of one is in the context
            for (const std::string & x : skip_text)
                in_ctx = in_ctx || (h.score >= 0.0f && !head.empty() && x.find(head) != std::string::npos);
            if (in_ctx)
                continue;
            int64_t cost = n_tok(u) + n_tok(a) + 16;
            // a segment's rows are bounded by the window's room alone, as a time range: under the RIG budget a shift
            // of some 35 turns lost 17 to 19 of them, its give-up reports among them
            int64_t & b = k < n_forced ? fbudget : h.score < 0.0f ? room : budget;
            if (cost > b || cost > room)
            {
                // a turn over the RIG budget (--rig-long-turn, default left out): whole within the window's room, or the
                // budget-sized part that shares the most with the question (the answer cut to a quarter of the budget)
                bool took = false;
                if (&b == &budget && in->long_turn == 2 && cost <= room)
                    took = true;
                else if (&b == &budget && in->long_turn == 1 && b > 64)
                {
                    const int64_t lim = std::min(b, room);
                    const std::string pa = part_of(a, user_text, lim / 4, n_tok);
                    const std::string pu = part_of(u, user_text, lim - n_tok(pa) - 16, n_tok);
                    const int64_t c2 = n_tok(pu) + n_tok(pa) + 16;
                    if (!pu.empty() && c2 <= lim)
                    {
                        u = pu;
                        a = pa;
                        cost = c2;
                        took = true;
                    }
                }
                if (!took)
                {
                    dropped++;
                    continue;
                }
            }
            if (&b != &room)
                b -= cost;
            room -= cost;
            texts[QML_CAST(size_t, k)] = std::make_pair(u, a);
            order.emplace_back(h.created_us, h.turn_no, k);
            if (k < n_forced)
                out->n_range_turns++;
        }
        if (dropped)
            qml_log(QML_LOG_INFO, "engine", "RIG: %u recalled turn(s) left out of %s: over the window's budget", dropped, id->session_id);
        std::sort(order.begin(), order.end());
        for (const auto & o : order)
        {
            const int k = std::get<2>(o);
            turns_out.push_back(texts[QML_CAST(size_t, k)]);
            ids_out.push_back(hits[QML_CAST(size_t, k)].mem_id);
        }
    }
    else if (n > 0)
    {
        // every row in this session's context: the model has the conversation, no "say you do not know"
        rp.in_context = 1;
        for (int k = 0; k < n; k++)
            if (hits[QML_CAST(size_t, k)].owner_hash != id->hash || hits[QML_CAST(size_t, k)].turn_no < live)
                rp.in_context = 0;
        char * block = nullptr;
        if (qml_rig_block(in->store, hits.data(), &n, &rp, &block) == QML_OK && block && n > 0)
        {
            block_out = block;
            for (int k = 0; k < n; k++)
                ids_out.push_back(hits[QML_CAST(size_t, k)].mem_id);
        }
        free(block);
    }
    out->before_us = t_sel - t1;
    out->select_us = t_sel_end - t_sel;
    out->after_us = now_us() - t_sel_end;
}
} // namespace

//------------------------------------------------------------
//Func : qml_rig_recall
//  in: in; out (out)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_rig_recall(const qml_rig_recall_in_t * in, qml_rig_recall_out_t * out)
{
    memset(out, 0, sizeof *out);
    try
    {
        std::string block;
        std::vector<int64_t> ids;
        std::vector<std::pair<std::string, std::string>> turns;
        recall_run(in, out, block, ids, turns);
        return fill_out(block, ids, turns, out);
    }
    catch (...)
    {
        return QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NO_MEMORY);
    }
}

//------------------------------------------------------------
//Func : qml_rig_recall_release
//  in: out
// out: none
//------------------------------------------------------------
void qml_rig_recall_release(qml_rig_recall_out_t * out)
{
    if (!out)
        return;
    for (uint32_t k = 0; k < out->n_turns; k++)
        free(out->turns[k].user), free(out->turns[k].assistant);
    free(out->turns);
    free(out->ids);
    free(out->block);
    memset(out, 0, sizeof *out);
}
