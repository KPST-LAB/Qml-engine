// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/runtime/qml_engine_answer.inc — an answer that reaches the end of the context goes on: room is made while it is written
// (its finished reasoning leaves the context, then the oldest turns go to the archive).
// Part of engine/runtime/qml_engine.cpp (included inside its unnamed namespace; one translation unit).

const uint32_t k_room_margin = 64;    // tokens left when room is made (a step may add several: MTP)

//------------------------------------------------------------
//Func : answer_marker
//  in: e — engine
// out: the text the answer proper follows (the template's end of reasoning; harmony: the head of the final message)
//------------------------------------------------------------
std::string answer_marker(const qml_engine * e)
{
    return qml_template_kind(e->tok) == QML_TMPL_HARMONY ? std::string("<|channel|>final<|message|>") : e->r_close;
}

//------------------------------------------------------------
//Func : answer_text_at
//  in: e; q — request; mark — answer_marker
//  in: open (out) — the rows end inside the reasoning: it was opened (by the prompt's end or by the model) and not closed
//  in: s — slot (the prompt's end)
// out: index in q->gen_rows of the first row after the marker, 0 when the marker is not among them
//------------------------------------------------------------
size_t answer_text_at(const qml_engine * e, const slot_t & s, const req_t * q, const std::string & mark, bool * open)
{
    *open = false;
    if (mark.empty())
        return 0;
    char piece[512];
    std::string t;
    size_t a = s.rows.size();
    while (a > 0 && s.rows[a - 1].turn_no == q->turn && s.rows[a - 1].role == QML_TURN_ASSISTANT)
        a--;
    for (size_t i = a; i < s.rows.size(); i++)
    {
        const int32_t k = qml_token_piece(e->tok, s.rows[i].token_id, 1, piece, sizeof piece);
        if (k > 0)
            t.append(piece, QML_CAST(size_t, k));
    }
    const size_t head = t.size();
    for (size_t i = 0; i < q->gen_rows.size(); i++)
    {
        const int32_t k = qml_token_piece(e->tok, q->gen_rows[i].token_id, 1, piece, sizeof piece);
        if (k <= 0)
            continue;
        const size_t from = std::max(head, t.size() > mark.size() ? t.size() - mark.size() : 0);
        t.append(piece, QML_CAST(size_t, k));
        if (t.find(mark, from) != std::string::npos)
            return i + 1;
    }
    const size_t o = e->r_open.empty() ? std::string::npos : t.rfind(e->r_open);
    *open = o != std::string::npos && t.find(e->r_close, o) == std::string::npos;
    return 0;
}

//------------------------------------------------------------
//Func : answer_head
//the rows an answer without reasoning starts with, as the template opens one to be generated (enable_thinking false: the empty
//reasoning block of Qwen3, "</think>" of DeepSeek). A model without such a form and without an answer header (Mistral 5) gets
//its own markers with nothing between: with no rows at all it began its reasoning again, over and over. The form history
//gives an answer is another one: Qwen3 without the block went on with the answer, then closed a reasoning it never opened
//and wrote the answer a second time
//  in: e; s — slot; a — the answer's first row; turn — its turn
// out: rows, empty when the template gives none
//------------------------------------------------------------
std::vector<qml_token_rec_t> answer_head(const qml_engine * e, const slot_t & s, size_t a, int64_t turn)
{
    std::vector<qml_token_rec_t> h(4096);
    char piece[512];
    qml_tokenizer_text_scope(text_before(s.rows, a));
    if (qml_template_kind(e->tok) == QML_TMPL_HARMONY)
    {
        // the head of the final message: a one-letter answer without that letter
        const int32_t c = qml_context_assistant_turn(e->tok, QML_SRC_ENGINE, "x", "", nullptr, 0, turn, QML_CAST(int32_t, a), h.data(),
                                                     QML_CAST(int32_t, h.size()), nullptr);
        for (int32_t i = 0; i < c; i++)
            if (!(h[QML_CAST(size_t, i)].flags & QML_TOK_CONTROL) && qml_token_piece(e->tok, h[QML_CAST(size_t, i)].token_id, 0, piece, sizeof piece) == 1 && piece[0] == 'x')
            {
                h.resize(QML_CAST(size_t, i));
                return h;
            }
        return {};
    }
    const int prev = qml_tokenizer_think_scope(0);
    const int32_t c = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, nullptr, turn, QML_CAST(int32_t, a), h.data(), QML_CAST(int32_t, h.size()), nullptr);
    qml_tokenizer_think_scope(prev);
    std::string text;
    size_t n = 0;
    for (; c > 0 && n < QML_CAST(size_t, c) && !(h[n].flags & QML_TOK_EOG); n++)
    {
        const int32_t k = qml_token_piece(e->tok, h[n].token_id, 1, piece, sizeof piece);
        if (k > 0)
            text.append(piece, QML_CAST(size_t, k));
    }
    h.resize(n);
    // the rest of the empty block: the prefill of a request with thinking off (server think_off);
    // a template that always opens the reasoning: closed at once
    const size_t o = e->r_open.empty() ? std::string::npos : text.rfind(e->r_open);
    std::string z;
    if (o != std::string::npos && text.find(e->r_close, o) == std::string::npos)
        z = "\n" + e->r_close + "\n\n";
    else if (o == std::string::npos)
        z = qml_template_think_vars(e->tok) ? qml_template_think_prefill(e->tok, 0) : qml_template_think_off(e->tok);
    const bool bare = c == 0 && z.empty() && !e->r_open.empty() && !e->r_close.empty();
    if (bare)
        z = e->r_open + e->r_close;
    if ((n || bare) && !z.empty())
    {
        std::vector<int32_t> ids(z.size() + 8);
        const int32_t m = qml_tokenize(e->tok, z.data(), z.size(), QML_SRC_ENGINE, 0, ids.data(), QML_CAST(int32_t, ids.size()));
        for (int32_t i = 0; i < m; i++)
        {
            qml_token_rec_t r;
            memset(&r, 0, sizeof r);
            if (!h.empty())
                r = h.back();
            r.turn_no = turn;
            r.role = QML_TURN_ASSISTANT;
            r.token_id = ids[QML_CAST(size_t, i)];
            const qml_tok_attr_t at = qml_token_attr(e->tok, r.token_id);
            r.flags = at == QML_TOKATTR_CONTROL || at == QML_TOKATTR_USER_DEFINED ? QML_TOK_CONTROL : 0;
            if (h.empty())
                r.flags |= QML_TOK_TURN_START;                 // no header: the first row starts the turn (as on_sampled)
            h.push_back(r);
        }
    }
    return h;
}

//------------------------------------------------------------
//Func : answer_bare
//  in: e; s — slot; turn — a turn
// out: true for a model whose template writes nothing where an answer starts (Mistral 5): answer_head gives it its empty reasoning
//------------------------------------------------------------
bool answer_bare(const qml_engine * e, const slot_t & s, int64_t turn)
{
    std::vector<qml_token_rec_t> h(4096);
    if (e->r_open.empty() || e->r_close.empty() || qml_template_kind(e->tok) == QML_TMPL_HARMONY)
        return false;
    qml_tokenizer_text_scope(text_before(s.rows, s.rows.size()));
    return qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, nullptr, turn, 0, h.data(), QML_CAST(int32_t, h.size()), nullptr) == 0;
}

//------------------------------------------------------------
//Func : slot_back
//the slot's KV back to at most `to` rows: in place, else from the kept states before the last exchange or of the system
//prefix, else from row 0
//  in: e; s — slot; to — rows wanted
// out: none (s.n_kv set)
//------------------------------------------------------------
void slot_back(qml_engine * e, slot_t & s, uint32_t to)
{
    const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data()), P = prefix_rows(s.rows);
    if (s.n_kv > to)
    {
        if (!qml_exec_state_bytes(e->x) || qml_exec_state_rewind(e->x, slot, QML_CAST(int32_t, to), s.owner) == QML_OK)
            s.n_kv = to;
        else if (turn_states_load(e, s, slot, to))
            ;
        else if (P && to >= P && pfx_states_ok(s, P) &&
                 qml_exec_state_load(e->x, slot, s.st_pfx.data(), s.st_pfx.size(), QML_CAST(int32_t, P), s.owner) == QML_OK)
            s.n_kv = P;
        else
        {
            s.n_kv = 0;
            stat(e, ST_STATE_RESET, 1);
        }
    }
    qml_kv_pool_set_used(e->pool, slot, s.n_kv);
}

//------------------------------------------------------------
//Func : answer_room
//room for an answer that reached the end of the context. First its own reasoning, once the answer proper has begun: the
//rows become those of an answer without reasoning (answer_head; the client has the text already, and the next turn takes the
//reasoning off anyway: answer_align), the generated tokens after the marker as they are. Then, when the rest is still short, turns before the
//question go to the archive (tawt_cut_log): the older ones first, the exchange right before the question only when nothing else is left
//(a question about the last answer needs it, and the turn's retrieval ran before the cut). The rows whose KV no longer holds are computed by the next passes like a
//prompt (req_t.refill), beside the other requests, and the answer goes on from its last token.
//Before, such an answer ended with finish_reason "length" in the middle (H200 DeepSeek-V4.1, 32,768 tokens: an HTML page cut after
//11,000 tokens behind 15,000 tokens of reasoning)
//  in: e — engine; q — a session's request between two passes, its start rows stored; s — its slot
//  in: over — the reasoning was closed by the engine and no answer follows it yet (at: all generated rows): the answer starts anew from its head
//  in: at — answer_text_at (0: no reasoning to take off); turns — of the turns before the question: 0 none, 1 all but the last
//      exchange, 2 all
// out: rows freed, 0 when there is nothing to free (nothing changed)
//------------------------------------------------------------
uint32_t answer_room(qml_engine * e, req_t * q, slot_t & s, size_t at, int turns, bool over = false)
{
    const uint32_t W = window_of(e, q), np = QML_CAST(uint32_t, std::max(req_np(e, q->r), 1));
    const uint32_t reserve = reserve_of(e, QML_CAST(int32_t, std::min<uint32_t>(np - std::min(np, q->res.n_generated), INT32_MAX)), W);
    const size_t before = s.rows.size() + q->gen_rows.size();
    // the answer without its reasoning
    std::vector<qml_token_rec_t> gen;
    size_t a = s.rows.size(), R = a;
    while (a > 0 && s.rows[a - 1].turn_no == q->turn && s.rows[a - 1].role == QML_TURN_ASSISTANT && !(s.rows[a - 1].flags & QML_TOK_SYSTEM_PFX))
        a--;
    char piece[512];
    if (at)
    {
        const std::vector<qml_token_rec_t> want = answer_head(e, s, a, q->turn);
        const size_t h = want.size();
        if (h)
        {
            size_t m = 0;
            while (m < h && a + m < s.rows.size() && want[m].token_id == s.rows[a + m].token_id)
                m++;
            // white space between the marker and the answer belongs to the reasoning block
            size_t b = at;
            for (; b < q->gen_rows.size(); b++)
            {
                const int32_t k = qml_token_piece(e->tok, q->gen_rows[b].token_id, 0, piece, sizeof piece);
                if (k <= 0 || std::string(piece, QML_CAST(size_t, k)).find_first_not_of(" \t\r\n") != std::string::npos)
                    break;
            }
            if (b < q->gen_rows.size() || over)
            {
                if (over && m == h)
                    m--;                                       // a row to compute: the answer's first token comes from it
                R = a + m;
                gen.assign(want.begin() + QML_CAST(std::ptrdiff_t, m), want.begin() + QML_CAST(std::ptrdiff_t, h));
                gen.insert(gen.end(), q->gen_rows.begin() + QML_CAST(std::ptrdiff_t, b), q->gen_rows.end());
            }
        }
    }
    const bool drop = !gen.empty();
    if (!drop)
        gen = q->gen_rows;
    // the turns before the question, when the answer still has less than the reserve
    uint32_t qs = 0;
    for (size_t i = a; i-- > 0 && !qs;)
        if ((s.rows[i].flags & QML_TOK_TURN_START) && s.rows[i].role == QML_TURN_USER && !(s.rows[i].flags & QML_TOK_RECALLED))
            qs = QML_CAST(uint32_t, i);
    const uint32_t P = prefix_rows(s.rows);
    if (turns == 1)
    {
        // up to the start of the exchange before the question
        uint32_t i = qs;
        while (i > P && !((s.rows[i - 1].flags & QML_TOK_TURN_START) && s.rows[i - 1].role == QML_TURN_USER && !(s.rows[i - 1].flags & QML_TOK_RECALLED)))
            i--;
        qs = i > P ? i - 1 : 0;
    }
    const bool cut = turns && qs > P && R + gen.size() + reserve > W;
    const size_t most = (drop ? before - R - gen.size() : 0) + (cut ? qs - P : 0);
    if (most < (turns ? k_room_min : std::max(k_room_min, W / 8)))
        return 0;                                              // the reasoning alone: only when it gives a good part of the window
    if (drop)
    {
        if (s.cap_end > R)
            qml_persist_flush(e->per, s.owner);                // as answer_align: no capture past R comes back READY
        if (R < s.rows.size())
        {
            const qml_status_t r = e->store->ops->log_rewind(e->store, &s.id, s.epoch, QML_CAST(int32_t, R));
            if (r != QML_OK)
            {
                qml_log(QML_LOG_WARN, "engine", "room for the answer of session %s: %s", s.id.session_id, qml_last_error_detail());
                return 0;
            }
        }
        slot_back(e, s, QML_CAST(uint32_t, R));
        s.rows.resize(R);
        q->gen_rows = gen;
    }
    if (cut)
    {
        // the log alone is cut; of the KV the rows before the cut (the system prefix) still hold
        const uint32_t n0 = QML_CAST(uint32_t, s.rows.size());
        const qml_status_t r = tawt_cut_log(e, s, q, q->gen_rows, W, reserve, qs);
        if (r != QML_OK)
            qml_log(QML_LOG_WARN, "engine", "room for the answer of session %s: %s", s.id.session_id, qml_last_error_detail());
        if (s.rows.size() < n0)
            slot_back(e, s, P);
    }
    for (size_t i = 0; i < q->gen_rows.size(); i++)
        q->gen_rows[i].pos = QML_CAST(int32_t, s.rows.size() + i);
    s.tail_rows = 0;
    s.arch_n0 = std::min(s.arch_n0, QML_CAST(uint32_t, s.rows.size()));
    q->pending.clear();
    for (size_t i = s.n_kv; i < s.rows.size(); i++)
        q->pending.push_back(s.rows[i].token_id);
    for (size_t i = s.n_kv > s.rows.size() ? s.n_kv - s.rows.size() : 0; i < q->gen_rows.size(); i++)
        q->pending.push_back(q->gen_rows[i].token_id);
    q->n_fed = 0;
    q->refill = true;
    q->own_rows = QML_CAST(uint32_t, q->pending.size());
    q->mtp_draft = -1;
    q->mtp_drafts.clear();
    const size_t now = s.rows.size() + q->gen_rows.size();
    const size_t end = now + 1 + e->close_suffix.size(), cap = ctx_cap(e, q);
    q->n_predict = QML_CAST(uint32_t, std::min<uint64_t>(np, q->res.n_generated + QML_CAST(uint64_t, cap > end ? cap - end : 0)));
    const uint32_t freed = QML_CAST(uint32_t, before > now ? before - now : 0);
    q->room_from = 0;
    qml_tm_write_begin(e->tm, q->tms);
    q->tms->n_predict = q->n_predict;
    qml_tm_write_end(e->tm, q->tms);
    qml_log(QML_LOG_INFO, "engine", "session %s: room made for its answer: %zu -> %zu rows (%s%s), %zu computed again", s.id.session_id, before,
            now, drop ? "reasoning" : "", !cut ? "" : drop ? " and earlier turns" : "earlier turns", q->pending.size());
    return freed;
}

//------------------------------------------------------------
//Func : answer_room_step
//before a pass: the answers that are about to reach the end of the context get room (answer_room). A reasoning that comes
//within an eighth of the window of the end (half of the room the answer started with, when that is less), with no turn before the last
//exchange to archive, is closed, so the rest holds an answer; for a model without an answer head (answer_bare: Mistral 5) that answer starts
//anew without the reasoning: after a list drafted there up to 783 it went on with 784 as the answer and ended with "stop". An answer that starts near the end is left alone until it uses its room: a
//short one ends by itself, and moving the last exchange away at its first token lost what the question asked about (Qwen3-30B, 4,096)
//Only for answers the context limits (not the request's own token limit) of sessions with a window (TAWT on)
//  in: e — engine; running — requests on the engine thread
// out: none
//------------------------------------------------------------
void answer_room_step(qml_engine * e, const std::vector<req_t *> & running)
{
    for (req_t * q : running)
    {
        if (!q->prefilled || q->refill || q->closing || q->room_end || q->ephemeral || q->raw_session || q->internal || q->sibling ||
            q->r.n_choices > 1 || q->peer_len || q->cancel.load() || q->pending.size() != q->n_fed + 1)
            continue;
        const uint32_t W = window_of(e, q), left = q->n_predict - std::min(q->n_predict, q->res.n_generated);
        if (!q->room_from)
            q->room_from = std::max(left, 1u);
        const uint32_t margin = std::min(k_room_margin, std::max(16u, q->room_from / 4));
        const uint32_t early = std::max(margin, std::min(W / 8, q->room_from / 2));
        if (!W || left > early || q->n_predict >= QML_CAST(uint32_t, std::max(req_np(e, q->r), 1)) || (left > margin && q->room_seen))
            continue;
        if (q->start_async && !q->start_done.load())
            continue;                                          // its start rows are still being written: the next pass
        slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
        if (s.repair)
            continue;
        bool open = false;
        const size_t at = answer_text_at(e, s, q, answer_marker(e), &open);
        if (!open && left > margin)
        {
            q->room_seen = true;                               // in the answer proper: room is made at the end
            continue;
        }
        uint32_t freed = 0;
        const bool closes = open && !q->grammar && !q->room_seen && qml_template_kind(e->tok) != QML_TMPL_HARMONY && !e->r_close.empty();
        for (int k = 0; q->start_st == QML_OK && k <= (closes || left > margin ? 1 : 2) && freed < k_room_min; k++)
            freed = answer_room(e, q, s, at, k);
        if (freed >= k_room_min)
        {
            q->room_seen = false;
            continue;
        }
        if (closes)
        {
            // the end of the reasoning written for the model; the rows go on with the answer
            q->room_seen = true;
            std::vector<int32_t> ids(32);
            const std::string t = "\n" + e->r_close + "\n\n";
            const int32_t n = qml_tokenize(e->tok, t.data(), t.size(), QML_SRC_ENGINE, 0, ids.data(), QML_CAST(int32_t, ids.size()));
            std::vector<int32_t> feed(q->pending.begin() + QML_CAST(std::ptrdiff_t, q->n_fed), q->pending.end());
            for (int32_t k = 0; k < n && !q->closing; k++)
            {
                on_sampled(e, q, s, ids[QML_CAST(size_t, k)]);
                feed.insert(feed.end(), q->pending.begin(), q->pending.end());
            }
            if (!q->closing && answer_bare(e, s, q->turn) && answer_room(e, q, s, q->gen_rows.size(), 0, true))
                continue;
            q->pending = feed;
            q->n_fed = 0;
            q->refill = true;
            q->mtp_draft = -1;
            q->mtp_drafts.clear();
            qml_log(QML_LOG_INFO, "engine", "session %s: reasoning closed %u tokens before the end of the context", s.id.session_id, left);
            continue;
        }
        if (left <= margin)
        {
            q->room_end = true;
            qml_log(QML_LOG_INFO, "engine", "session %s: no room to make for its answer (nothing to take off or less than %u rows): it ends at the "
                    "context, %u tokens left", s.id.session_id, k_room_min, left);
        }
        q->room_seen = true;
    }
}

const uint32_t k_ahead_rows   = 1024;            // most rows of one pass of answer_ahead_step
const uint32_t k_ahead_least  = 256;             // and fewest, however slow the prefill
const double   k_ahead_ns     = 1e9;             // time of one pass at the measured prefill cost: a request that comes meanwhile waits for one
const double   k_ahead_min_ns = 5e8;             // a shorter recompute (measured prefill cost) is left to the next turn

//------------------------------------------------------------
//Func : answer_ahead_slot
//an idle session whose next turn has rows of its last answer to compute again (answer_align), nothing else running
//  in: e — engine; running — requests on the engine thread
// out: slot index, -1 = none
//------------------------------------------------------------
int answer_ahead_slot(qml_engine * e, const std::vector<req_t *> & running)
{
    if (!running.empty())
        return -1;
    for (size_t i = 0; i < e->slots.size(); i++)
    {
        const slot_t & s = e->slots[i];
        if (!s.owner || s.active || s.ephemeral || s.repair || !s.ahead)
            continue;
        if (!s.ahead_rows.empty())
        {
            if (s.ahead_done < s.ahead_rows.size())
                return QML_CAST(int, i);
            continue;
        }
        if (s.tail_rows || s.n_kv != s.rows.size())
            continue;
        uint32_t q_end = 0, q_cp = 0;
        if (qml_persist_queued(e->per, s.owner, &q_end, &q_cp))
            continue;                                          // a capture still reads the rows to compute over
        return QML_CAST(int, i);
    }
    return -1;
}

//------------------------------------------------------------
//Func : answer_ahead_step
//the recompute answer_align leaves to the next turn, done while nobody waits for it: the next turn takes the reasoning off
//the last answer, and the answer's own rows after it are computed again. The slot keeps the answer as generated (rows, token
//log, stored KV: what reads the session sees no change) and says that its KV ends where the answer changes; the
//rows computed past that wait in ahead_rows until the next turn asks for the same ones (answer_align, answer_ahead_take).
//Before, the first token of a question after a long answer waited for all of them (H200 DeepSeek-V4.1, 17,000 rows: 72 s)
//  in: e — engine; running — requests on the engine thread
// out: true when a pass ran
//------------------------------------------------------------
bool answer_ahead_step(qml_engine * e, const std::vector<req_t *> & running)
{
    const int i = answer_ahead_slot(e, running);
    if (i < 0)
        return false;
    slot_t & s = e->slots[QML_CAST(size_t, i)];
    if (s.ahead_rows.empty())
    {
        if (s.arch_cap && e->p.tawt_archive_first && e->p.tawt_repair_first)
            return false;                                      // archive_first_step first (it clears arch_cap)
        std::vector<qml_token_rec_t> tail;
        const uint32_t n = QML_CAST(uint32_t, s.rows.size()), R = QML_CAST(uint32_t, answer_form(e, s, &tail));
        const uint32_t ns = rate_near(e->rate_pf, n);
        s.ahead = false;                                       // looked at once per turn
        if (R >= n || tail.empty() || QML_CAST(double, tail.size()) * ns < k_ahead_min_ns)
            return false;
        if (qml_exec_state_bytes(e->x) && qml_exec_state_rewind(e->x, QML_CAST(uint32_t, i), QML_CAST(int32_t, R), s.owner) != QML_OK)
            return false;                                      // answer_align keeps such an answer as it is
        s.ahead = true;
        s.ahead_rows = tail;
        s.ahead_from = R;
        s.ahead_done = 0;
        s.n_kv = R;
        s.tail_rows = n - R;
    }
    // passes end on the prefill grid (k_prefill_align), as a prompt's do
    const uint32_t pos = s.ahead_from + s.ahead_done, n_left = QML_CAST(uint32_t, s.ahead_rows.size()) - s.ahead_done;
    const uint32_t ns_row = rate_near(e->rate_pf, k_ahead_rows);
    const uint32_t most = ns_row ? QML_CAST(uint32_t, std::min<double>(k_ahead_ns / ns_row, k_ahead_rows)) : k_ahead_rows;
    uint32_t k = std::min(n_left, std::max(most, k_ahead_least));
    const qml_hparams_t & h = e->model->hparams;
    if (h.swa_ring && h.swa_ring > h.n_swa)
        k = std::min(k, h.swa_ring - h.n_swa);                  // as step: a sliding-window ring holds the window and one pass
    if (k < n_left)
        k -= (pos + k) % k_prefill_align;
    std::vector<int32_t> toks(k);
    for (uint32_t j = 0; j < k; j++)
        toks[j] = s.ahead_rows[s.ahead_done + j].token_id;
    qml_batch_seq_t sq;
    memset(&sq, 0, sizeof sq);
    sq.owner_hash = s.owner;
    sq.slot = i;
    sq.pos0 = QML_CAST(int32_t, pos);
    sq.n_tokens = k;
    sq.is_prefill = 1;
    sq.own_rows = QML_CAST(uint32_t, s.ahead_rows.size());
    sq.pos_delta = s.images.empty() ? 0 : img_delta(s, s.ahead_from);
    sq.think_off = s.kv_think_off ? 1 : 0;
    qml_batch_t b = { toks.data(), &sq, k, 1, nullptr, 0, nullptr, 0, nullptr, nullptr };
    if (qml_exec_forward(e->x, &b, nullptr) != QML_OK)
    {
        qml_log(QML_LOG_WARN, "engine", "session %s: the last answer computed ahead of the next turn: %s", s.id.session_id, qml_last_error_detail());
        s.ahead = false;                                       // the next turn computes them
        s.ahead_rows.clear();
        s.ahead_done = 0;
        return true;
    }
    s.ahead_done += k;
    if (s.ahead_done == s.ahead_rows.size())
        qml_log(QML_LOG_INFO, "engine", "session %s: %u rows of its last answer computed ahead of the next turn", s.id.session_id, s.ahead_done);
    return true;
}

//------------------------------------------------------------
//Func : answer_ahead_take
//the rows answer_ahead_step computed, for the turn that starts: they count as the slot's KV when the turn's rows are the
//same from where the answer changed; otherwise the KV goes back there
//  in: e — engine; q — request (q->ahead: answer_align found them); s — slot, its rows with the new turn's
//  in: keep — false: the turn moves rows (TAWT), they are given up
// out: none
//------------------------------------------------------------
void answer_ahead_take(qml_engine * e, req_t * q, slot_t & s, bool keep)
{
    if (s.ahead_done)
    {
        bool same = keep && q->ahead && s.n_kv == s.ahead_from && s.rows.size() > QML_CAST(size_t, s.ahead_from) + s.ahead_done;
        for (uint32_t j = 0; same && j < s.ahead_done; j++)
            same = s.rows[s.ahead_from + j].token_id == s.ahead_rows[j].token_id;
        if (same)
        {
            s.n_kv = s.ahead_from + s.ahead_done;
            qml_kv_pool_set_used(e->pool, QML_CAST(uint32_t, &s - e->slots.data()), s.n_kv);
        }
        else if (s.n_kv == s.ahead_from && qml_exec_state_bytes(e->x))
        {
            // states stand past the rows given up
            const uint32_t to = s.n_kv;
            s.n_kv = to + s.ahead_done;
            slot_back(e, s, to);
        }
    }
    q->ahead = false;
    s.ahead_rows.clear();
    s.ahead_done = 0;
}

//------------------------------------------------------------
//Func : answer_ahead_drop
//a command that needs the KV of the rows as stored (compact, backup, kv-import) meets a slot computed ahead: the slot is
//freed (the captures were written before the first pass) and the command loads the session from the store
//  in: e — engine; s — slot, no active request
// out: true when the slot was freed
//------------------------------------------------------------
bool answer_ahead_drop(qml_engine * e, slot_t & s)
{
    if (s.ahead_rows.empty() || s.active)
        return false;
    slot_evict(e, s, true);
    return true;
}
