// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/runtime/qml_engine_window.inc — TAWT: room in the window, answer rewind, the cut of the front of the history (tawt_cut).
// Part of engine/runtime/qml_engine.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : chunk_tokens_of
//  in: ps — KV pool stats
// out: tokens one pool chunk holds
//------------------------------------------------------------
uint64_t chunk_tokens_of(const qml_kv_pool_stats_t & ps)
{
    return ps.tokens_per_chunk ? ps.tokens_per_chunk : (ps.token_stride ? ps.chunk_bytes / ps.token_stride : 0);
}

//------------------------------------------------------------
//Func : kv_rest_of
//what a running request still takes from the pool past its slot's mapped chunks: its rows and what it may still
//write (an answer without a limit is planned at 2048: it runs to its end of turn), in the whole chunks the pool maps
//(a slot a few rows short of its need still takes a full chunk)
//  in: e — engine; t — slot with a running request; ps — pool stats; si — the slot's pool info
// out: tokens
//------------------------------------------------------------
int64_t kv_rest_of(const qml_engine * e, const slot_t & t, const qml_kv_pool_stats_t & ps, const qml_kv_slot_info_t & si)
{
    const int32_t np = std::min<int32_t>(req_np(e, t.active->r), 2048);
    // as the executor maps them: the rows, a step queued ahead (three rows more: an MTP check), up to a multiple of
    // k_kv_pad (before, k_kv_pad on top: a 467-token prompt with a 256-token answer was planned at two chunks of 768
    // tokens and took one, so the H200 Gemma 4 pool held 56 of 64 such requests and 8 waited for the others to end)
    const uint64_t need = (t.rows.size() + QML_CAST(uint64_t, np) + 3 + k_kv_pad - 1) / k_kv_pad * k_kv_pad;
    const int64_t chunks = ps.chunk_bytes ? QML_CAST(int64_t, (need * ps.token_stride + ps.chunk_bytes - 1) / ps.chunk_bytes) : 0;
    return std::max<int64_t>(0, chunks - QML_CAST(int64_t, si.n_chunks)) * QML_CAST(int64_t, chunk_tokens_of(ps));
}

//------------------------------------------------------------
//Func : kv_room
//tokens the KV pool can give a slot now: its own mapped rows and the free chunks, less what running requests
//of other slots still need past their mapped rows (their rows and n_predict, in the whole chunks the pool will
//map for them). When that is below `want`, idle sessions (KV already captured) are evicted, least recently used
//first, until it is enough or none is left.
//  in: e — engine; i — slot; want — tokens the slot needs
// out: tokens available to the slot (>= want when enough)
//------------------------------------------------------------
uint64_t kv_room(qml_engine * e, uint32_t i, uint64_t want)
{
    for (;;)
    {
        qml_kv_pool_stats_t ps;
        qml_kv_pool_stats(e->pool, &ps);
        int64_t room = QML_CAST(int64_t, ps.chunks_free) * QML_CAST(int64_t, chunk_tokens_of(ps));
        int lru = -1;
        for (size_t k = 0; k < e->slots.size(); k++)
        {
            const slot_t & t = e->slots[k];
            qml_kv_slot_info_t si;
            qml_kv_pool_slot_info(e->pool, QML_CAST(uint32_t, k), &si);
            if (k == i)
                room += si.mapped_tokens;
            else if (t.owner && t.active)
                room -= kv_rest_of(e, t, ps, si);
            else if (t.owner && !t.repair && (lru < 0 || t.last_use_us < e->slots[QML_CAST(size_t, lru)].last_use_us))
                lru = QML_CAST(int, k);                                  // not one in TAWT repair (pick_slot)
        }
        if (room >= QML_CAST(int64_t, want) || lru < 0)
            return QML_CAST(uint64_t, std::max<int64_t>(0, room));
        qml_log(QML_LOG_INFO, "engine", "KV pool short (%lld of %llu tokens for slot %u): idle session %s evicted", QML_CAST(long long, room),
                QML_CAST(unsigned long long, want), i, e->slots[QML_CAST(size_t, lru)].id.session_id);
        slot_evict(e, e->slots[QML_CAST(size_t, lru)], true);
    }
}

//------------------------------------------------------------
//Func : answer_rewind
//the store part of answer_align while it waits for the session's commit shard (req_t.answer_from): the log back to
//the rows the session kept, written here on the engine thread. Called before any other store write of the session
//in this start (TAWT trim, the log append without a commit shard) and where the start ends before its rows are
//published (from then on the position is the shard's: req_t.start_keep)
//  in: e — engine; q — request (answer_from is cleared)
// out: QML_OK (also nothing pending), a store status
//------------------------------------------------------------
qml_status_t answer_rewind(qml_engine * e, req_t * q)
{
    if (q->answer_from < 0)
        return QML_OK;
    const slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
    const int32_t R = q->answer_from;
    q->answer_from = -1;
    if (q->start_flush)
        qml_persist_flush(e->per, s.owner);
    q->start_flush = false;
    return e->store->ops->log_rewind(e->store, &s.id, s.epoch, R);
}

//------------------------------------------------------------
//Func : tawt_cut_log
//TAWT for a session that holds no KV and computes all its rows this turn (restore_slot gave REBUILD: no stored KV, e.g. a
//session that left its slot before a capture): the window plan of tawt_cut, the history between the system prefix and the
//kept tail to the archive and the log trimmed (as tawt_cut does), then the kept rows and the turn's rows renumbered on the
//host; nothing moves on the device, the turn's prefill computes the kept rows. Before, such a turn failed with "context full"
//(400) since tawt_cut needs the KV complete (Qwen4-35B-A3B and RTX 4090, iso.py with --slots 2 --ctx 4096: 11 of 72)
//  in: e; s — slot (n_kv 0, tail_rows the whole log); q — request; rows (in/out) — the turn's rows; W — window; reserve
//  in: from — rows of the log from here on stay whatever the plan says (answer_room: the question being answered); 0 = the plan
// out: QML_OK (cut done or nothing to cut), store errors
//------------------------------------------------------------
qml_status_t tawt_cut_log(qml_engine * e, slot_t & s, req_t * q, std::vector<qml_token_rec_t> & rows, uint32_t W, uint32_t reserve,
                          uint32_t from = 0)
{
    const uint32_t n = QML_CAST(uint32_t, s.rows.size());
    uint32_t P = 0, c = 0;
    const bool plan = qml_window_plan(s.rows.data(), n, W, QML_CAST(uint32_t, rows.size()), reserve,
                                      from ? reserve : last_reserve_of(q, reserve), e->p.tawt_keep, &P, &c);
    if (from)
        c = plan ? std::min(c, from) : from;
    if ((!plan && !from) || c <= P)
        return QML_OK;                                         // the new turn alone does not fit, or no history to cut
    std::string raw, text;
    char piece[512];
    for (uint32_t i = P; i < c; i++)
    {
        if (s.rows[i].flags & QML_TOK_RECALLED)
            continue;                                          // a recalled copy: its source is in the archive already
        int32_t k = qml_token_piece(e->tok, s.rows[i].token_id, 0, piece, sizeof piece);
        if (k > 0)
            raw.append(piece, QML_CAST(size_t, k));
    }
    qml_utf8_sanitize(QML_PTR_CAST(const uint8_t *, raw.data()), raw.size(), text);
    qml_persist_flush(e->per, s.owner);
    qml_status_t r = answer_rewind(e, q);
    if (r != QML_OK)
        return r;
    r = e->store->ops->log_trim_to_archive(e->store, &s.id, s.epoch, QML_CAST(int32_t, c), text.c_str());
    if (r != QML_OK)
    {
        qml_log(QML_LOG_WARN, "engine", "TAWT archive of %s failed: %s", s.id.session_id, qml_last_error_detail());
        return r;
    }
    qml_kv_l2_drop(e->l2, s.owner);
    const uint32_t M = c - P;
    s.rows.erase(s.rows.begin() + P, s.rows.begin() + c);
    for (size_t i = P; i < s.rows.size(); i++)
        s.rows[i].pos -= QML_CAST(int32_t, M);
    {
        // recalled turns that left the log may be put in again (as tawt_cut)
        // recalled turns stand before the exchange they were put in at and have later numbers (recall_first): theirs are compared among themselves
        const int64_t first_turn = s.rows.size() > P ? s.rows[P].turn_no : INT64_MAX;
        const int64_t first_copy = e->p.rig_keep_blocks ? first_turn : recalled_from(s.rows, P);
        size_t w = 0;
        for (size_t k = 0; k < s.injected.size(); k++)
            if (k >= s.injected_turn.size() || s.injected_turn[k] >= first_copy)
            {
                s.injected[w] = s.injected[k];
                if (k < s.injected_turn.size())
                    s.injected_turn[w] = s.injected_turn[k];
                w++;
            }
        s.injected.resize(w);
        s.injected_turn.resize(std::min(w, s.injected_turn.size()));
        s.recalled.erase(std::remove_if(s.recalled.begin(), s.recalled.end(), [&](const std::pair<int64_t, std::string> & x) {
                             return x.first < first_copy;
                         }),
                         s.recalled.end());
    }
    for (qml_token_rec_t & x : rows)
        x.pos -= QML_CAST(int32_t, M);
    s.tail_rows = QML_CAST(uint32_t, s.rows.size());
    q->res.n_archived += M;
    qml_tm_write_begin(e->tm, q->tms);
    q->tms->archive_tokens += M;
    qml_tm_write_end(e->tm, q->tms);
    qml_tm_event(e->tm, QML_TM_EV_TAWT, &s.id, M, QML_CAST(int64_t, s.rows.size() - P));
    qml_log(QML_LOG_INFO, "engine", "TAWT: session %s without KV: %u of %u rows archived, %zu kept", s.id.session_id, M, n, s.rows.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : tail_fill
//the rows a restore left to the request's prefill (s.tail_rows past n_kv) computed now, so tawt_cut finds the KV complete:
//before, a turn that needed a cut skipped it (tawt_cut cuts only a complete KV or none) and failed with "context full",
//every time again (B200 Mistral 5 24 h run: n_tokens 3220, KV 3058, ctx 4096, a 20-token question refused with 400; a turn shorter than
//capture_min_delta is not captured, so a restore after it leaves rows)
//  in: e — engine; s — slot (0 < n_kv < rows; tail_rows may count rows an answer rewind took off since the restore)
// out: QML_OK (n_kv == rows, tail_rows 0), exec errors (n_kv where the failed pass began)
//------------------------------------------------------------
qml_status_t tail_fill(qml_engine * e, slot_t & s)
{
    const int i = QML_CAST(int, &s - e->slots.data());
    const uint32_t n = QML_CAST(uint32_t, s.rows.size());
    const qml_hparams_t & rh = e->model->hparams;
    uint32_t chunk = std::max(e->p.n_batch, e->p.n_batch_prefill);
    if (rh.swa_ring && rh.swa_ring > rh.n_swa)
        chunk = std::min(chunk, rh.swa_ring - rh.n_swa);       // a sliding-window ring takes ring - window rows a pass
    while (s.n_kv < n)
    {
        uint32_t k = std::min(chunk, n - s.n_kv);
        if (!s.images.empty())
            k = img_cut(s, s.n_kv, k);                         // an image's rows in one pass
        std::vector<int32_t> toks(k);
        for (uint32_t j = 0; j < k; j++)
            toks[j] = s.rows[s.n_kv + j].token_id;
        qml_batch_seq_t sq;
        memset(&sq, 0, sizeof sq);
        sq.owner_hash = s.owner;
        sq.slot = i;
        sq.pos0 = QML_CAST(int32_t, s.n_kv);
        sq.n_tokens = k;
        sq.is_prefill = 1;
        sq.pos_delta = s.images.empty() ? 0 : img_delta(s, s.n_kv);
        sq.think_off = s.kv_think_off ? 1 : 0;
        std::vector<qml_batch_rows_t> brows;
        std::deque<std::vector<int32_t>> img_hw;
        std::vector<std::shared_ptr<std::vector<float>>> img_keep;
        qml_status_t r = s.images.empty() ? QML_OK : img_pass(e, s, s.n_kv, k, 0, brows, img_hw, img_keep);
        qml_batch_t b = { toks.data(), &sq, k, 1, brows.data(), QML_CAST(uint32_t, brows.size()), nullptr, 0, nullptr, nullptr };
        if (r == QML_OK)
            r = qml_exec_forward(e->x, &b, nullptr);
        if (r != QML_OK)
            return r;                                          // the request fails; the rows past n_kv stay for the next one
        s.n_kv += k;
    }
    s.tail_rows = 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : tawt_cut
//TAWT, kept-KV form: the history between the
//system prefix and the kept tail goes to the archive (store renumbers the
//tail and marks segments past the prefix STALE); on the device the tail rows
//move down to the prefix end and their K is rotated by -M so positions stay
//contiguous. The KV after the cut is not what a REBUILD from the token log
//gives (the tail still carries what it read from the middle): the capture at
//the end of this turn stores it as a new CHECKPOINT so a restore (USE)
//reproduces it; a crash before that capture restores by REBUILD.
//  in: e — engine; s — slot (KV complete: n_kv == rows); q — request
//  in: rows — the new turn rows (positions shifted down with the tail)
//  in: first — true: TAWT archive first, no request: rows stand for the next turn (archive_first_step); only the window archive, and only where the
//      kept tail is repaired exactly. The last answer still holds the reasoning the next turn drops (answer_align): those
//      rows do not count, and a history that would go as a whole is left to the turn, which plans with its real size
// out: QML_OK (cut done or nothing to cut), QML_ERR_BUSY (fenced), store / exec errors
//------------------------------------------------------------
qml_status_t tawt_cut(qml_engine * e, slot_t & s, req_t * q, std::vector<qml_token_rec_t> & rows, bool first = false)
{
    uint32_t W = window_of(e, q);
    const uint32_t n = QML_CAST(uint32_t, s.rows.size());
    const uint32_t reserve = reserve_of(e, req_np(e, q->r), W);
    uint32_t keep = e->p.tawt_keep, last = last_reserve_of(q, reserve);
    if (first && W && n + rows.size() + reserve > W)
    {
        const uint32_t drop = answer_drop(e, s);
        keep = (keep ? keep : W / 2) + drop;
        W += drop;
    }
    // no KV (a REBUILD restore, or a session computed again from its first row: another reasoning effort, tools or thinking mode,
    // where tail_rows did not say so and the turn failed with "context full"): the log alone is cut
    if (W && !first && n && !s.n_kv && !s.repair && n + rows.size() + reserve > W)
        return tawt_cut_log(e, s, q, rows, W, reserve);
    if (W && !first && s.n_kv && s.n_kv < n && !s.repair && n + rows.size() + reserve > W)
    {
        // a restore left rows to the request's prefill and the turn needs a cut: those rows first (recurrent states must
        // stand at n_kv; otherwise the KV is dropped and the log alone is cut, as for a REBUILD)
        const uint32_t si = QML_CAST(uint32_t, &s - e->slots.data());
        if (qml_exec_state_bytes(e->x) && qml_exec_state_at(e->x, si, s.owner) != QML_CAST(int32_t, s.n_kv))
        {
            s.n_kv = 0;
            s.tail_rows = n;
            qml_kv_pool_set_used(e->pool, si, 0);
            stat(e, ST_STATE_RESET, 1);
            return tawt_cut_log(e, s, q, rows, W, reserve);
        }
        const qml_status_t r = tail_fill(e, s);
        if (r != QML_OK)
            return r;
    }
    if (!W || s.n_kv != n)
        return QML_OK;
    if (n + rows.size() + reserve <= W)
    {
        if (first)
            return QML_OK;
        // inside the window: the history is cut only when the KV pool cannot hold the turn, after idle sessions
        // were evicted (a context of the model's trained length fits as long as memory does)
        const uint64_t need = QML_CAST(uint64_t, n) + rows.size() + reserve + k_kv_pad;
        const uint64_t room = kv_room(e, QML_CAST(uint32_t, &s - e->slots.data()), need);
        if (room >= need)
            return QML_OK;
        W = room > k_kv_pad ? QML_CAST(uint32_t, room - k_kv_pad) : 0;
        last = reserve;                                        // the memory ends there: the answer has no more room to make
        qml_log(QML_LOG_INFO, "engine", "TAWT: KV pool holds %u tokens for %s (session %u + turn %zu): history archived", W,
                s.id.session_id, n, rows.size());
        if (!W)
            return QML_OK;
    }
    uint32_t P = 0, c = 0;
    if (q->n_moved)
    {
        // the last exchange stands among the turn's rows (recall_first): it is part of what is kept
        keep = keep ? keep : W / 2;
        keep -= std::min(q->n_moved, keep - 1);
    }
    if (!qml_window_plan(s.rows.data(), n, W, QML_CAST(uint32_t, rows.size()), reserve, last, keep, &P, &c))
        return QML_OK;                                         // the new turn alone does not fit, or no history to cut
    if (first && c == n)
        return QML_OK;                                         // nothing would be kept: the turn decides
    if (first && qml_exec_state_bytes(e->x) && !(e->p.tawt_repair_first && (!P || pfx_states_ok(s, P))))
        return QML_OK;                                         // recurrent states without a repair: cut by the turn
    const uint32_t M = c - P, T = n - c;
    // archive text for search (control tokens left out); a generated answer can hold a cut multi-byte character, so
    // the text is made valid UTF-8 (PostgreSQL refuses invalid text, SQLite would store it as it is)
    std::string raw, text;
    char piece[512];
    for (uint32_t i = P; i < c; i++)
    {
        if (s.rows[i].flags & QML_TOK_RECALLED)
            continue;                                          // a recalled copy: its source is in the archive already
        int32_t k = qml_token_piece(e->tok, s.rows[i].token_id, 0, piece, sizeof piece);
        if (k > 0)
            raw.append(piece, QML_CAST(size_t, k));
    }
    qml_utf8_sanitize(QML_PTR_CAST(const uint8_t *, raw.data()), raw.size(), text);
    // segments of earlier turns still in the persister queue were planned with the old positions:
    // they must be written before the trim marks everything past the prefix STALE, or they would
    // come back READY afterwards with a foreign lineage (restore would reject them: REBUILD)
    qml_persist_flush(e->per, s.owner);
    // a rewind answer_align left for the commit shard goes first: the trim renumbers the rows it keeps
    qml_status_t r = answer_rewind(e, q);
    if (r != QML_OK)
        return r;
    r = e->store->ops->log_trim_to_archive(e->store, &s.id, s.epoch, QML_CAST(int32_t, c), text.c_str());
    if (r != QML_OK)
    {
        qml_log(QML_LOG_WARN, "engine", "TAWT archive of %s failed: %s", s.id.session_id, qml_last_error_detail());
        return r;
    }
    qml_kv_l2_drop(e->l2, s.owner);                     // its segments past the prefix went STALE
    const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data());
    // recurrent layers: with a repair before the answer, the tail is recomputed from the states kept at
    // the prefix end (zero states when there is no prefix); without them everything is recomputed from
    // position 0; without a repair before the answer the states keep the cut history (as the tail's KV
    // does) and stand at P + T
    const bool rec = qml_exec_state_bytes(e->x) != 0;
    bool rec_repair = rec && e->p.tawt_repair_first && (!P || pfx_states_ok(s, P));
    bool rec_rebuild = rec && e->p.tawt_repair_first && !rec_repair;
    if (T && !rec_rebuild)
    {
        // states without a repair keep the cut history and stand at P + T; a sliding-window ring drops the
        // archived rows and renames the tail before its K turns
        r = qml_kv_pool_move_rows(e->pool, slot, c, P, T, nullptr);
        if (r == QML_OK && rec && !rec_repair)
            r = qml_exec_state_cut(e->x, slot, P, M, s.owner);
        // the tail's positions move by the archived rows, less what the archived images did not advance (img_delta)
        int32_t d_arch = 0;
        for (const img_block_t & b : img_blocks(s, c))
            if (b.ref && b.row0 >= P)
                d_arch += QML_CAST(int32_t, std::max(b.ref->nx, b.ref->ny)) - QML_CAST(int32_t, b.n);
        if (r == QML_OK)
            r = qml_exec_shift_k(e->x, slot, P, T, -QML_CAST(int32_t, M) - d_arch);
        if (r != QML_OK)
        {
            s.n_kv = 0;                                         // KV unusable: the request fails, the slot is dropped
            return r;                                           // and the next request rebuilds from the token log
        }
    }
    if (rec_repair && P &&
        qml_exec_state_load(e->x, slot, s.st_pfx.data(), s.st_pfx.size(), QML_CAST(int32_t, P), s.owner) != QML_OK)
    {
        rec_repair = false;
        rec_rebuild = true;
    }
    s.rows.erase(s.rows.begin() + P, s.rows.begin() + c);
    for (uint32_t i = P; i < s.rows.size(); i++)
        s.rows[i].pos -= QML_CAST(int32_t, M);
    {
        // recalled turns that left the slot may be put in again
        // recalled turns stand before the exchange they were put in at and have later numbers (recall_first): theirs are compared among themselves
        const int64_t first_turn = s.rows.size() > P ? s.rows[P].turn_no : INT64_MAX;
        const int64_t first_copy = e->p.rig_keep_blocks ? first_turn : recalled_from(s.rows, P);
        size_t w = 0;
        for (size_t k = 0; k < s.injected.size(); k++)
            if (k >= s.injected_turn.size() || s.injected_turn[k] >= first_copy)
            {
                s.injected[w] = s.injected[k];
                if (k < s.injected_turn.size())
                    s.injected_turn[w] = s.injected_turn[k];
                w++;
            }
        s.injected.resize(w);
        s.injected_turn.resize(std::min(w, s.injected_turn.size()));
        s.recalled.erase(std::remove_if(s.recalled.begin(), s.recalled.end(), [&](const std::pair<int64_t, std::string> & x) {
                             return x.first < first_copy;
                         }),
                         s.recalled.end());
    }
    s.n_kv = rec_rebuild ? 0 : P + T;
    qml_kv_pool_set_used(e->pool, slot, s.n_kv);                // the chunks past the tail can go to other slots
    if (rec_rebuild)
        stat(e, ST_STATE_RESET, 1);
    if (T && (!rec || rec_repair))
        set_repair(e, s, true, P);                          // kept tail: recomputed (before the answer, or in the
                                                            // background without recurrent layers)
    for (auto & row : rows)
        row.pos -= QML_CAST(int32_t, M);
    q->res.n_archived += M;
    qml_tm_write_begin(e->tm, q->tms);
    q->tms->archive_tokens += M;
    qml_tm_write_end(e->tm, q->tms);
    qml_tm_event(e->tm, QML_TM_EV_TAWT, &s.id, M, T);
    return QML_OK;
}
