// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/runtime/qml_engine_repair.inc — TAWT repair and archive-first steps, knowledge forget.
// Part of engine/runtime/qml_engine.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : repair_slot
//slot whose TAWT repair can advance now: pending, and idle or running a request
//(not while a capture of it is queued or running)
//  in: e — engine; running — requests on the engine thread
// out: slot index, -1 = none
//------------------------------------------------------------
int repair_slot(qml_engine * e, const std::vector<req_t *> & running)
{
    for (size_t i = 0; i < e->slots.size(); i++)
    {
        const slot_t & s = e->slots[i];
        if (!s.owner || !s.repair || s.repair_from >= s.n_kv)
            continue;
        if (!s.active || std::find(running.begin(), running.end(), s.active) != running.end())
            return QML_CAST(int, i);
    }
    return -1;
}

const uint32_t k_repair_rows = 1024;    // rows of an idle repair pass on a slow device (RTX 4090, Qwen4 Q8_0, --expert-host on, 3,329 rows: one
                                        // pass 1.17 s, passes of 1,024 rows 1.83 s, of 512 2.41 s: each reads the experts again)

//------------------------------------------------------------
//Func : repair_waits
//no request runs and one is being prepared (retrieval): the idle repair starts no further pass. That request's start computes the rest,
//after recall_first put the recalled turns in their place
//  in: e (mu held); running — requests on the engine thread
// out: true when the repair waits
//------------------------------------------------------------
bool repair_waits(const qml_engine * e, const std::vector<req_t *> & running)
{
    return running.empty() && e->n_prepare > 0;
}

//------------------------------------------------------------
//Func : repair_step
//recomputes the next rows of one slot's TAWT repair in place (rows below
//repair_from are already exact, so each recomputed row is exact too); small
//chunks while requests run, prefill-sized passes when the engine is otherwise idle. When
//the repair reaches n_kv of an idle slot its KV is captured (commit thread).
//  in: e — engine; running — requests on the engine thread
// out: true when a pass ran
//------------------------------------------------------------
bool repair_step(qml_engine * e, const std::vector<req_t *> & running)
{
    {
        std::lock_guard<std::mutex> g(e->mu);
        if (repair_waits(e, running))
            return false;
    }
    const int i = repair_slot(e, running);
    if (i < 0)
        return false;
    // idle: one pass where the whole repair is short, else passes of k_repair_rows, so that a request that comes meanwhile waits for one of
    // them only and recall_first finds rows that are still to be computed (RTX 3080, experts in host memory, 3,339 rows: the question
    // waited about 90 s for the pass, and then the recalled turns stayed in front of it)
    const slot_t & s = e->slots[QML_CAST(size_t, i)];
    const uint32_t left = s.n_kv - s.repair_from;
    const uint32_t most = QML_CAST(double, left) * rate_near(e->rate_pf, left) > k_recall_ns ? k_repair_rows : std::max(e->p.n_batch, e->p.n_batch_prefill);
    repair_pass(e, i, running.empty() ? most : std::max<uint32_t>(16, e->p.tawt_repair_chunk));
    return true;
}

//------------------------------------------------------------
//Func : archive_first_step
//TAWT archive first: a session whose next turn would cross the window (the next turn taken as twice its last one,
//at most an eighth of the window) moves its history to the archive when its turn has ended and no request runs; repair_step
//then recomputes the kept tail in prefill-sized passes before the next turn comes (archived by the turn: B200 Qwen3-30B-A3B 20K-row tail, the turn waited
//0.68 s: trim 97 ms, repair 575 ms). A turn that comes first finishes the repair as before (tawt_repair_first)
//  in: e — engine; running — requests on the engine thread
// out: true when a session was archived
//------------------------------------------------------------
bool archive_first_step(qml_engine * e, const std::vector<req_t *> & running)
{
    if (!e->p.tawt_archive_first || !e->p.tawt_repair_first || !running.empty())
        return false;
    for (size_t i = 0; i < e->slots.size(); i++)
    {
        slot_t & s = e->slots[i];
        if (!s.owner || s.active || s.ephemeral || s.repair || !s.arch_cap || s.tail_rows || s.n_kv != s.rows.size())
            continue;
        uint32_t q_end = 0, q_cp = 0;
        if (qml_persist_queued(e->per, s.owner, &q_end, &q_cp) && q_cp)
            continue;                                          // a CHECKPOINT is being written: the cut waits for it
        const uint32_t last = QML_CAST(uint32_t, s.rows.size()) > s.arch_n0 ? QML_CAST(uint32_t, s.rows.size()) - s.arch_n0 : 0;
        req_t tq;
        tq.internal = true;
        tq.id = s.id;
        tq.max_ctx = s.arch_cap;
        tq.r.sampling.n_predict = s.arch_np;
        qml_tm_session_t * ts = qml_tm_session_acquire(e->tm, &s.id);
        tq.tms = ts ? ts : &e->tms_dummy;
        // a longer next turn archives by the turn as before; a larger estimate archived a small window at every turn (640 rows)
        const uint32_t W = std::min(e->p.restore_window, s.arch_cap);
        std::vector<qml_token_rec_t> next(std::max<uint32_t>(16, std::min(2 * last, W / 8)));
        memset(next.data(), 0, next.size() * sizeof next[0]);
        s.arch_cap = 0;                                         // checked once per turn
        const uint32_t n0 = QML_CAST(uint32_t, s.rows.size());
        qml_status_t r = tawt_cut(e, s, &tq, next, true);
        if (r != QML_OK)
            qml_log(QML_LOG_WARN, "engine", "TAWT archive first of session %s: %s", s.id.session_id, qml_last_error_detail());
        if (tq.res.n_archived)
        {
            s.arch_archived += tq.res.n_archived;
            qml_log(QML_LOG_INFO, "engine", "TAWT archive first: session %s %u -> %zu rows, repair before its next turn",
                    s.id.session_id, n0, s.rows.size());
            return true;
        }
    }
    return false;
}

//------------------------------------------------------------
//Func : repair_pass
//one repair pass of a slot: rows [repair_from, repair_from + chunk) recomputed in place
//  in: e — engine; i — slot; chunk — rows
// out: none (repair_from advanced; repair cleared and the capture queued at the end)
//------------------------------------------------------------
void repair_pass(qml_engine * e, int i, uint32_t chunk)
{
    slot_t & s = e->slots[QML_CAST(size_t, i)];
    uint32_t k = std::min(chunk, s.n_kv - s.repair_from);
    if (!s.images.empty())
        k = std::min(img_cut(s, s.repair_from, k), s.n_kv - s.repair_from);   // an image's rows in one pass
    std::vector<int32_t> toks(k);
    for (uint32_t j = 0; j < k; j++)
        toks[j] = s.rows[s.repair_from + j].token_id;
    qml_batch_seq_t sq;
    memset(&sq, 0, sizeof sq);
    sq.owner_hash = s.owner;
    sq.slot = i;
    sq.pos0 = QML_CAST(int32_t, s.repair_from);
    sq.n_tokens = k;
    sq.is_prefill = 1;
    sq.pos_delta = s.images.empty() ? 0 : img_delta(s, s.repair_from);
    std::vector<qml_batch_rows_t> brows;                       // image rows of the pass (img_pass)
    std::deque<std::vector<int32_t>> img_hw;
    std::vector<std::shared_ptr<std::vector<float>>> img_keep;
    qml_status_t r = s.images.empty() ? QML_OK : img_pass(e, s, s.repair_from, k, 0, brows, img_hw, img_keep);
    qml_batch_t b = { toks.data(), &sq, k, 1, brows.data(), QML_CAST(uint32_t, brows.size()), nullptr, 0, nullptr, nullptr };
    const int64_t t0 = now_us();
    if (r == QML_OK)
        r = qml_exec_forward(e->x, &b, nullptr);
    stat(e, ST_REPAIR, now_us() - t0);
    if (r != QML_OK)
    {
        s.n_kv = s.repair_from;                            // the next request prefills the rest from the log
        set_repair(e, s, false);
        return;
    }
    stat(e, ST_REPAIR_TOKENS, k);
    s.repair_from += k;
    if (s.repair_from >= s.n_kv)
    {
        set_repair(e, s, false);
        if (!s.active && e->t_commit)
        {
            // the KV now equals a REBUILD: capture it (the cut turn skipped its capture)
            req_t * q = new req_t;
            q->internal = true;
            q->slot = i;
            q->id = s.id;
            q->phase = PH_RUN;
            s.active = q;
            {
                std::lock_guard<std::mutex> g(e->mu);
                e->n_commit++;
            }
            const commit_msg_t m = { q, COMMIT_TURN, 0, nullptr };
            qml_topic_publish(e->t_commit, q->id.hash, &m, sizeof m, -1);
        }
    }
}

//------------------------------------------------------------
//Func : kn_forget
//--knowledge-query history: the session's last question that selected reference data goes (session deleted, turns
//forgotten or cut), so a later follow-up does not select with a question the conversation no longer holds
//  in: e — engine; hash — the session's identity hash
// out: none
//------------------------------------------------------------
void kn_forget(qml_engine * e, uint64_t hash)
{
    std::lock_guard<std::mutex> g(e->kn_mu);
    e->kn_last.erase(hash);
}
