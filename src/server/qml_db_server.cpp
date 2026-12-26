// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_db_server.cpp: qml_db_server.h. One thread claims questions, one writes answers: the engine's callbacks only hand
// an ended question over, they must not wait for the disk.

#include "server/qml_db_server.h"
#include "common/qml_common.h"
#include "model/tokenizer/qml_chat_spec.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "qml/qml_store.h"

#include <poll.h>
#include <sys/inotify.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace
{
const size_t  k_claim_max = 64;            // questions of one claim
const int     k_wait_ms = 50;              // a look without a wake-up
const int     k_default_tokens = 1024;     // max_tokens 0
const int     k_part_ms = 50;              // pieces of the running answers are written this often
const int64_t k_wanted_us = 200000;        // running questions looked up: does the asker still wait
const int64_t k_recover_us = 5000000;      // claims of processes that are gone

//------------------------------------------------------------
//Type : ask_t — one question while it runs
//------------------------------------------------------------
struct ask_t
{
    qml_db_server *   s = nullptr;
    qml_request_row_t row;
    uint64_t          req_id = 0;                     // under mu; 0 = not submitted
    std::string       answer, reply, error;
    bool              ended = false;                  // handed to the writer (under mu)
    bool              written = false, done = false;  // under mu; freed when both
    bool              cancelled = false;              // claim thread
    bool              thinking = false;               // the prompt opens the reasoning of this answer
    std::mutex        text_mu;                        // answer of a question with stream = 1 while it grows
    int64_t           seq = 0;                        // writer thread: pieces written, their bytes
    size_t            sent = 0;
};
} // namespace

struct qml_db_server
{
    qml_engine_t *          e = nullptr;
    qml_store_t *           store = nullptr;
    std::string             r_open, r_close;          // reasoning markers of the model
    bool                    gen_think = false;        // the generation prompt opens the reasoning
    int                     watch = -1;               // inotify of the store directory, -1 = looks only
    std::atomic<bool>       stop { false };
    std::thread             claim_th, write_th;
    std::mutex              mu;
    std::condition_variable cv;
    std::vector<ask_t *>    out;                      // ended, not written yet (under mu)
    std::set<ask_t *>       live;                     // not freed yet (under mu)
    size_t                  streams = 0;              // those of live with stream = 1 (under mu)
    bool                    begun = false;            // an answer has its first text (under mu)
};

namespace
{
//------------------------------------------------------------
//Func : now_us
//  in: none
// out: monotonic clock
//------------------------------------------------------------
int64_t now_us()
{
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return QML_CAST(int64_t, t.tv_sec) * 1000000 + t.tv_nsec / 1000;
}

//------------------------------------------------------------
//Func : ask_free
//  in: a — question that is written and done, its server's mu held
// out: none
//------------------------------------------------------------
void ask_free(ask_t * a)
{
    a->s->live.erase(a);
    a->s->streams -= a->row.stream;
    delete a;
}

//------------------------------------------------------------
//Func : reply_of
//the answer without its reasoning
//  in: a — question; text — what the model wrote so far
// out: the reply
//------------------------------------------------------------
std::string reply_of(const ask_t * a, std::string text)
{
    const qml_db_server * s = a->s;
    if (a->thinking && text.find(s->r_open) == std::string::npos)
        text.insert(0, s->r_open);                        // only the closing marker is in the text
    std::string reply, reasoning;
    qml_chat_answer_split(text.data(), text.size(), reply, reasoning, s->r_open.c_str(), s->r_close.c_str());
    return reply;
}

//------------------------------------------------------------
//Func : marker_tail
//  in: s — server; t — reply so far
// out: bytes at its end that may be the beginning of a reasoning marker
//------------------------------------------------------------
size_t marker_tail(const qml_db_server * s, const std::string & t)
{
    size_t keep = 0;
    for (const std::string * m : { &s->r_open, &s->r_close })
        for (size_t k = std::min(m->size() - 1, t.size()); k > keep; k--)
            if (t.compare(t.size() - k, k, *m, 0, k) == 0)
                keep = k;
    return keep;
}

//------------------------------------------------------------
//Func : ask_end
//hands an ended question to the writer
//  in: a — question; res — result (NULL: it did not start, error set)
// out: none
//------------------------------------------------------------
void ask_end(ask_t * a, const qml_result_t * res)
{
    qml_db_server * s = a->s;
    if (res)
    {
        a->row.result = res->status;
        if (res->id.session_id[0])
            snprintf(a->row.session_id, sizeof a->row.session_id, "%s", res->id.session_id);
        a->row.n_prompt = res->n_prompt, a->row.n_generated = res->n_generated, a->row.n_restored = res->n_restored;
        a->row.n_archived = res->n_archived, a->row.n_injected = res->n_injected;
        a->reply = reply_of(a, a->answer);
        if (res->status == QML_OK && res->finish == QML_FINISH_CANCELLED)
            a->row.result = QML_ERR_CANCELLED, a->error = "the answer was cancelled";     // its beginning is in the session
        else if (res->status != QML_OK)
            a->error = qml_status_str(QML_CAST(qml_status_t, res->status));
    }
    std::lock_guard<std::mutex> g(s->mu);
    a->ended = true;
    s->out.push_back(a);
    s->cv.notify_all();
}

//------------------------------------------------------------
//Func : ask_start
//submits a claimed question as a chat request of its user; it does not wait
//  in: s — server; row, text — question
// out: none
//------------------------------------------------------------
void ask_start(qml_db_server * s, const qml_request_row_t & row, const std::string & text)
{
    ask_t * a = new ask_t;
    a->s = s;
    a->row = row;
    a->thinking = s->gen_think && !(row.think == 1 && *qml_engine_think_off(s->e));
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->live.insert(a);
        s->streams += row.stream;
    }
    qml_request_t q;
    memset(&q, 0, sizeof q);
    qml_status_t st = QML_OK;
    if (!row.tenant_id[0] || !row.user_id[0] || text.empty())
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG), "tenant, user and text must not be empty");
    if (st == QML_OK && row.session_id[0])
        st = qml_identity_set(&q.id, row.tenant_id, row.user_id, "", row.session_id);
    if (st == QML_OK)
    {
        q.who.role = QML_PRINCIPAL_USER;
        for (char * d : { q.who.tenant_id, q.id.tenant_id })
            snprintf(d, QML_TENANT_ID_MAX, "%s", row.tenant_id);
        for (char * d : { q.who.user_id, q.id.user_id })
            snprintf(d, QML_USER_ID_MAX, "%s", row.user_id);
        q.user_text = text.c_str();
        q.sampling.temperature = std::min(2.0f, std::max(0.0f, row.temperature)), q.sampling.top_p = 1.0f, q.sampling.repeat_penalty = 1.0f;
        q.sampling.seed = QML_CAST(decltype(q.sampling.seed), now_us());
        q.sampling.n_predict = row.max_tokens > 0 ? row.max_tokens : k_default_tokens;
        q.think = row.think <= 2 ? row.think : 0;
        q.rig_off = row.rig_off ? 1 : 0;
        q.render_control = 1;                             // reasoning markers can be control tokens
        q.user = a;
        q.on_token = [](void * u, int32_t, const char * piece, size_t n) -> int {
            ask_t * x = QML_PTR_CAST(ask_t *, u);
            if (!x->row.stream)
            {
                x->answer.append(piece, n);
                return 0;
            }
            bool first;
            {
                std::lock_guard<std::mutex> g(x->text_mu);
                first = x->answer.empty();
                x->answer.append(piece, n);
            }
            if (first)                                    // the first text does not wait for the next look
            {
                std::lock_guard<std::mutex> g(x->s->mu);
                x->s->begun = true;
                x->s->cv.notify_all();
            }
            return 0;
        };
        q.on_reply = [](void * u, const qml_result_t * res) { ask_end(QML_PTR_CAST(ask_t *, u), res); };
        q.on_done = [](void * u, const qml_result_t * res) {
            ask_t * x = QML_PTR_CAST(ask_t *, u);
            qml_db_server * sv = x->s;
            bool ended;
            {
                std::lock_guard<std::mutex> g(sv->mu);
                ended = x->ended;
            }
            if (!ended)
                ask_end(x, res);
            std::lock_guard<std::mutex> g(sv->mu);
            x->done = true;
            if (x->written)
                ask_free(x);
            sv->cv.notify_all();
        };
        uint64_t id = 0;
        st = qml_engine_submit_async(s->e, &q, &id, nullptr);
        std::lock_guard<std::mutex> g(s->mu);
        if (st == QML_OK && s->live.count(a))             // it can have ended already
            a->req_id = id;
    }
    if (st != QML_OK)
    {
        a->row.result = st;
        a->error = std::string(qml_status_str(st)) + ": " + qml_last_error_detail();
        a->done = true;                                   // no callback follows
        ask_end(a, nullptr);
    }
}

//------------------------------------------------------------
//Func : cancel_unwanted
//cancels running questions whose asker removed the row (all = 1: every running one)
//  in: s — server; all
// out: none
//------------------------------------------------------------
void cancel_unwanted(qml_db_server * s, bool all)
{
    std::vector<std::pair<uint64_t, int64_t>> run;
    {
        std::lock_guard<std::mutex> g(s->mu);
        for (const ask_t * a : s->live)
            if (a->req_id && !a->ended && !a->cancelled)
                run.push_back({ a->req_id, a->row.cmd_id });
    }
    std::set<uint64_t> gone;
    for (const auto & r : run)
        if (all || s->store->ops->request_wanted(s->store, r.second) == QML_ERR_NOT_FOUND)
        {
            qml_engine_cancel(s->e, r.first);
            gone.insert(r.first);
        }
    std::lock_guard<std::mutex> g(s->mu);
    for (ask_t * a : s->live)
        if (gone.count(a->req_id))
            a->cancelled = true;
}

//------------------------------------------------------------
//Func : claim_main
//claim thread
//  in: s — server
// out: none
//------------------------------------------------------------
void claim_main(qml_db_server * s)
{
    const int32_t pid = getpid();
    std::vector<qml_request_row_t> rows(k_claim_max);
    std::vector<char *> text(k_claim_max);
    int64_t wanted = now_us(), recovered = wanted;
    while (!s->stop.load())
    {
        bool woken = false;
        pollfd pf = { s->watch, POLLIN, 0 };
        const qml_status_t w = s->watch < 0 ? s->store->ops->request_wait(s->store, k_wait_ms) : QML_OK;
        if (w == QML_ERR_UNSUPPORTED)
            usleep(2000);
        else if (s->watch < 0)
        {
        }
        else if (poll(&pf, 1, k_wait_ms) > 0)
        {
            char buf[4096];
            while (read(s->watch, buf, sizeof buf) > 0)
            {
            }
            woken = true;
        }
        // the wake-up is the write to the log file, seen a moment before the row can be read: looked again after 1 ms
        for (int look = 0; look < (woken ? 2 : 1) && !s->stop.load(); look++)
        {
            if (look)
                usleep(1000);
            size_t n = 0;
            while (!s->stop.load() && s->store->ops->request_claim(s->store, pid, k_claim_max, rows.data(), text.data(), &n) == QML_OK)
            {
                look = 1;
                for (size_t k = 0; k < n; k++)
                {
                    ask_start(s, rows[k], text[k]);
                    free(text[k]);
                }
            }
        }
        const int64_t now = now_us();
        if (now - wanted >= k_wanted_us)
        {
            wanted = now;
            cancel_unwanted(s, false);
        }
        if (now - recovered >= k_recover_us)
        {
            recovered = now;
            s->store->ops->request_recover(s->store, pid, 0);
        }
    }
}

//------------------------------------------------------------
//Func : write_parts
//the new text of answers with stream = 1, one transaction for all of them (writer thread, which alone lets them be freed)
//  in: s — server; run — answers still growing; ended — answers with their reply
// out: none
//------------------------------------------------------------
void write_parts(qml_db_server * s, const std::vector<ask_t *> & run, const std::vector<ask_t *> & ended)
{
    std::vector<ask_t *> who;
    std::vector<std::string> piece;
    const auto add = [&](ask_t * a, const std::string & reply, size_t end) {
        if (end > a->sent)
            who.push_back(a), piece.push_back(reply.substr(a->sent, end - a->sent));
    };
    for (ask_t * a : run)
    {
        std::string t;
        {
            std::lock_guard<std::mutex> g(a->text_mu);
            t = a->answer;
        }
        t = reply_of(a, std::move(t));
        add(a, t, t.size() - marker_tail(s, t));
    }
    for (ask_t * a : ended)
        if (a->row.stream)
            add(a, a->reply, a->reply.size());
    if (who.empty())
        return;
    std::vector<int64_t> id, seq;
    std::vector<const char *> text;
    for (size_t k = 0; k < who.size(); k++)
        id.push_back(who[k]->row.cmd_id), seq.push_back(who[k]->seq + 1), text.push_back(piece[k].c_str());
    if (s->store->ops->request_parts(s->store, id.data(), seq.data(), text.data(), who.size()) != QML_OK)
    {
        qml_log(QML_LOG_WARN, "server", "database interface: pieces of %zu answers not written: %s", who.size(), qml_last_error_detail());
        return;                                           // a later call writes them
    }
    for (size_t k = 0; k < who.size(); k++)
        who[k]->seq++, who[k]->sent += piece[k].size();
}

//------------------------------------------------------------
//Func : write_main
//writer thread: answers that ended together share one transaction, and so do the pieces of those still running; ends when
//stopped and nothing runs
//  in: s — server
// out: none
//------------------------------------------------------------
void write_main(qml_db_server * s)
{
    std::unique_lock<std::mutex> g(s->mu);
    for (;;)
    {
        const auto due = [&] { return !s->out.empty() || s->begun || (s->stop.load() && s->live.empty()); };
        if (s->streams)
            s->cv.wait_for(g, std::chrono::milliseconds(k_part_ms), due);
        else
            s->cv.wait(g, [&] { return due() || s->streams; });
        if (s->begun)                                     // answers of one engine step begin together
        {
            g.unlock();
            usleep(1000);
            g.lock();
            s->begun = false;
        }
        if (s->stop.load() && s->live.empty() && s->out.empty())
            return;
        std::vector<ask_t *> all, run;
        all.swap(s->out);
        if (s->streams)
            for (ask_t * a : s->live)
                if (a->row.stream && !a->ended)
                    run.push_back(a);
        g.unlock();
        write_parts(s, run, all);
        if (all.empty())
        {
            g.lock();
            continue;
        }
        std::vector<const qml_request_row_t *> rows;
        std::vector<const char *> reply, error;
        for (const ask_t * a : all)
            rows.push_back(&a->row), reply.push_back(a->reply.c_str()), error.push_back(a->error.c_str());
        if (s->store->ops->request_put(s->store, rows.data(), reply.data(), error.data(), all.size()) != QML_OK)
            qml_log(QML_LOG_WARN, "server", "database interface: %zu answers not written: %s", all.size(), qml_last_error_detail());
        g.lock();
        for (ask_t * a : all)
        {
            a->written = true;
            if (a->done)
                ask_free(a);
        }
    }
}
} // namespace

//------------------------------------------------------------
//Func : qml_db_server_create
//  in: e — engine; out (out) — server
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
extern "C" qml_status_t qml_db_server_create(qml_engine_t * e, qml_db_server_t ** out)
{
    *out = nullptr;
    qml_store_t * store = qml_engine_store(e);
    const qml_status_t r = store->ops->request_recover(store, getpid(), 1);
    if (r != QML_OK)
        return r;
    qml_db_server * s = new qml_db_server;
    s->e = e;
    s->store = store;
    s->r_open = "<think>", s->r_close = "</think>";
    const qml_model_base_t * m = qml_engine_model(e);
    const char * t = m && m->ops->chat_template ? m->ops->chat_template(QML_CONST_CAST(qml_model_base_t *, m)) : nullptr;
    const qml_chat_reasoning_t * rr = qml_chat_reasoning_of(qml_engine_chat(e), t);
    if (rr && rr->style != "harmony")
        s->r_open = rr->open, s->r_close = rr->close;
    s->gen_think = rr && rr->style == "think" && qml_engine_gen_think(e) != 0;
    std::string dir = store->params.sqlite.path;
    const size_t c = dir.rfind('/');
    dir = c == std::string::npos ? "." : dir.substr(0, c + 1);
    if (store->params.profile == QML_STORE_LOCAL)             // the others wake by request_wait
        s->watch = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (s->watch >= 0 && inotify_add_watch(s->watch, dir.c_str(), IN_MODIFY | IN_CREATE) < 0)
    {
        close(s->watch);
        s->watch = -1;
    }
    s->write_th = std::thread(write_main, s);
    s->claim_th = std::thread(claim_main, s);
    *out = s;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_db_server_destroy
//  in: s — server
// out: none
//------------------------------------------------------------
extern "C" void qml_db_server_destroy(qml_db_server_t * s)
{
    if (!s)
        return;
    s->stop.store(true);
    s->claim_th.join();
    cancel_unwanted(s, true);
    {
        std::lock_guard<std::mutex> g(s->mu);
    }
    s->cv.notify_all();
    s->write_th.join();
    if (s->watch >= 0)
        close(s->watch);
    delete s;
}
