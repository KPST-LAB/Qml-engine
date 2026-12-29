// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_music.inc — the music API (POST /v1/audio/music, GET / DELETE /v1/audio/music/{id},
// GET /v1/audio/music/{id}/content) on a music model folder beside a video model's or a language model's server (qml_serve --music-model DIR;
// gen/qml_gen_music.h): jobs in memory in the shape of the video jobs, one worker that makes one piece at a time and never
// while the video worker or the image worker computes (qml_server.gpu_mu). The folder is opened at the first job and stays open.
// Included by qml_server.cpp.

namespace
{
constexpr size_t k_music_keep = 32;   // finished jobs kept (with their files); the oldest finished one goes first

//------------------------------------------------------------
//Func : music_json
//the Music object (under mj_mu)
//  in: j
// out: JSON text
//------------------------------------------------------------
std::string music_json(const mjob_t * j)
{
    std::string b = "{\"id\":\"" + j->id + "\",\"object\":\"music\",\"model\":\"ace-step-1.5\",\"status\":\"" + j->status + "\",\"progress\":" +
                    std::to_string(j->progress.load()) + ",\"created_at\":" + std::to_string(j->created_at) + ",\"completed_at\":" +
                    (j->completed_at ? std::to_string(j->completed_at) : std::string("null")) + ",\"seconds\":" + std::to_string(j->r.seconds) +
                    ",\"seed\":" + std::to_string(j->r.seed) + ",\"prompt\":";
    qml_json_escape(b, j->r.prompt.data(), j->r.prompt.size());
    if (!j->r.lyrics.empty())
    {
        b += ",\"lyrics\":";
        qml_json_escape(b, j->r.lyrics.data(), j->r.lyrics.size());
        b += ",\"vocal_language\":";
        qml_json_escape(b, j->r.language.data(), j->r.language.size());
    }
    if (!j->r.src.empty())
    {
        char t[96];
        snprintf(t, sizeof t, ",\"task_type\":\"repaint\",\"repainting_start\":%.9g,\"repainting_end\":%.9g", QML_CAST(double, j->r.start), QML_CAST(double, j->r.end));
        b += t;
    }
    b += ",\"error\":";
    if (j->status == "failed")
    {
        b += "{\"code\":\"generation_failed\",\"message\":";
        qml_json_escape(b, j->err.data(), j->err.size());
        b += "}";
    }
    else
        b += "null";
    return b + "}";
}

//------------------------------------------------------------
//Func : music_may_see
//  in: j; who
// out: true for the job's user, a tenant administrator of its tenant, a service or root
//------------------------------------------------------------
bool music_may_see(const mjob_t * j, const qml_principal_t & who)
{
    vjob_t v;
    v.tenant = j->tenant, v.user = j->user;
    return video_may_see(&v, who);
}

//------------------------------------------------------------
//Func : music_create
//POST /v1/audio/music: the request checked, a job queued; the Music object (status queued)
//  in: s; req; who
// out: none
//------------------------------------------------------------
void music_create(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * raw = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t jr;
    std::string err, bad;
    if (!qml_json_parse(raw ? raw : "", raw ? n : 0, &jr, &err) || jr.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    music_req_t r;
    uint32_t max_s = 0;
    music_limits(&max_s);
    auto num = [&](const char * key, double lo, double hi, double * out) {
        const qml_json_t * v = jr.get(key);
        if (!v || v->kind == qml_json_t::NUL)
            return false;
        if (v->kind != qml_json_t::NUM || v->num < lo || v->num > hi || v->num != std::floor(v->num))
            bad = std::string(key) + ": an integer " + std::to_string(QML_CAST(long long, lo)) + " .. " + std::to_string(QML_CAST(long long, hi));
        else
            *out = v->num;
        return bad.empty();
    };
    const qml_json_t * pm = jr.get("prompt"), * md = jr.get("model"), * rf = jr.get("response_format");
    // a part of an earlier piece made new, or the piece made longer: the names of the model's own API; the earlier piece's description, words
    // and language stand for those left out
    const qml_json_t * tt = jr.get("task_type"), * sa = jr.get("src_audio");
    const bool repaint = tt && tt->kind == qml_json_t::STR && tt->str == "repaint";
    if (tt && tt->kind != qml_json_t::NUL && !repaint && (tt->kind != qml_json_t::STR || tt->str != "text2music"))
        bad = "task_type: text2music or repaint";
    else if (!repaint && sa && sa->kind != qml_json_t::NUL)
        bad = "src_audio: with task_type repaint only";
    else if (pm && pm->kind == qml_json_t::STR && !pm->str.empty())
        r.prompt = pm->str;
    else if (!repaint || (pm && pm->kind != qml_json_t::NUL))
        bad = "prompt: a text";
    if (bad.empty() && md && md->kind == qml_json_t::STR && md->str != "ace-step-1.5")
        bad = "model: ace-step-1.5";
    if (bad.empty() && rf && (rf->kind != qml_json_t::STR || rf->str != "wav"))
        bad = "response_format: wav";
    // a song: the lyrics (section tags in brackets) and the language they are sung in, by the names of the model's own API
    const qml_json_t * ly = jr.get("lyrics"), * vl = jr.get("vocal_language");
    if (bad.empty() && ly && ly->kind != qml_json_t::NUL)
    {
        if (ly->kind != qml_json_t::STR)
            bad = "lyrics: a text";
        else
            r.lyrics = ly->str;
    }
    if (bad.empty() && vl && vl->kind != qml_json_t::NUL)
    {
        if (vl->kind != qml_json_t::STR || vl->str.size() > 8 || vl->str.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos)
            bad = "vocal_language: a language code such as ko, en, ja";
        else
            r.language = vl->str;
    }
    double v = 0;
    if (bad.empty() && num("seconds", 1, max_s, &v))
        r.seconds = QML_CAST(uint32_t, v);
    if (bad.empty() && repaint)
    {
        std::string wav, mime, why = "a data:audio/wav;base64 URL or base64 bytes";
        if (jr.get("seconds") && jr.get("seconds")->kind != qml_json_t::NUL)
            bad = "seconds: not with task_type repaint (repainting_end past the earlier piece makes it longer)";
        else if (sa && sa->kind == qml_json_t::STR && (data_url(sa->str, &wav, &mime) || (b64_decode(sa->str, &wav) && !wav.empty())))
            why = music_source(wav, r);
        if (bad.empty() && !why.empty())
            bad = "src_audio: " + why;
        const double len = r.seconds;
        double lo = 0, hi = -1;
        for (const auto & [key, to] : { std::pair<const char *, double *>{ "repainting_start", &lo }, { "repainting_end", &hi } })
            if (const qml_json_t * x = jr.get(key); x && x->kind != qml_json_t::NUL && bad.empty())
            {
                if (x->kind != qml_json_t::NUM || !std::isfinite(x->num))
                    bad = std::string(key) + ": seconds";
                else
                    *to = x->num;
            }
        if (hi < 0)
            hi = len;                                        // as the model's own API: -1 is the end of the piece
        if (bad.empty() && (lo < 0 || lo > len || hi > max_s || hi - lo < 1))
            bad = "repainting_start, repainting_end: at least 1 second, start 0 .. " + std::to_string(QML_CAST(uint32_t, len)) + " (the earlier piece's length), end at most " +
                  std::to_string(max_s);
        if (bad.empty())
        {
            if (hi > len)
                hi = std::ceil(hi), r.seconds = QML_CAST(uint32_t, hi);
            r.start = QML_CAST(float, lo), r.end = QML_CAST(float, hi);
        }
    }
    if (bad.empty() && num("num_inference_steps", 1, 200, &v))
        r.steps = QML_CAST(uint32_t, v);
    if (bad.empty() && num("seed", 0, 9007199254740992.0, &v))
        r.seed = QML_CAST(uint64_t, v);
    else if (bad.empty())
        r.seed = std::random_device{}() | (QML_CAST(uint64_t, std::random_device{}() & 0x1FFFFF) << 32);
    if (!bad.empty())
        return send_error(req, 400, bad, "invalid_request_error");
    mjob_t * j = new mjob_t;
    unsigned char rb[16];
    RAND_bytes(rb, sizeof rb);
    char hex[40];
    for (size_t i = 0; i < sizeof rb; i++)
        snprintf(hex + 2 * i, 3, "%02x", rb[i]);
    j->id = std::string("music_") + hex;
    j->tenant = who.tenant_id, j->user = who.user_id;
    j->r = r;
    j->created_at = time(nullptr);
    std::string out;
    {
        std::lock_guard<std::mutex> g(s->mj_mu);
        s->mjobs[j->id] = j;
        s->mj_order.push_back(j->id);
        s->mj_queue.push_back(j->id);
        out = music_json(j);
    }
    s->mj_cv.notify_one();
    qml_log(QML_LOG_INFO, "music", "%s queued: %u s, %u steps, seed %llu", j->id.c_str(), r.seconds, r.steps, QML_CAST(unsigned long long, r.seed));
    send_json(req, 200, out);
}

//------------------------------------------------------------
//Func : music_worker
//runs the queued jobs one at a time (the model opened at the first one)
//  in: s
// out: none
//------------------------------------------------------------
void music_worker(qml_server * s)
{
    for (;;)
    {
        mjob_t * j = nullptr;
        music_req_t r;
        {
            std::unique_lock<std::mutex> g(s->mj_mu);
            s->mj_cv.wait(g, [&] { return s->mj_stop || !s->mj_queue.empty(); });
            if (s->mj_stop)
                return;
            const std::string id = s->mj_queue.front();
            s->mj_queue.pop_front();
            j = s->mjobs[id];
            j->status = "in_progress";
            r = j->r;
        }
        std::string wav, why;
        double secs[3] = { 0, 0, 0 }, open_s = 0;
        auto t0 = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> gpu(s->gpu_mu);
            t0 = std::chrono::steady_clock::now();
            if (!s->music)
            {
                why = music_open(s->p.music_dir, s->p.music_device, &s->music);
                open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (why.empty())
                    qml_log(QML_LOG_INFO, "music", "%s opened in %.1f s", s->p.music_dir, open_s);
            }
            if (why.empty())
                why = music_generate(s->music, r, wav, nullptr, &j->progress, &j->stop, secs);
        }
        const double all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (j->stop.load())
        {
            qml_log(QML_LOG_INFO, "music", "%s deleted in work, stopped after %.1f s", j->id.c_str(), all);
            std::lock_guard<std::mutex> g(s->mj_mu);
            delete j;
            continue;
        }
        {
            std::lock_guard<std::mutex> g(s->mj_mu);
            j->completed_at = time(nullptr);
            j->status = why.empty() ? "completed" : "failed";
            j->err = why;
            j->wav.swap(wav);
            size_t done = 0;
            for (const std::string & id : s->mj_order)
                done += s->mjobs[id]->status == "completed" || s->mjobs[id]->status == "failed";
            for (auto it = s->mj_order.begin(); done > k_music_keep && it != s->mj_order.end();)
            {
                mjob_t * x = s->mjobs[*it];
                if (x->status == "completed" || x->status == "failed")
                {
                    s->mjobs.erase(*it);
                    delete x;
                    it = s->mj_order.erase(it);
                    done--;
                }
                else
                    ++it;
            }
        }
        if (why.empty())
            qml_log(QML_LOG_INFO, "music", "%s done in %.1f s: condition %.2f s, sampling %.1f s, decode %.2f s; %zu bytes", j->id.c_str(), all, secs[0], secs[1],
                    secs[2], j->wav.size());
        else
            qml_log(QML_LOG_WARN, "music", "%s failed: %s", j->id.c_str(), why.c_str());
    }
}

//------------------------------------------------------------
//Func : handle_music
//the music API; sub — the path after QML_API_QML_MUSIC
//  in: s; req; who; sub; cmd
// out: none
//------------------------------------------------------------
void handle_music(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & sub, evhttp_cmd_type cmd)
{
    if (!s->p.music_dir[0])
        return send_error(req, 404, "this server has no music model (qml_serve --music-model)", "invalid_request_error");
    if (sub.empty() || sub == "/")
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        return music_create(s, req, who);
    }
    std::string id = sub.substr(1), tail;
    if (const size_t sl = id.find('/'); sl != std::string::npos)
        tail = id.substr(sl), id.resize(sl);
    std::unique_lock<std::mutex> g(s->mj_mu);
    auto it = s->mjobs.find(id);
    if (it == s->mjobs.end() || !music_may_see(it->second, who))
    {
        g.unlock();
        return send_error(req, 404, "no music " + id, "invalid_request_error");
    }
    mjob_t * j = it->second;
    if (tail.empty() && cmd == EVHTTP_REQ_GET)
    {
        const std::string b = music_json(j);
        g.unlock();
        return send_json(req, 200, b);
    }
    if (tail.empty() && cmd == EVHTTP_REQ_DELETE)
    {
        const bool work = j->status == "in_progress";
        if (work)
            j->stop.store(true);                             // the worker ends it at the next step and frees it
        s->mj_queue.erase(std::remove(s->mj_queue.begin(), s->mj_queue.end(), id), s->mj_queue.end());
        s->mj_order.erase(std::remove(s->mj_order.begin(), s->mj_order.end(), id), s->mj_order.end());
        s->mjobs.erase(it);
        if (!work)
            delete j;
        g.unlock();
        return send_json(req, 200, "{\"id\":\"" + id + "\",\"object\":\"music.deleted\",\"deleted\":true}");
    }
    if (tail == "/content" && cmd == EVHTTP_REQ_GET)
    {
        if (j->status != "completed")
        {
            const std::string st = j->status;
            g.unlock();
            return send_error(req, 409, "music " + id + " is " + st + ", not completed", "invalid_request_error");
        }
        const char * rg = evhttp_find_header(evhttp_request_get_input_headers(req), "Range");
        unsigned long long lo = 0, hi = 0;
        int end = 0;
        const size_t n = j->wav.size();
        if (rg && sscanf(rg, "bytes=%llu-%llu%n", &lo, &hi, &end) == 2 && !rg[end] && lo <= hi && lo < n)
        {
            // one part "bytes=FIRST-LAST" (a line that loses long replies reads the piece in parts); other forms get the whole file
            hi = std::min<unsigned long long>(hi, n - 1);
            const std::string part = j->wav.substr(lo, hi - lo + 1);
            g.unlock();
            const std::string cr = "bytes " + std::to_string(lo) + "-" + std::to_string(hi) + "/" + std::to_string(n);
            evkeyvalq * out = evhttp_request_get_output_headers(req);
            evhttp_add_header(out, "Content-Type", "audio/wav");
            evhttp_add_header(out, "Content-Range", cr.c_str());
            evbuffer * eb = evbuffer_new();
            evbuffer_add(eb, part.data(), part.size());
            evhttp_send_reply(req, 206, "Partial Content", eb);
            evbuffer_free(eb);
            return;
        }
        const std::string wav = j->wav;
        g.unlock();
        return send_text(req, "audio/wav", wav);
    }
    g.unlock();
    return send_error(req, 405, "GET or DELETE /v1/audio/music/{id}, GET /v1/audio/music/{id}/content", "invalid_request_error");
}
} // namespace
