// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_video.inc — OpenAI's Videos API (POST /v1/videos, GET /v1/videos, GET / DELETE /v1/videos/{id},
// GET /v1/videos/{id}/content) on a video model folder (gen/qml_gen_video.h): jobs in memory, one worker that runs
// them in order. Request fields: OpenAI's (prompt, model, seconds, size; input_reference: a multipart image file, repeated for several,
// taken by a MiniMax-H3 folder with transformer_ref/ as ref2va references, refused by text-to-video-only models; QML's first_frame /
// last_frame: multipart image files a MiniMax-H3 video starts / ends on, fl2va keyframes) and
// vLLM-Omni's for the same API (negative_prompt, seed, num_inference_steps, num_frames, fps, width, height); JSON or
// multipart/form-data bodies. Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

constexpr size_t k_video_keep = 64;   // finished jobs kept (with their files); the oldest finished one goes first

//------------------------------------------------------------
//Func : video_json
//the Video object of OpenAI's API (under vj_mu)
//  in: s; j
// out: JSON text
//------------------------------------------------------------
std::string video_json(const qml_server * s, const vjob_t * j)
{
    std::string b = "{\"id\":\"" + j->id + "\",\"object\":\"video\",\"model\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    b += ",\"status\":\"" + j->status + "\",\"progress\":" + std::to_string(j->progress.load()) + ",\"created_at\":" + std::to_string(j->created_at) +
         ",\"completed_at\":" + (j->completed_at ? std::to_string(j->completed_at) : std::string("null")) + ",\"expires_at\":null,\"size\":\"" +
         std::to_string(j->r.width) + "x" + std::to_string(j->r.height) + "\",\"seconds\":";
    char sec[32];
    snprintf(sec, sizeof sec, "%g", static_cast<double>(j->r.frames - 1) / j->r.fps);
    qml_json_escape(b, sec, strlen(sec));
    b += ",\"prompt\":";
    qml_json_escape(b, j->r.prompt.data(), j->r.prompt.size());
    b += ",\"remixed_from_video_id\":null,\"error\":";
    if (j->status == "failed")
    {
        b += "{\"code\":\"generation_failed\",\"message\":";
        qml_json_escape(b, j->err.data(), j->err.size());
        b += "}";
    }
    else
        b += "null";
    // where the job is (appended 2026-12-12): stage queued | prepare (the model of the request's kind, the text) | sampling |
    // decode | encode | done | failed; step of steps while sampling (from the progress 10 .. 80 the sampler writes per step)
    const uint32_t p = j->progress.load(), passes = j->r.steps > 1 ? j->r.steps - 1 : 1;
    const char * stage = j->status == "queued" ? "queued" : j->status == "completed" ? "done" : j->status == "failed" ? "failed" :
                         p < 10 ? "prepare" : p < 80 ? "sampling" : p < 92 ? "decode" : "encode";
    const uint32_t step = j->status == "completed" || (j->status == "in_progress" && p >= 80) ? passes :
                          j->status == "in_progress" && p >= 10 ? std::min(passes, ((p - 10) * passes + 69) / 70) : 0;
    b += std::string(",\"stage\":\"") + stage + "\",\"step\":" + std::to_string(step) + ",\"steps\":" + std::to_string(passes);
    return b + "}";
}

//------------------------------------------------------------
//Func : video_may_see
//  in: j; who
// out: true for the job's user, a tenant administrator of its tenant, a service or root
//------------------------------------------------------------
bool video_may_see(const vjob_t * j, const qml_principal_t & who)
{
    if (who.role == QML_PRINCIPAL_ROOT || who.role == QML_PRINCIPAL_SERVICE)
        return true;
    return j->tenant == who.tenant_id && (j->user == who.user_id || who.role == QML_PRINCIPAL_TENANT);
}

//------------------------------------------------------------
//Func : form_fields
//the parts of a multipart/form-data body: field name -> value, and the names of file parts (with their bytes when data is given)
//  in: body; type — Content-Type with the boundary; fields (out); files (out); data (out, or NULL) — each file part's bytes
// out: false without a boundary
//------------------------------------------------------------
bool form_fields(const std::string & body, const std::string & type, std::map<std::string, std::string> * fields, std::vector<std::string> * files,
                 std::vector<std::string> * data = nullptr)
{
    const size_t bp = type.find("boundary=");
    if (bp == std::string::npos)
        return false;
    std::string bd = type.substr(bp + 9);
    if (!bd.empty() && bd[0] == '"')
        bd = bd.substr(1, bd.find('"', 1) - 1);
    if (const size_t semi = bd.find(';'); semi != std::string::npos)
        bd.resize(semi);
    const std::string delim = "--" + bd;
    size_t p = body.find(delim);
    while (p != std::string::npos)
    {
        const size_t h0 = p + delim.size() + 2;
        const size_t h1 = body.find("\r\n\r\n", h0);
        if (h1 == std::string::npos)
            break;
        const size_t next = body.find("\r\n" + delim, h1 + 4);
        if (next == std::string::npos)
            break;
        const std::string hdrs = body.substr(h0, h1 - h0);
        const size_t nm = hdrs.find("name=\"");
        if (nm != std::string::npos)
        {
            const std::string name = hdrs.substr(nm + 6, hdrs.find('"', nm + 6) - nm - 6);
            if (hdrs.find("filename=") != std::string::npos)
            {
                files->push_back(name);
                if (data)
                    data->push_back(body.substr(h1 + 4, next - h1 - 4));
            }
            else
                (*fields)[name] = body.substr(h1 + 4, next - h1 - 4);
        }
        p = next + 2;
    }
    return true;
}

//------------------------------------------------------------
//Func : video_create
//POST /v1/videos: the request checked and filled, a job queued; the Video object (status queued)
//  in: s; req; who
// out: none
//------------------------------------------------------------
void video_create(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * raw = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    const std::string body(raw ? raw : "", raw ? n : 0);
    const std::string type = header(req, "Content-Type");
    // the fields as text, from JSON or a form
    std::map<std::string, std::string> f;
    std::vector<std::string> files, fdata;
    if (type.compare(0, 19, "multipart/form-data") == 0)
    {
        if (!form_fields(body, type, &f, &files, &fdata))
            return send_error(req, 400, "multipart/form-data without a boundary", "invalid_request_error");
    }
    else
    {
        qml_json_t j;
        std::string err;
        if (!qml_json_parse(body.data(), body.size(), &j, &err) || j.kind != qml_json_t::OBJ)
            return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
        for (const auto & kv : j.obj)
        {
            if (kv.second.kind == qml_json_t::STR)
                f[kv.first] = kv.second.str;
            else if (kv.second.kind == qml_json_t::NUM)
            {
                char b[64];
                snprintf(b, sizeof b, "%.17g", kv.second.num);
                f[kv.first] = b;
            }
            else if (kv.second.kind != qml_json_t::NUL)
                files.push_back(kv.first);                     // objects: input_reference and the like
        }
    }
    // reference images: input_reference file parts, in order (JSON has no file: a multipart request carries them)
    std::vector<std::string> images;
    for (size_t i = 0; i < files.size(); i++)
        if (files[i] == "input_reference")
        {
            if (i >= fdata.size())
                return send_error(req, 400, "input_reference: send the image as a multipart/form-data file", "invalid_request_error");
            images.push_back(fdata[i]);
        }
        else if (files[i] == "input_references")
            return send_error(req, 400, "input_references: repeat input_reference for several images", "invalid_request_error");
    // keyframes: first_frame / last_frame file parts (one each)
    std::string first_frame, last_frame;
    for (size_t i = 0; i < files.size(); i++)
        if (files[i] == "first_frame" || files[i] == "last_frame")
        {
            std::string & k = files[i] == "first_frame" ? first_frame : last_frame;
            if (i >= fdata.size() || !k.empty())
                return send_error(req, 400, files[i] + ": one multipart/form-data image file", "invalid_request_error");
            k = fdata[i];
        }
    if (f.count("first_frame") || f.count("last_frame"))
        return send_error(req, 400, "first_frame / last_frame: send the image as a multipart/form-data file", "invalid_request_error");
    if (f.count("input_reference"))
        return send_error(req, 400, "input_reference: send the image as a multipart/form-data file", "invalid_request_error");
    // model (appended 2026-12-12): minimax-h3-fl2va — no reference images; minimax-h3-ref2va — with them; other values as before
    {
        size_t refs = 0;
        for (const std::string & x : files)
            refs += x == "input_reference";
        auto mv = f.find("model");
        if (mv != f.end() && mv->second == "minimax-h3-ref2va" && !refs)
            return send_error(req, 400, "model minimax-h3-ref2va: with input_reference image files (1 to 9)", "invalid_request_error");
        if (mv != f.end() && mv->second == "minimax-h3-fl2va" && refs)
            return send_error(req, 400, "model minimax-h3-fl2va: without input_reference (minimax-h3-ref2va takes reference images)", "invalid_request_error");
    }
    const auto num = [&](const char * k, double lo, double hi, double * out) -> std::string {
        auto it = f.find(k);
        if (it == f.end() || it->second.empty())
            return "";
        char * end = nullptr;
        const double v = strtod(it->second.c_str(), &end);
        if (!end || *end || !(v >= lo && v <= hi))
            return std::string(k) + ": a number from " + std::to_string(static_cast<long long>(lo)) + " to " + std::to_string(static_cast<long long>(hi));
        *out = v;
        return "";
    };
    video_req_t r;
    r.prompt = f["prompt"];
    r.images.swap(images);
    r.first_frame.swap(first_frame), r.last_frame.swap(last_frame);
    if (r.prompt.empty())
        return send_error(req, 400, "prompt: required", "invalid_request_error");
    r.negative = f["negative_prompt"];
    double v = 0, sec = 0;
    std::string why;
    if (why.empty() && (why = num("width", 0, 4096, &v)).empty() && v > 0)
        r.width = static_cast<uint32_t>(v), v = 0;
    if (why.empty() && (why = num("height", 0, 4096, &v)).empty() && v > 0)
        r.height = static_cast<uint32_t>(v), v = 0;
    if (why.empty() && (why = num("num_frames", 0, 10000, &v)).empty() && v > 0)
        r.frames = static_cast<uint32_t>(v), v = 0;
    if (why.empty() && (why = num("fps", 0, 60, &v)).empty() && v > 0)
        r.fps = static_cast<uint32_t>(v), v = 0;
    if (why.empty() && (why = num("num_inference_steps", 0, 100, &v)).empty() && v > 0)
        r.steps = static_cast<uint32_t>(v), v = 0;
    if (why.empty())
        why = num("seconds", 0, 600, &sec);
    if (!why.empty())
        return send_error(req, 400, why, "invalid_request_error");
    if (f.count("seed") && !f["seed"].empty())
        r.seed = strtoull(f["seed"].c_str(), nullptr, 10);
    else
    {
        std::random_device rd;
        r.seed = (static_cast<uint64_t>(rd()) << 32) ^ rd();
    }
    if (f.count("size") && !f["size"].empty())
    {
        unsigned w = 0, h = 0;
        char x = 0;
        if (sscanf(f["size"].c_str(), "%u%c%u", &w, &x, &h) != 3 || (x != 'x' && x != 'X'))
            return send_error(req, 400, "size: WIDTHxHEIGHT (Wan2.2 832x480, MiniMax-H3 1344x768)", "invalid_request_error");
        r.width = w, r.height = h;
    }
    // seconds to frames at the model's frame rate and frame grid (video_fill)
    r.seconds = sec;
    why = video_fill(s->video, r);
    if (!why.empty())
        return send_error(req, 400, why, "invalid_request_error");
    vjob_t * j = new vjob_t;
    unsigned char rb[16];
    RAND_bytes(rb, sizeof rb);
    char hex[40];
    for (size_t i = 0; i < sizeof rb; i++)
        snprintf(hex + 2 * i, 3, "%02x", rb[i]);
    j->id = std::string("video_") + hex;
    j->tenant = who.tenant_id, j->user = who.user_id;
    j->r = r;
    j->created_at = time(nullptr);
    std::string out;
    {
        std::lock_guard<std::mutex> g(s->vj_mu);
        s->vjobs[j->id] = j;
        s->vj_order.push_back(j->id);
        s->vj_queue.push_back(j->id);
        out = video_json(s, j);
    }
    s->vj_cv.notify_one();
    qml_log(QML_LOG_INFO, "video", "%s queued: %ux%u, %u frames, %u steps, seed %llu", j->id.c_str(), r.width, r.height, r.frames, r.steps,
            static_cast<unsigned long long>(r.seed));
    send_json(req, 200, out);
}

//------------------------------------------------------------
//Func : video_worker
//runs the queued jobs one at a time on the video model
//  in: s
// out: none
//------------------------------------------------------------
void video_worker(qml_server * s)
{
    for (;;)
    {
        vjob_t * j = nullptr;
        video_req_t r;
        {
            std::unique_lock<std::mutex> g(s->vj_mu);
            s->vj_cv.wait(g, [&] { return s->vj_stop || !s->vj_queue.empty(); });
            if (s->vj_stop)
                return;
            const std::string id = s->vj_queue.front();
            s->vj_queue.pop_front();
            j = s->vjobs[id];
            j->status = "in_progress";
            r = j->r;
        }
        std::string mp4, times;
        const auto t0 = std::chrono::steady_clock::now();
        std::string why;
        {
            std::lock_guard<std::mutex> gpu(s->gpu_mu);   // not while the image worker makes a picture
            why = video_make(s->video, r, mp4, &j->progress, &times, &j->stop);
        }
        const double all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (j->stop.load())
        {
            // deleted while in work (handle_videos took it out of the lists): nothing kept
            qml_log(QML_LOG_INFO, "video", "%s deleted in work, stopped after %.1f s", j->id.c_str(), all);
            std::lock_guard<std::mutex> g(s->vj_mu);
            delete j;
            continue;
        }
        {
            std::lock_guard<std::mutex> g(s->vj_mu);
            j->completed_at = time(nullptr);
            j->status = why.empty() ? "completed" : "failed";
            j->err = why;
            j->mp4.swap(mp4);
            // finished jobs beyond k_video_keep: the oldest finished one goes
            size_t done = 0;
            for (const std::string & id : s->vj_order)
                done += s->vjobs[id]->status == "completed" || s->vjobs[id]->status == "failed";
            for (auto it = s->vj_order.begin(); done > k_video_keep && it != s->vj_order.end();)
            {
                vjob_t * x = s->vjobs[*it];
                if (x->status == "completed" || x->status == "failed")
                {
                    s->vjobs.erase(*it);
                    delete x;
                    it = s->vj_order.erase(it);
                    done--;
                }
                else
                    ++it;
            }
        }
        if (why.empty())
            qml_log(QML_LOG_INFO, "video", "%s done in %.1f s: %s; %zu bytes", j->id.c_str(), all, times.c_str(), j->mp4.size());
        else
            qml_log(QML_LOG_WARN, "video", "%s failed: %s", j->id.c_str(), why.c_str());
    }
}

//------------------------------------------------------------
//Func : handle_videos
//the Videos API; sub — the path after QML_API_OAI_VIDEOS
//  in: s; req; who; sub; cmd
// out: none
//------------------------------------------------------------
void handle_videos(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & sub, evhttp_cmd_type cmd)
{
    if (!s->video)
        return send_error(req, 404, "this server's model makes no videos", "invalid_request_error");
    if (sub.empty() || sub == "/")
    {
        if (cmd == EVHTTP_REQ_POST)
            return video_create(s, req, who);
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET or POST", "invalid_request_error");
        // list: newest first unless order=asc, after an id, limit (default 20, up to 100)
        std::string after, order = "desc";
        uint64_t limit = 20;
        const evhttp_uri * u = evhttp_request_get_evhttp_uri(req);
        if (const char * q = u ? evhttp_uri_get_query(u) : nullptr)
        {
            evkeyvalq kv;
            if (evhttp_parse_query_str(q, &kv) == 0)
            {
                if (const char * x = evhttp_find_header(&kv, "after"))
                    after = x;
                if (const char * x = evhttp_find_header(&kv, "order"))
                    order = x;
                if (const char * x = evhttp_find_header(&kv, "limit"))
                    limit = std::min<uint64_t>(100, strtoull(x, nullptr, 10));
                evhttp_clear_headers(&kv);
            }
        }
        std::string b = "{\"object\":\"list\",\"data\":[", first, last;
        bool more = false;
        {
            std::lock_guard<std::mutex> g(s->vj_mu);
            std::vector<vjob_t *> seen;
            for (const std::string & id : s->vj_order)
                if (video_may_see(s->vjobs[id], who))
                    seen.push_back(s->vjobs[id]);
            if (order != "asc")
                std::reverse(seen.begin(), seen.end());
            size_t i = 0;
            if (!after.empty())
                while (i < seen.size() && seen[i++]->id != after)
                    ;
            size_t k = 0;
            for (; i < seen.size(); i++)
            {
                if (k == limit)
                {
                    more = true;
                    break;
                }
                b += (k++ ? "," : "") + video_json(s, seen[i]);
                if (first.empty())
                    first = seen[i]->id;
                last = seen[i]->id;
            }
        }
        b += "],\"first_id\":" + (first.empty() ? std::string("null") : "\"" + first + "\"") +
             ",\"last_id\":" + (last.empty() ? std::string("null") : "\"" + last + "\"") + ",\"has_more\":" + (more ? "true" : "false") + "}";
        return send_json(req, 200, b);
    }
    std::string id = sub.substr(1), tail;
    if (const size_t sl = id.find('/'); sl != std::string::npos)
        tail = id.substr(sl), id.resize(sl);
    if (id == "edits" || id == "extensions" || id == "characters" || tail == "/remix")
        return send_error(req, 400, "this model makes videos from text only (no edits, extensions, characters or remixes)", "invalid_request_error");
    std::unique_lock<std::mutex> g(s->vj_mu);
    auto it = s->vjobs.find(id);
    if (it == s->vjobs.end() || !video_may_see(it->second, who))
    {
        g.unlock();
        return send_error(req, 404, "no video " + id, "invalid_request_error");
    }
    vjob_t * j = it->second;
    if (tail.empty() && cmd == EVHTTP_REQ_GET)
    {
        const std::string b = video_json(s, j);
        g.unlock();
        return send_json(req, 200, b);
    }
    if (tail.empty() && cmd == EVHTTP_REQ_DELETE)
    {
        if (j->status == "in_progress")
        {
            // the job in work: out of the lists now, the worker stops at the next sampling step and frees it
            j->stop.store(true);
            s->vj_order.erase(std::remove(s->vj_order.begin(), s->vj_order.end(), id), s->vj_order.end());
            s->vjobs.erase(it);
            g.unlock();
            return send_json(req, 200, "{\"id\":\"" + id + "\",\"object\":\"video.deleted\",\"deleted\":true}");
        }
        s->vj_queue.erase(std::remove(s->vj_queue.begin(), s->vj_queue.end(), id), s->vj_queue.end());
        s->vj_order.erase(std::remove(s->vj_order.begin(), s->vj_order.end(), id), s->vj_order.end());
        s->vjobs.erase(it);
        delete j;
        g.unlock();
        return send_json(req, 200, "{\"id\":\"" + id + "\",\"object\":\"video.deleted\",\"deleted\":true}");
    }
    if (tail == "/content" && cmd == EVHTTP_REQ_GET)
    {
        if (j->status != "completed")
        {
            const std::string st = j->status;
            g.unlock();
            return send_error(req, 409, "video " + id + " is " + st + ", not completed", "invalid_request_error");
        }
        const evhttp_uri * u = evhttp_request_get_evhttp_uri(req);
        const char * q = u ? evhttp_uri_get_query(u) : nullptr;
        if (q && strstr(q, "variant=") && !strstr(q, "variant=video"))
        {
            g.unlock();
            return send_error(req, 400, "variant: video only", "invalid_request_error");
        }
        const std::string mp4 = j->mp4;
        g.unlock();
        return send_text(req, "video/mp4", mp4);
    }
    g.unlock();
    return send_error(req, 405, "GET or DELETE /v1/videos/{id}, GET /v1/videos/{id}/content", "invalid_request_error");
}
