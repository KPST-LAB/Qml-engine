// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_image.inc — OpenAI's Images API (POST /v1/images/generations) on an image model folder beside a video
// model's server (qml_serve --image-model DIR; gen/qml_gen_image.h). The folder is opened at the first request and stays
// open; a request waits for its pictures (no job object): one worker makes them, one picture after another, and never while the
// video worker makes a video (qml_server.gpu_mu): a request that arrives while a video is in work or waiting gets 503 with
// Retry-After (a tunnel in front cuts answers that take longer than its limit). Included by qml_server.cpp.

namespace
{
//------------------------------------------------------------
//Func : image_create
//POST /v1/images/generations: the request checked and queued for the image worker, which answers it
//  in: s; io — the request's loop; req; who
// out: none
//------------------------------------------------------------
void image_create(qml_server * s, io_t * io, evhttp_request * req, const qml_principal_t & who)
{
    (void) who;
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * raw = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(raw ? raw : "", raw ? n : 0, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    ijob_t * job = new ijob_t;
    job->io = io, job->req = req;
    std::string bad;
    auto num = [&](const char * key, double lo, double hi, double * out) {
        const qml_json_t * v = j.get(key);
        if (!v || v->kind == qml_json_t::NUL)
            return false;
        if (v->kind != qml_json_t::NUM || v->num < lo || v->num > hi || v->num != std::floor(v->num))
            bad = std::string(key) + ": an integer " + std::to_string(QML_CAST(long long, lo)) + " .. " + std::to_string(QML_CAST(long long, hi));
        else
            *out = v->num;
        return bad.empty();
    };
    const qml_json_t * pm = j.get("prompt"), * md = j.get("model"), * sz = j.get("size"), * ng = j.get("negative_prompt"), * rf = j.get("response_format");
    if (!pm || pm->kind != qml_json_t::STR || pm->str.empty())
        bad = "prompt: a text";
    else
        job->r.prompt = pm->str;
    if (bad.empty() && md && md->kind == qml_json_t::STR && md->str != "qwen-image")
        bad = "model: qwen-image";
    if (bad.empty() && rf && (rf->kind != qml_json_t::STR || rf->str != "b64_json"))
        bad = "response_format: b64_json";
    if (bad.empty() && ng && ng->kind == qml_json_t::STR && !ng->str.empty())
        job->r.negative = ng->str;
    uint32_t side = 0, rows = 0;
    image_limits(nullptr, &side, &rows);
    if (bad.empty() && sz && sz->kind != qml_json_t::NUL)
    {
        unsigned w = 0, h = 0;
        char tail = 0;
        if (sz->kind != qml_json_t::STR || sscanf(sz->str.c_str(), "%ux%u%c", &w, &h, &tail) != 2 || !w || !h || w % 16 || h % 16 || w > side || h > side ||
            (w / 16) * (h / 16) > rows)
            bad = "size: WIDTHxHEIGHT in multiples of 16, each side up to " + std::to_string(side) + " (default 1024x1024)";
        else
            job->r.width = w, job->r.height = h;
    }
    double v = 0;
    if (bad.empty() && num("n", 1, 4, &v))
        job->n = QML_CAST(uint32_t, v);
    if (bad.empty() && num("num_inference_steps", 1, 200, &v))
        job->r.steps = QML_CAST(uint32_t, v);
    if (bad.empty() && num("seed", 0, 9007199254740992.0, &v))
        job->r.seed = QML_CAST(uint64_t, v);
    else if (bad.empty())
        job->r.seed = std::random_device{}() | (QML_CAST(uint64_t, std::random_device{}() & 0x1FFFFF) << 32);
    if (!bad.empty())
    {
        delete job;
        return send_error(req, 400, bad, "invalid_request_error");
    }
    {
        // a video in work or waiting: no picture behind it (the answer would come after minutes): 503 with Retry-After
        std::lock_guard<std::mutex> vg(s->vj_mu);
        bool busy = !s->vj_queue.empty();
        for (const auto & kv : s->vjobs)
            busy = busy || kv.second->status == "in_progress";
        if (busy)
        {
            delete job;
            evhttp_add_header(evhttp_request_get_output_headers(req), "Retry-After", "20");
            return send_error(req, 503, "a video is being made; send the request again later (Retry-After)", "server_error");
        }
    }
    std::lock_guard<std::mutex> g(s->ij_mu);
    s->ij_queue.push_back(job);
    s->ij_cv.notify_one();
}

//------------------------------------------------------------
//Func : image_worker
//answers the waiting image requests one at a time: the model opened at the first one, n pictures (seed, seed + 1, ...), the
//OpenAI answer with each PNG as base64 and its seed
//  in: s
// out: none
//------------------------------------------------------------
void image_worker(qml_server * s)
{
    for (;;)
    {
        ijob_t * job = nullptr;
        {
            std::unique_lock<std::mutex> g(s->ij_mu);
            s->ij_cv.wait(g, [&] { return s->ij_stop || !s->ij_queue.empty(); });
            if (s->ij_queue.empty())
                return;
            job = s->ij_queue.front();
            s->ij_queue.pop_front();
        }
        t_io = job->io;
        if (s->ij_stop || s->stopping.load())
            send_error(job->req, 503, "server stopping", "server_error");
        else
        {
            std::string why, body = "{\"created\":" + std::to_string(time(nullptr)) + ",\"data\":[";
            double open_s = 0, all[3] = { 0, 0, 0 };
            auto t0 = std::chrono::steady_clock::now();
            {
                std::lock_guard<std::mutex> gpu(s->gpu_mu);
                const double wait_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (wait_s > 1.0)
                    qml_log(QML_LOG_INFO, "image", "waited %.1f s for the video in work", wait_s);
                t0 = std::chrono::steady_clock::now();
                if (!s->image)
                {
                    why = image_open(s->p.image_dir, 0, &s->image);
                    open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (why.empty())
                        qml_log(QML_LOG_INFO, "image", "%s opened in %.1f s", s->p.image_dir, open_s);
                }
                for (uint32_t i = 0; i < job->n && why.empty(); i++)
                {
                    image_req_t r = job->r;
                    r.seed = job->r.seed + i;
                    std::vector<uint8_t> rgb;
                    double secs[3] = { 0, 0, 0 };
                    why = image_generate(s->image, r, rgb, nullptr, secs);
                    if (!why.empty())
                        break;
                    for (int k = 0; k < 3; k++)
                        all[k] += secs[k];
                    const std::string png = png_encode(rgb.data(), r.width, r.height);
                    body += std::string(i ? "," : "") + "{\"b64_json\":\"" + base64(QML_PTR_CAST(const uint8_t *, png.data()), png.size()) + "\",\"seed\":" +
                            std::to_string(r.seed) + "}";
                }
            }
            const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (why.empty())
            {
                qml_log(QML_LOG_INFO, "image", "%u x %u, %u picture(s), %u steps, seed %llu done in %.1f s: %stext %.2f s, sampling %.1f s, VAE %.2f s",
                        job->r.width, job->r.height, job->n, job->r.steps, QML_CAST(unsigned long long, job->r.seed), total,
                        open_s > 0 ? ("model opened " + std::to_string(QML_CAST(int, open_s + 0.5)) + " s, ").c_str() : "", all[0], all[1], all[2]);
                send_json(job->req, 200, body + "]}");
            }
            else
            {
                qml_log(QML_LOG_WARN, "image", "failed: %s", why.c_str());
                send_error(job->req, 500, why, "server_error");
            }
        }
        t_io = nullptr;
        delete job;
    }
}
} // namespace
