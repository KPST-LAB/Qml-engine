// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_embed.inc — /v1/embeddings.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Type : emb_t — one /v1/embeddings request (computed on a worker thread, replied on the loop)
//------------------------------------------------------------
struct emb_t
{
    io_t *                   io = nullptr;
    evhttp_request *         req = nullptr;
    event *                  ev = nullptr;
    std::vector<std::string> in;
    std::string              tenant;           // in-flight count of this tenant
    bool                     b64 = false;
    std::string              reply;
    int                      code = 200;
};

//------------------------------------------------------------
//Func : base64
//  in: p, n — bytes
// out: standard base64 text
//------------------------------------------------------------
std::string base64(const uint8_t * p, size_t n)
{
    static const char * k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < n; i += 3)
    {
        const uint32_t v = QML_CAST(uint32_t, p[i]) << 16 | (i + 1 < n ? QML_CAST(uint32_t, p[i + 1]) << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        o += k[(v >> 18) & 63];
        o += k[(v >> 12) & 63];
        o += i + 1 < n ? k[(v >> 6) & 63] : '=';
        o += i + 2 < n ? k[v & 63] : '=';
    }
    return o;
}

//------------------------------------------------------------
//Func : emb_reply
//loop thread: sends the computed reply
//  in: arg — emb_t
// out: none
//------------------------------------------------------------
void emb_reply(evutil_socket_t, short, void * arg)
{
    emb_t * m = QML_PTR_CAST(emb_t *, arg);
    qml_server * s = m->io->srv;
    if (m->code == 200)
        send_json(m->req, 200, m->reply);
    else
        send_error(m->req, m->code, m->reply, m->code == 400 ? "invalid_request_error" : "server_error");
    event_free(m->ev);
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb--;
        if (!--s->emb_by_tenant[m->tenant])
            s->emb_by_tenant.erase(m->tenant);
    }
    delete m;
    s->cv.notify_all();
}

//------------------------------------------------------------
//Func : emb_work
//worker thread: the vectors and the response body
//  in: m — request
// out: none (the loop is woken)
//------------------------------------------------------------
void emb_work(emb_t * m)
{
    qml_server * s = m->io->srv;
    {
        // the encoder is shared: k_emb_per_tenant of a tenant's requests computed at a time, the rest wait their turn
        // (llama.cpp / vLLM queue them too)
        std::unique_lock<std::mutex> g(s->mu);
        s->cv.wait(g, [&] { return s->emb_run_by_tenant[m->tenant] < k_emb_per_tenant || s->stopping.load(); });
        if (s->stopping.load())
        {
            m->code = 503;
            m->reply = "server stopping";
            event_active(m->ev, EV_READ, 0);
            return;
        }
        s->emb_run_by_tenant[m->tenant]++;
    }
    const uint32_t dim = qml_engine_embed_dim(s->e);
    std::vector<const char *> t;
    std::vector<size_t> l;
    for (const auto & x : m->in)
    {
        t.push_back(x.c_str());
        l.push_back(x.size());
    }
    std::vector<float> v(QML_CAST(size_t, dim) * m->in.size());
    uint64_t n_tok = 0;
    const qml_status_t st = qml_engine_embed(s->e, t.data(), l.data(), t.size(), v.data(), &n_tok);
    if (st != QML_OK)
    {
        m->code = 500;
        m->reply = qml_last_error_detail();
    }
    else
    {
        std::string b = "{\"object\":\"list\",\"data\":[";
        char num[32];
        for (size_t i = 0; i < m->in.size(); i++)
        {
            b += (i ? "," : "") + std::string("{\"object\":\"embedding\",\"index\":") + std::to_string(i) + ",\"embedding\":";
            const float * f = v.data() + i * dim;
            if (m->b64)
                b += "\"" + base64(QML_PTR_CAST(const uint8_t *, f), QML_CAST(size_t, dim) * sizeof(float)) + "\"";
            else
            {
                b += "[";
                for (uint32_t k = 0; k < dim; k++)
                {
                    snprintf(num, sizeof num, "%s%.8g", k ? "," : "", QML_CAST(double, f[k]));
                    b += num;
                }
                b += "]";
            }
            b += "}";
        }
        b += "],\"model\":";
        qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
        b += ",\"usage\":{\"prompt_tokens\":" + std::to_string(n_tok) + ",\"total_tokens\":" + std::to_string(n_tok) + "}}";
        m->reply = b;
    }
    {
        std::lock_guard<std::mutex> g(s->mu);
        if (!--s->emb_run_by_tenant[m->tenant])
            s->emb_run_by_tenant.erase(m->tenant);
    }
    s->cv.notify_all();                                         // a waiting request of the tenant may start
    event_active(m->ev, EV_READ, 0);
}

//------------------------------------------------------------
//Func : handle_embeddings
//POST /v1/embeddings with the engine's embedding model
//  in: io — loop; req — request
// out: none
//------------------------------------------------------------
void handle_embeddings(io_t * io, evhttp_request * req, const qml_principal_t & who)
{
    qml_server * s = io->srv;
    if (!qml_engine_embed_dim(s->e))
        return send_error(req, 501, "no embedding model (qml_serve --embed-model)", "invalid_request_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    emb_t * m = new emb_t;
    m->io = io;
    m->req = req;
    const qml_json_t * in = j.get("input");
    bool ok = in && (in->kind == qml_json_t::STR || (in->kind == qml_json_t::ARR && !in->arr.empty() && in->arr.size() <= 2048));
    if (ok && in->kind == qml_json_t::STR)
        m->in.push_back(in->str);
    if (ok && in->kind == qml_json_t::ARR)
        for (const auto & x : in->arr)
        {
            ok = ok && x.kind == qml_json_t::STR;
            if (ok)
                m->in.push_back(x.str);
        }
    const qml_json_t * ef = j.get("encoding_format");
    m->b64 = ef && ef->kind == qml_json_t::STR && ef->str == "base64";
    if (!ok || (ef && ef->kind == qml_json_t::STR && ef->str != "float" && ef->str != "base64"))
    {
        delete m;
        return send_error(req, 400, "input: a string or an array of strings (token inputs not supported); "
                                    "encoding_format: float or base64", "invalid_request_error");
    }
    size_t bytes = 0;
    for (const std::string & x : m->in)
        bytes += x.size();
    if (bytes > k_emb_max_bytes)
    {
        delete m;
        return send_error(req, 413, "input: at most " + std::to_string(k_emb_max_bytes >> 20) + " MiB of text per request",
                          "invalid_request_error");
    }
    m->tenant = who.tenant_id;
    {
        // a tenant's requests wait for the shared encoder (emb_work); only a long queue is refused
        std::lock_guard<std::mutex> g(s->mu);
        if (s->emb_by_tenant[m->tenant] >= k_emb_queue_per_tenant)
        {
            delete m;
            return send_error(req, 429, "embeddings: " + std::to_string(k_emb_queue_per_tenant) + " requests of the tenant already waiting",
                              "rate_limit_error");
        }
        s->emb_by_tenant[m->tenant]++;
        s->n_emb++;
    }
    m->ev = event_new(io->base, -1, 0, emb_reply, m);
    std::thread(emb_work, m).detach();
}
