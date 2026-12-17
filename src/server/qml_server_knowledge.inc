// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_knowledge.inc — knowledge collections and expert training endpoints.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : title_of
//a chat title from a text: one line, at most 60 characters (UTF-8)
//  in: t — text
// out: title
//------------------------------------------------------------
std::string title_of(const std::string & t)
{
    std::string o;
    size_t chars = 0;
    for (size_t i = 0; i < t.size() && chars < 60; i++)
    {
        const unsigned char ch = QML_CAST(unsigned char, t[i]);
        if ((ch & 0xC0) != 0x80)
            chars++;
        o += ch == '\n' || ch == '\r' || ch == '\t' ? ' ' : QML_CAST(char, ch);
    }
    while (!o.empty() && (QML_CAST(unsigned char, o.back()) & 0xC0) == 0xC0)
        o.pop_back();                                         // a lead byte cut from its continuation
    size_t a = o.find_first_not_of(' '), b = o.find_last_not_of(' ');
    return a == std::string::npos ? std::string() : o.substr(a, b - a + 1);
}

uint64_t query_u64(evhttp_request * req, const char * key, uint64_t def);

//------------------------------------------------------------
//Func : query_text
//  in: req — request; key — query parameter
// out: value ("" when absent)
//------------------------------------------------------------
std::string query_text(evhttp_request * req, const char * key)
{
    const evhttp_uri * u = evhttp_request_get_evhttp_uri(req);
    const char * q = u ? evhttp_uri_get_query(u) : nullptr;
    if (!q)
        return "";
    evkeyvalq kv;
    if (evhttp_parse_query_str(q, &kv) != 0)
        return "";
    const char * v = evhttp_find_header(&kv, key);
    std::string r = v ? v : "";
    evhttp_clear_headers(&kv);
    return r;
}

//------------------------------------------------------------
//Func : kn_audit
//a knowledge change in the store's audit chain (the module's own log keeps the detail)
//  in: s — server; who — actor; key — "tenant/coll_id"; ok — succeeded
// out: none
//------------------------------------------------------------
void kn_audit(qml_server * s, const qml_principal_t & who, const std::string & key, bool ok, uint8_t event = QML_AUDIT_KNOWLEDGE)
{
    qml_store_t * st = qml_engine_store(s->e);
    if (!st)
        return;
    qml_audit_rec_t a;
    memset(&a, 0, sizeof a);
    a.timestamp = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    a.owner_hash = qml_fnv1a64(0, key.data(), key.size());
    const std::string actor = std::string(who.tenant_id) + "::" + who.user_id;
    a.actor_hash = qml_fnv1a64(0, actor.data(), actor.size());
    a.event = event;
    a.result = ok ? 0 : 1;
    st->ops->audit_append(st, &a);
}

//------------------------------------------------------------
//Func : layer_name
//  in: l — qml_kn_layer_t
// out: "system" / "task" / "user" / "agent"
//------------------------------------------------------------
const char * layer_name(int l)
{
    return l == QML_KN_SYSTEM ? "system" : l == QML_KN_TASK ? "task" : l == QML_KN_AGENT ? "agent" : "user";
}

//------------------------------------------------------------
//Func : coll_json
//  in: c — collection as the caller sees it
// out: JSON object
//------------------------------------------------------------
std::string coll_json(const qml_kn_coll_t & c)
{
    std::string b = "{\"id\":";
    qml_json_escape(b, c.coll_id, strlen(c.coll_id));
    b += ",\"tenant\":";
    qml_json_escape(b, c.tenant_id, strlen(c.tenant_id));
    b += ",\"layer\":\"" + std::string(layer_name(c.layer)) + "\",\"owner\":";
    qml_json_escape(b, c.owner, strlen(c.owner));
    b += ",\"name\":";
    qml_json_escape(b, c.name, strlen(c.name));
    b += ",\"description\":";
    qml_json_escape(b, c.description, strlen(c.description));
    b += ",\"records\":" + std::to_string(c.n_records) + ",\"created\":" + std::to_string(c.created_us / 1000000) +
         ",\"can_refer\":" + (c.can_refer ? "true" : "false") + ",\"can_write\":" + (c.can_write ? "true" : "false") +
         ",\"can_manage\":" + (c.can_manage ? "true" : "false") + "}";
    return b;
}

//------------------------------------------------------------
//Func : chunks_of
//a text cut into pieces of at most max characters: at blank lines, then line ends, then sentence
//ends, then anywhere (UTF-8 boundaries)
//  in: t — text; max — characters per piece
// out: pieces (trimmed, none empty)
//------------------------------------------------------------
std::vector<std::string> chunks_of(const std::string & t, size_t max)
{
    auto chars = [](const std::string & s, size_t a, size_t b) {
        size_t n = 0;
        for (size_t i = a; i < b; i++)
            n += (QML_CAST(unsigned char, s[i]) & 0xC0) != 0x80;
        return n;
    };
    std::vector<std::string> out;
    size_t a = 0;
    while (a < t.size())
    {
        while (a < t.size() && (t[a] == ' ' || t[a] == '\n' || t[a] == '\r' || t[a] == '\t'))
            a++;
        if (a >= t.size())
            break;
        // the longest prefix within max characters
        size_t b = a, n = 0;
        while (b < t.size() && n < max)
        {
            b++;
            while (b < t.size() && (QML_CAST(unsigned char, t[b]) & 0xC0) == 0x80)
                b++;
            n++;
        }
        if (b < t.size())
        {
            size_t cut = std::string::npos;
            for (const char * sep : { "\n\n", "\n", ". ", "。", "다. ", "? ", "! " })
            {
                const size_t p = t.rfind(sep, b - 1);
                if (p != std::string::npos && p > a && chars(t, a, p) >= max / 3)
                {
                    cut = p + strlen(sep);
                    break;
                }
            }
            if (cut != std::string::npos && cut <= b)
                b = cut;
        }
        std::string piece = t.substr(a, b - a);
        while (!piece.empty() && (piece.back() == ' ' || piece.back() == '\n' || piece.back() == '\r'))
            piece.pop_back();
        if (!piece.empty())
            out.push_back(piece);
        a = b;
    }
    return out;
}

//------------------------------------------------------------
//Type : kjob_t — a knowledge request that embeds (records, search) off the loop
//------------------------------------------------------------
struct kjob_t
{
    io_t *                   io = nullptr;
    evhttp_request *         req = nullptr;
    event *                  ev = nullptr;
    qml_principal_t          who;
    std::string              ref, key;
    std::vector<std::string> texts, sources, titles;
    std::string              query, chat_key;
    std::vector<std::string> refs;
    uint32_t                 k = 5;
    bool                     search = false;
    // file upload: bytes, format hint, source / title of its records, piece size, replace the source
    bool                     file = false, replace = false;
    std::string              bytes, hint, source, title;
    size_t                   chunk = 1200;
    std::string              att_id;            // from_attachment: the text of this attachment (read on the worker)
    int                      code = 200;
    std::string              reply;
};

//------------------------------------------------------------
//Func : kjob_reply
//loop thread: sends the reply of a knowledge job
//  in: arg — kjob_t
// out: none
//------------------------------------------------------------
void kjob_reply(evutil_socket_t, short, void * arg)
{
    kjob_t * m = QML_PTR_CAST(kjob_t *, arg);
    qml_server * s = m->io->srv;
    if (m->code == 200)
        send_json(m->req, 200, m->reply);
    else
        send_error(m->req, m->code, m->reply, m->code == 403 ? "permission_denied" : m->code < 500 ? "invalid_request_error"
                                                                                                    : "server_error");
    event_free(m->ev);
    delete m;
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb--;
    }
    s->cv.notify_all();
}

//------------------------------------------------------------
//Func : kjob_fail
//  in: m — job; st — status
// out: none (code / reply set from the status)
//------------------------------------------------------------
void kjob_fail(kjob_t * m, qml_status_t st)
{
    m->code = http_code(st);
    if (m->file)                                              // uploads: damaged 400, format 415, size 413
        m->code = QML_STATUS_CODE(st) == QML_E_FORMAT ? 400 : QML_STATUS_CODE(st) == QML_E_UNSUPPORTED ? 415
                : QML_STATUS_CODE(st) == QML_E_TOO_LARGE ? 413 : m->code;
    m->reply = qml_status_str(st);
    const char * d = qml_last_error_detail();
    if (d && *d)
        m->reply += std::string(": ") + d;
}

//------------------------------------------------------------
//Func : kjob_work
//worker thread: vectors of the records (or of the question) and the knowledge call
//  in: m — job
// out: none (the loop is woken)
//------------------------------------------------------------
void kjob_work(kjob_t * m)
{
    qml_server * s = m->io->srv;
    qml_knowledge_t * kn = qml_engine_knowledge(s->e);
    const uint32_t dim = qml_engine_embed_dim(s->e);
    std::string format;
    size_t chars = 0;
    if (m->file)
    {
        // an uploaded file: its text, cut into pieces like posted records
        std::string text;
        const qml_status_t xs = qml_extract_text(QML_PTR_CAST(const uint8_t *, m->bytes.data()), m->bytes.size(), m->hint, s->p.pdf_tool,
                                                 &text, &format);
        m->bytes.clear();
        if (xs == QML_OK && text.empty())
            kjob_fail(m, qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "upload: the file has no text"));
        else if (xs != QML_OK)
            kjob_fail(m, xs);
        if (m->code != 200)
            return event_active(m->ev, EV_READ, 0);
        for (const char ch_raw : text)
        {
            const unsigned char ch = QML_CAST(unsigned char, ch_raw);        // the bytes of the text, unsigned
            chars += (ch & 0xC0) != 0x80;
        }
        for (const std::string & piece : chunks_of(text, m->chunk))
        {
            m->texts.push_back(piece);
            m->sources.push_back(m->source);
            m->titles.push_back(m->title);
        }
        if (m->replace)
        {
            size_t nd = 0;
            const qml_status_t ds = qml_kn_rec_delete(kn, &m->who, m->ref.c_str(), 0, m->source.c_str(), &nd);
            if (ds != QML_OK && QML_STATUS_CODE(ds) != QML_E_NOT_FOUND)
            {
                kjob_fail(m, ds);
                return event_active(m->ev, EV_READ, 0);
            }
        }
    }
    if (!m->att_id.empty())
    {
        // an attachment the caller may read: its kept text (or extraction / OCR now), cut into pieces, source = its name
        qml_attach_meta_t am;
        std::string data, text, why, err;
        qml_status_t xs = qml_attach_get(qml_engine_attachments(s->e), &m->who, m->att_id, &am, &data);
        if (xs != QML_OK)
            kjob_fail(m, xs);
        else if (!att_text(s, am, data, &text, &why, &err, &xs))
        {
            m->code = xs != QML_OK ? 502 : 422;
            m->reply = "from_attachment: " + (why.empty() ? (err.empty() ? std::string(qml_last_error_detail()) : err) : why);
        }
        if (m->code != 200)
            return event_active(m->ev, EV_READ, 0);
        for (const char ch_raw : text)
        {
            const unsigned char ch = QML_CAST(unsigned char, ch_raw);        // the bytes of the text, unsigned
            chars += (ch & 0xC0) != 0x80;
        }
        m->source = am.name.substr(0, QML_KN_SOURCE_MAX - 1);
        for (const std::string & piece : chunks_of(text, m->chunk))
        {
            m->texts.push_back(piece);
            m->sources.push_back(m->source);
            m->titles.push_back("");
        }
        if (m->texts.size() > 20000)
        {
            m->code = 400;
            m->reply = "from_attachment: more than 20000 pieces";
            return event_active(m->ev, EV_READ, 0);
        }
    }
    const std::vector<std::string> & in = m->search ? std::vector<std::string>{ m->query } : m->texts;
    std::vector<float> v;
    if (dim && !in.empty())
    {
        std::vector<const char *> t;
        std::vector<size_t> l;
        for (const auto & x : in)
        {
            t.push_back(x.c_str());
            l.push_back(x.size());
        }
        v.resize(QML_CAST(size_t, dim) * in.size());
        uint64_t n_tok = 0;
        if (qml_engine_embed(s->e, t.data(), l.data(), t.size(), v.data(), &n_tok) != QML_OK)
            v.clear();                                          // BM25 only
    }
    const uint32_t vd = v.empty() ? 0 : dim;
    if (m->search)
    {
        std::vector<const char *> rp;
        for (const auto & r : m->refs)
            rp.push_back(r.c_str());
        char * keys = nullptr;
        int rig = 1;
        qml_status_t st = qml_kn_resolve(kn, &m->who, rp.data(), rp.size(), m->chat_key.c_str(), &keys, &rig);
        char * block = nullptr;
        int n = 0;
        qml_kn_params_t p;
        qml_kn_params_default(&p);
        p.top_k = m->k;
        if (st == QML_OK)
            st = qml_kn_select(kn, &m->who, keys, m->query.c_str(), vd ? v.data() : nullptr, vd, &p, &block, &n);
        if (st != QML_OK)
            kjob_fail(m, st);
        else
        {
            m->reply = "{\"collections\":[";
            bool first = true;
            for (const char * a = keys; a && *a;)
            {
                const char * e = strchr(a, '\n');
                const size_t len = e ? QML_CAST(size_t, e - a) : strlen(a);
                if (!first)
                    m->reply += ",";
                qml_json_escape(m->reply, a, len);
                first = false;
                a = e ? e + 1 : a + len;
            }
            m->reply += "],\"records\":" + std::to_string(n) + ",\"vector\":" + (vd ? "true" : "false") + ",\"block\":";
            qml_json_escape(m->reply, block ? block : "", block ? strlen(block) : 0);
            m->reply += "}";
        }
        free(keys);
        free(block);
    }
    else
    {
        std::vector<const char *> t, so, ti;
        for (size_t i = 0; i < m->texts.size(); i++)
        {
            t.push_back(m->texts[i].c_str());
            so.push_back(m->sources[i].c_str());
            ti.push_back(m->titles[i].c_str());
        }
        std::vector<int64_t> ids(t.size());
        const qml_status_t st = qml_kn_rec_add(kn, &m->who, m->ref.c_str(), t.size(), t.data(), so.data(), ti.data(),
                                               vd ? v.data() : nullptr, vd, ids.data());
        kn_audit(s, m->who, m->key, st == QML_OK);
        if (st != QML_OK)
            kjob_fail(m, st);
        else
        {
            m->reply = "{\"added\":" + std::to_string(ids.size()) + ",\"vector\":" + (vd ? "true" : "false");
            if (!m->att_id.empty())
            {
                m->reply += ",\"attachment\":\"" + m->att_id + "\",\"chars\":" + std::to_string(chars) + ",\"source\":";
                qml_json_escape(m->reply, m->source.data(), m->source.size());
            }
            if (m->file)
            {
                m->reply += ",\"format\":\"" + format + "\",\"chars\":" + std::to_string(chars) + ",\"source\":";
                qml_json_escape(m->reply, m->source.data(), m->source.size());
            }
            m->reply += ",\"ids\":[";
            for (size_t i = 0; i < ids.size(); i++)
                m->reply += (i ? "," : "") + std::to_string(ids[i]);
            m->reply += "]}";
        }
    }
    event_active(m->ev, EV_READ, 0);
}

//------------------------------------------------------------
//Func : kjob_start
//  in: io; req; m — filled job
// out: none
//------------------------------------------------------------
void kjob_start(io_t * io, evhttp_request * req, kjob_t * m)
{
    qml_server * s = io->srv;
    m->io = io;
    m->req = req;
    m->ev = event_new(io->base, -1, 0, kjob_reply, m);
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb++;
    }
    std::thread(kjob_work, m).detach();
}

//------------------------------------------------------------
//Func : multipart_file
//the first file part of a multipart/form-data body
//  in: body; type — Content-Type with the boundary; data (out); name (out) — its filename; part_type (out)
// out: true when found
//------------------------------------------------------------
bool multipart_file(const std::string & body, const std::string & type, std::string * data, std::string * name, std::string * part_type)
{
    const size_t bp = type.find("boundary=");
    if (bp == std::string::npos)
        return false;
    std::string b = type.substr(bp + 9);
    if (!b.empty() && b[0] == '"')
        b = b.substr(1, b.find('"', 1) - 1);
    const size_t semi = b.find(';');
    if (semi != std::string::npos)
        b.resize(semi);
    const std::string delim = "--" + b;
    size_t p = body.find(delim);
    while (p != std::string::npos)
    {
        const size_t h0 = p + delim.size() + 2;                // after CRLF
        const size_t h1 = body.find("\r\n\r\n", h0);
        if (h1 == std::string::npos)
            return false;
        const std::string hdrs = body.substr(h0, h1 - h0);
        const size_t next = body.find("\r\n" + delim, h1 + 4);
        if (next == std::string::npos)
            return false;
        const size_t fn = hdrs.find("filename=\"");
        if (fn != std::string::npos)
        {
            *name = hdrs.substr(fn + 10, hdrs.find('"', fn + 10) - fn - 10);
            const size_t ct = hdrs.find("Content-Type:");
            *part_type = ct == std::string::npos ? "" : hdrs.substr(ct + 13, hdrs.find("\r\n", ct) == std::string::npos
                                                                               ? std::string::npos
                                                                               : hdrs.find("\r\n", ct) - ct - 13);
            while (!part_type->empty() && part_type->front() == ' ')
                part_type->erase(0, 1);
            *data = body.substr(h1 + 4, next - h1 - 4);
            return true;
        }
        p = next + 2;
    }
    return false;
}

//------------------------------------------------------------
//Func : knowledge_upload
//POST .../collections/{id}/files: a file's text as records (?source= &title= &chunk_chars= &replace=true);
//the body is the file (Content-Type or source extension tells the format) or multipart/form-data
//with one file part (its filename is the default source)
//  in: io; req; who; key — "tenant/coll_id"
// out: none
//------------------------------------------------------------
void knowledge_upload(io_t * io, evhttp_request * req, const qml_principal_t & who, const std::string & key)
{
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    if (!n)
        return send_error(req, 400, "upload: an empty body", "invalid_request_error");
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    kjob_t * m = new kjob_t;
    m->who = who;
    m->ref = key;
    m->key = key;
    m->file = true;
    m->source = query_text(req, "source");
    m->title = query_text(req, "title");
    m->replace = query_text(req, "replace") == "true" || query_text(req, "replace") == "1";
    const size_t cc = strtoul(query_text(req, "chunk_chars").c_str(), nullptr, 10);
    m->chunk = cc >= 100 && cc <= 8000 ? cc : 1200;
    const std::string type = header(req, "Content-Type");
    if (type.compare(0, 19, "multipart/form-data") == 0)
    {
        std::string name, part_type;
        if (!multipart_file(std::string(body, n), type, &m->bytes, &name, &part_type))
        {
            delete m;
            return send_error(req, 400, "upload: no file part in the multipart body", "invalid_request_error");
        }
        if (m->source.empty())
            m->source = name;
        m->hint = !part_type.empty() && part_type != "application/octet-stream" ? part_type : name;
    }
    else
    {
        m->bytes.assign(body, n);
        m->hint = !type.empty() && type != "application/octet-stream" ? type : m->source;
    }
    if (m->source.empty() || m->source.size() >= QML_KN_SOURCE_MAX)
    {
        delete m;
        return send_error(req, 400, "upload: ?source= (the document name its records carry), under 256 bytes", "invalid_request_error");
    }
    if (m->hint.empty() || m->hint == m->source)
        m->hint = m->source;                                   // the extension of the source name
    kjob_start(io, req, m);
}

//------------------------------------------------------------
//Func : has_file_ref
//  in: refs — collection refs ("id" or "tenant/id")
// out: true when one names the reference collection of an attached file ("f-" + 16 hex digits): those are chosen
//      through "attachments", where the file's own permissions are checked (members of tenant files), never directly
//------------------------------------------------------------
bool has_file_ref(const std::vector<std::string> & refs)
{
    for (const std::string & r : refs)
    {
        const size_t sl = r.rfind('/');
        const std::string id = sl == std::string::npos ? r : r.substr(sl + 1);
        if (id.size() == 18 && id.compare(0, 2, "f-") == 0 && id.find_first_not_of("0123456789abcdef", 2) == std::string::npos)
            return true;
    }
    return false;
}

//------------------------------------------------------------
//Func : str_list
//  in: v — JSON array of strings (or NULL); out (out)
// out: true when absent or a list of strings
//------------------------------------------------------------
bool str_list(const qml_json_t * v, std::vector<std::string> & out)
{
    if (!v)
        return true;
    if (v->kind != qml_json_t::ARR)
        return false;
    for (const auto & x : v->arr)
    {
        if (x.kind != qml_json_t::STR)
            return false;
        out.push_back(x.str);
    }
    return true;
}

//------------------------------------------------------------
//Func : handle_train_expert
//work records for training data (QML_API_TRAIN_EXPERT)
//  in: s; req; who; path — after "/v1/qml/train-expert"; cmd
// out: none
//------------------------------------------------------------
void handle_train_expert(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & path, evhttp_cmd_type cmd)
{
    if (!s->te)
        return send_error(req, 501, "work records are off (qml_serve --train-expert-dir)", "server_error");
    std::vector<std::string> seg;
    for (size_t i = 1; i <= path.size();)
    {
        size_t j = path.find('/', i);
        if (j == std::string::npos)
            j = path.size();
        if (j > i)
            seg.push_back(path.substr(i, j - i));
        i = j + 1;
    }
    auto bad_method = [&]() { send_error(req, 405, "method not allowed here", "invalid_request_error"); };
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n_body = evbuffer_get_length(inb);
    const char * body = n_body ? QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n_body))) : "";
    // blobs: raw bytes in and out
    if (seg.size() == 2 && seg[0] == "blobs")
    {
        if (cmd == EVHTTP_REQ_PUT)
        {
            const std::string type = header(req, "Content-Type");
            const qml_status_t st = qml_train_expert_blob_put(s->te, &who, seg[1].c_str(), body, n_body, type.c_str());
            if (st != QML_OK)
                return send_status(req, st);
            return send_json(req, 200, "{\"sha256\":\"" + seg[1] + "\",\"bytes\":" + std::to_string(n_body) + "}");
        }
        if (cmd != EVHTTP_REQ_GET)
            return bad_method();
        void * data = nullptr;
        size_t n = 0;
        char * type = nullptr;
        const qml_status_t st = qml_train_expert_blob_get(s->te, &who, seg[1].c_str(), &data, &n, &type);
        if (st != QML_OK)
            return send_status(req, st);
        evkeyvalq * oh = evhttp_request_get_output_headers(req);
        evhttp_add_header(oh, "Content-Type", type && *type ? type : "application/octet-stream");
        evbuffer * ob = evbuffer_new();
        evbuffer_add(ob, data, n);
        evhttp_send_reply(req, 200, "OK", ob);
        evbuffer_free(ob);
        free(data);
        free(type);
        return;
    }
    qml_json_t j;
    if ((cmd == EVHTTP_REQ_POST || cmd == EVHTTP_REQ_PUT) && n_body)
    {
        std::string err;
        if (!qml_json_parse(body, n_body, &j, &err) || j.kind != qml_json_t::OBJ)
            return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    }
    // a member as JSON text (objects and arrays as they came), or "" when absent
    auto raw = [&](const qml_json_t * v) -> std::string {
        if (!v || v->kind == qml_json_t::NUL)
            return "";
        return qml_json_dump(*v);
    };
    auto text = [&](const qml_json_t * o, const char * k) {
        const qml_json_t * v = o->get(k);
        return v && v->kind == qml_json_t::STR ? v->str : std::string();
    };
    auto num = [&](const qml_json_t * o, const char * k) -> int64_t {
        const qml_json_t * v = o->get(k);
        return v && v->kind == qml_json_t::NUM ? QML_CAST(int64_t, v->num) : 0;
    };
    auto reply = [&](qml_status_t st, char * out, int code) {
        if (st != QML_OK)
        {
            free(out);
            return send_status(req, st);
        }
        const std::string b = out ? out : "{}";
        free(out);
        send_json(req, code, b);
    };
    qml_train_expert_query_t q{};
    const std::string q_src = query_text(req, "source"), q_kind = query_text(req, "kind"), q_after = query_text(req, "after");
    q.from_ms = atoll(query_text(req, "from_ms").c_str());
    q.to_ms = atoll(query_text(req, "to_ms").c_str());
    q.source = q_src.c_str(), q.kind = q_kind.c_str(), q.after = q_after.c_str();
    q.limit = QML_CAST(uint32_t, atoi(query_text(req, "limit").c_str()));
    char * out = nullptr;
    if (seg.size() == 1 && seg[0] == "signals")
    {
        if (cmd == EVHTTP_REQ_GET)
            {
            const qml_status_t st_ = qml_train_expert_signals_get(s->te, &who, &out);
            return reply(st_, out, 200);
        }
        if (cmd != EVHTTP_REQ_PUT)
            return bad_method();
        const std::string b(body, n_body);
        const qml_status_t st = qml_train_expert_signals_put(s->te, &who, b.c_str());
        if (st != QML_OK)
            return send_status(req, st);
        {
            const qml_status_t st_ = qml_train_expert_signals_get(s->te, &who, &out);
            return reply(st_, out, 200);
        }
    }
    if (seg.size() == 1 && seg[0] == "export")
    {
        // training data (format qml-train-1): a header line, then per unit its line, its rows in time
        // order and the exchanges of its chat sessions (the owner's sessions, RIG index rows within the unit's time)
        if (cmd != EVHTTP_REQ_GET)
            return bad_method();
        if (who.role == QML_PRINCIPAL_USER)
            return send_error(req, 403, "export: tenant administrators, services and root", "permission_denied");
        std::vector<std::string> ids;
        const std::string list = query_text(req, "units");
        for (size_t i = 0; i < list.size();)
        {
            size_t k = list.find(',', i);
            if (k == std::string::npos)
                k = list.size();
            if (k > i)
                ids.push_back(list.substr(i, k - i));
            i = k + 1;
        }
        const std::string format = query_text(req, "format");
        if (ids.empty() || (!format.empty() && format != "qml-train-1"))
            return send_error(req, 400, "export: units=id,id (format qml-train-1)", "invalid_request_error");
        qml_store_t * st = qml_engine_store(s->e);
        const qml_model_base_t * mb = qml_engine_model(s->e);
        std::string fp;
        for (size_t i = 0; mb && i < QML_FINGERPRINT_SIZE; i++)
        {
            char h[3];
            snprintf(h, sizeof h, "%02x", mb->fingerprint[i]);
            fp += h;
        }
        std::string b = "{\"format\":\"qml-train-1\",\"model\":";
        qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
        b += ",\"model_fp\":\"" + fp + "\",\"adapter_id\":\"\",\"tenant\":";
        qml_json_escape(b, who.tenant_id, strlen(who.tenant_id));
        b += ",\"units\":" + std::to_string(ids.size()) + "}\n";
        for (const std::string & id : ids)
        {
            char * u = nullptr;
            qml_status_t r = qml_train_expert_unit_get(s->te, &who, id.c_str(), &u);
            if (r != QML_OK)
                return send_status(req, r);
            const std::string unit = u;
            free(u);
            qml_json_t uj;
            qml_json_parse(unit.data(), unit.size(), &uj, nullptr);
            b += "{\"type\":\"unit\"," + unit.substr(1) + "\n";
            // rows, a page at a time
            std::string after;
            for (;;)
            {
                qml_train_expert_query_t rq{};
                rq.after = after.c_str(), rq.limit = 10000;
                char * rows = nullptr;
                if ((r = qml_train_expert_rows_list(s->te, &who, id.c_str(), &rq, &rows)) != QML_OK)
                    return send_status(req, r);
                qml_json_t rj;
                const bool ok = qml_json_parse(rows, strlen(rows), &rj, nullptr);
                free(rows);
                const qml_json_t * arr = ok ? rj.get("rows") : nullptr;
                if (!arr || arr->arr.empty())
                    break;
                for (const qml_json_t & x : arr->arr)
                {
                    const std::string row = qml_json_dump(x);
                    b += "{\"type\":\"row\",\"unit\":\"" + id + "\"," + row.substr(1) + "\n";
                }
                after = std::to_string(QML_CAST(int64_t, arr->arr.back().get("id")->num));
                if (arr->arr.size() < 10000)
                    break;
            }
            // the exchanges of the unit's chat sessions within its time
            const qml_json_t * sids = uj.get("session_ids"), * owner = uj.get("owner"), * tenant = uj.get("tenant");
            const qml_json_t * t0 = uj.get("start_ms"), * t1 = uj.get("end_ms");
            const int64_t from_us = t0 ? QML_CAST(int64_t, t0->num) * 1000 : 0;
            const int64_t to_us = t1 && t1->kind == qml_json_t::NUM ? QML_CAST(int64_t, t1->num) * 1000 : INT64_MAX;
            for (size_t k = 0; st && sids && sids->kind == qml_json_t::ARR && k < sids->arr.size(); k++)
            {
                const std::string & sid = sids->arr[k].str;
                qml_identity_t sidn;
                if (sids->arr[k].kind != qml_json_t::STR ||
                    qml_identity_set(&sidn, tenant ? tenant->str.c_str() : "", owner ? owner->str.c_str() : "", "", sid.c_str()) != QML_OK)
                    continue;
                uint8_t dek[32];
                int enc = 0;
                if (st->ops->session_dek && st->ops->session_dek(st, sidn.hash, dek, &enc) == QML_OK && enc)
                {
                    memset(dek, 0, sizeof dek);
                    return send_error(req, 409, "export: session " + sid + " of unit " + id + " is encrypted", "invalid_request_error");
                }
                memset(dek, 0, sizeof dek);
                const int k_max = 16384;
                std::vector<int64_t> mids(k_max), turns(k_max), cus(k_max);
                int n = 0;
                if (!st->ops->rig_time_rows ||
                    st->ops->rig_time_rows(st, sidn.hash, from_us, to_us, k_max, mids.data(), turns.data(), cus.data(), &n) != QML_OK)
                    continue;
                for (int i = 0; i < n; i++)
                {
                    uint64_t oh = 0;
                    int64_t tn = 0, cu = 0;
                    char * ctext = nullptr;
                    if (st->ops->rig_row(st, mids[QML_CAST(size_t, i)], &oh, &tn, &cu, &ctext) != QML_OK || !ctext)
                    {
                        free(ctext);
                        continue;
                    }
                    // the indexed form: "user: U\nassistant: A", or "user: U" for a turn answered from memory
                    std::string t(ctext), user, asst;
                    free(ctext);
                    const size_t at = t.find("\nassistant: ");
                    user = t.substr(0, at);
                    if (user.compare(0, 6, "user: ") == 0)
                        user = user.substr(6);
                    b += "{\"type\":\"exchange\",\"unit\":\"" + id + "\",\"session\":";
                    qml_json_escape(b, sid.data(), sid.size());
                    b += ",\"t_ms\":" + std::to_string(cus[QML_CAST(size_t, i)] / 1000) + ",\"turn\":" + std::to_string(turns[QML_CAST(size_t, i)]) + ",\"user\":";
                    qml_json_escape(b, user.data(), user.size());
                    b += ",\"assistant\":";
                    if (at == std::string::npos)
                        b += "null";
                    else
                    {
                        asst = t.substr(at + 12);
                        qml_json_escape(b, asst.data(), asst.size());
                    }
                    b += "}\n";
                }
            }
        }
        evkeyvalq * oh = evhttp_request_get_output_headers(req);
        evhttp_add_header(oh, "Content-Type", "application/x-ndjson");
        evbuffer * ob = evbuffer_new();
        evbuffer_add(ob, b.data(), b.size());
        evhttp_send_reply(req, 200, "OK", ob);
        evbuffer_free(ob);
        return;
    }
    if (seg.size() >= 2 && seg[0] == "notes" && seg.size() <= 3)
    {
        // expert notes: one note, its approval into a knowledge collection, its rejection
        const int64_t nid = atoll(seg[1].c_str());
        if (seg.size() == 2)
        {
            if (cmd != EVHTTP_REQ_GET)
                return bad_method();
            const qml_status_t st_ = qml_train_expert_note_get(s->te, &who, nid, &out);
            return reply(st_, out, 200);
        }
        if (cmd != EVHTTP_REQ_POST)
            return bad_method();
        if (seg[2] == "reject")
        {
            if (who.role == QML_PRINCIPAL_USER)
                return send_error(req, 403, "reject: tenant administrators, services and root", "permission_denied");
            const std::string reason = text(&j, "reason");
            const qml_status_t st_ = qml_train_expert_note_decide(s->te, &who, nid, 0, nullptr, 0, reason.c_str(), &out);
            return reply(st_, out, 200);
        }
        if (seg[2] != "approve")
            return send_error(req, 404, "no such path", "invalid_request_error");
        qml_knowledge_t * kn = qml_engine_knowledge(s->e);
        if (!kn)
            return send_error(req, 501, "approve: reference data is not available (knowledge.db could not be opened)", "server_error");
        const std::string coll = text(&j, "collection");
        if (coll.empty())
            return send_error(req, 400, "approve: collection (the knowledge collection the note goes to)", "invalid_request_error");
        qml_status_t st = qml_train_expert_note_check(s->te, &who, nid);
        if (st != QML_OK)
            return send_status(req, st);
        if ((st = qml_train_expert_note_get(s->te, &who, nid, &out)) != QML_OK)
            return send_status(req, st);
        qml_json_t nj;
        const bool parsed = qml_json_parse(out, strlen(out), &nj, nullptr);
        free(out);
        out = nullptr;
        if (!parsed)
            return send_error(req, 500, "approve: the note could not be read", "server_error");
        // the reviewer may reword the note; the record's source names the unit and the note
        const std::string body_text = text(&j, "text").empty() ? text(&nj, "text") : text(&j, "text");
        const std::string title = text(&j, "title"), source = "train_expert:" + text(&nj, "unit") + "#" + std::to_string(nid);
        const uint32_t dim = qml_engine_embed_dim(s->e);
        std::vector<float> v(dim);
        const char * tp = body_text.c_str();
        const size_t tl = body_text.size();
        uint64_t n_tok = 0;
        const bool have_v = dim && qml_engine_embed(s->e, &tp, &tl, 1, v.data(), &n_tok) == QML_OK;
        const char * so = source.c_str(), * ti = title.c_str();
        int64_t rec = 0;
        if ((st = qml_kn_rec_add(kn, &who, coll.c_str(), 1, &tp, &so, &ti, have_v ? v.data() : nullptr, have_v ? dim : 0, &rec)) != QML_OK)
            return send_status(req, st);
        const qml_status_t st_ = qml_train_expert_note_decide(s->te, &who, nid, 1, coll.c_str(), rec, nullptr, &out);
        return reply(st_, out, 200);
    }
    if (seg.empty() || seg[0] != "units" || seg.size() > 3)
        return send_error(req, 404, "no such path", "invalid_request_error");
    if (seg.size() == 1)
    {
        if (cmd == EVHTTP_REQ_GET)
            {
            const qml_status_t st_ = qml_train_expert_unit_list(s->te, &who, &q, &out);
            return reply(st_, out, 200);
        }
        if (cmd != EVHTTP_REQ_POST)
            return bad_method();
        const std::string kind = text(&j, "kind"), source = text(&j, "source"), title = text(&j, "title");
        const std::string sids = raw(j.get("session_ids")), meta = raw(j.get("meta"));
        qml_train_expert_unit_new_t u{};
        u.kind = kind.c_str(), u.source = source.c_str(), u.title = title.c_str();
        u.session_ids = sids.empty() ? nullptr : sids.c_str();
        u.meta = meta.empty() ? nullptr : meta.c_str();
        u.start_ms = num(&j, "start_ms");
        {
            const qml_status_t st_ = qml_train_expert_unit_start(s->te, &who, &u, &out);
            return reply(st_, out, 201);
        }
    }
    const std::string & id = seg[1];
    if (seg.size() == 2)
    {
        if (cmd != EVHTTP_REQ_GET)
            return bad_method();
        {
            const qml_status_t st_ = qml_train_expert_unit_get(s->te, &who, id.c_str(), &out);
            return reply(st_, out, 200);
        }
    }
    if (seg[2] == "end")
    {
        if (cmd != EVHTTP_REQ_POST)
            return bad_method();
        const std::string status = text(&j, "status"), judgment = raw(j.get("judgment"));
        {
            const qml_status_t st_ = qml_train_expert_unit_end(s->te, &who, id.c_str(), status.c_str(), num(&j, "end_ms"), judgment.empty() ? nullptr : judgment.c_str(),
                                               &out);
            return reply(st_, out, 200);
        }
    }
    if (seg[2] == "notes")
    {
        if (cmd == EVHTTP_REQ_GET)
        {
            const qml_status_t st_ = qml_train_expert_note_list(s->te, &who, id.c_str(), &out);
            return reply(st_, out, 200);
        }
        if (cmd != EVHTTP_REQ_POST)
            return bad_method();
        const std::string note = text(&j, "text"), role = text(&j, "role");
        const qml_status_t st_ = qml_train_expert_note_add(s->te, &who, id.c_str(), note.c_str(), num(&j, "from_ms"), num(&j, "to_ms"), role.c_str(), &out);
        return reply(st_, out, 201);
    }
    if (seg[2] != "rows")
        return send_error(req, 404, "no such path", "invalid_request_error");
    if (cmd == EVHTTP_REQ_GET)
        {
            const qml_status_t st_ = qml_train_expert_rows_list(s->te, &who, id.c_str(), &q, &out);
            return reply(st_, out, 200);
        }
    if (cmd != EVHTTP_REQ_POST)
        return bad_method();
    const qml_json_t * rows = j.get("rows");
    if (!rows || rows->kind != qml_json_t::ARR)
        return send_error(req, 400, "rows: an array", "invalid_request_error");
    // the texts the rows point at live here while the call runs
    std::vector<std::string> keep;
    keep.reserve(rows->arr.size() * 5);
    std::vector<qml_train_expert_row_t> rs(rows->arr.size());
    auto hold = [&](const std::string & v) -> const char * {
        if (v.empty())
            return nullptr;
        keep.push_back(v);
        return keep.back().c_str();
    };
    for (size_t i = 0; i < rows->arr.size(); i++)
    {
        const qml_json_t & x = rows->arr[i];
        if (x.kind != qml_json_t::OBJ)
            return send_error(req, 400, "rows[" + std::to_string(i) + "]: an object", "invalid_request_error");
        rs[i] = {};
        rs[i].t_ms = num(&x, "t_ms");
        rs[i].kind = hold(text(&x, "kind"));
        rs[i].source = hold(text(&x, "source"));
        rs[i].values = hold(raw(x.get("values")));
        rs[i].blob = hold(text(&x, "blob"));
        rs[i].blob_type = hold(text(&x, "blob_type"));
    }
    const qml_status_t st = qml_train_expert_rows_add(s->te, &who, id.c_str(), rs.data(), rs.size());
    if (st != QML_OK)
        return send_status(req, st);
    send_json(req, 200, "{\"added\":" + std::to_string(rs.size()) + "}");
}

//------------------------------------------------------------
//Func : handle_knowledge
//the reference-data API:
//  GET / POST            /v1/qml/knowledge/collections
//  GET / DELETE          /v1/qml/knowledge/collections/{id}                 (?tenant= for another tenant)
//  GET                   /v1/qml/knowledge/collections/{id}/members
//  PUT / DELETE          /v1/qml/knowledge/collections/{id}/members/{user}
//  GET / POST / DELETE   /v1/qml/knowledge/collections/{id}/records         (DELETE ?source=)
//  GET / DELETE          /v1/qml/knowledge/collections/{id}/records/{rec_id}
//  GET / PUT             /v1/qml/knowledge/settings                         (?chat_id= / body chat_id)
//  POST                  /v1/qml/knowledge/search
//  in: io; req; who; path — after "/v1/qml/knowledge"; cmd
// out: none
//------------------------------------------------------------
void handle_knowledge(io_t * io, evhttp_request * req, const qml_principal_t & who, const std::string & path, evhttp_cmd_type cmd)
{
    qml_server * s = io->srv;
    qml_knowledge_t * kn = qml_engine_knowledge(s->e);
    if (!kn)
        return send_error(req, 501, "reference data is not available (knowledge.db could not be opened)", "server_error");
    std::vector<std::string> seg;
    for (size_t i = 1; i <= path.size();)
    {
        size_t j = path.find('/', i);
        if (j == std::string::npos)
            j = path.size();
        if (j > i)
            seg.push_back(path.substr(i, j - i));
        i = j + 1;
    }
    qml_json_t j;
    const bool upload = seg.size() == 3 && seg[0] == "collections" && seg[2] == "files";   // the body is a file
    if ((cmd == EVHTTP_REQ_POST || cmd == EVHTTP_REQ_PUT) && !upload)
    {
        evbuffer * inb = evhttp_request_get_input_buffer(req);
        const size_t n = evbuffer_get_length(inb);
        const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
        std::string err;
        if (n && (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ))
            return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    }
    auto text = [&](const char * k) {
        const qml_json_t * v = j.get(k);
        return v && v->kind == qml_json_t::STR ? v->str : std::string();
    };
    auto boolean = [&](const char * k, bool def) {
        const qml_json_t * v = j.get(k);
        return v && v->kind == qml_json_t::BOOL ? v->b : def;
    };
    auto bad_method = [&]() { send_error(req, 405, "method not allowed here", "invalid_request_error"); };
    // settings and search
    if (seg.size() == 1 && seg[0] == "settings")
    {
        if (cmd == EVHTTP_REQ_GET)
        {
            char * keys = nullptr;
            int rig = 1, found = 0;
            const std::string chat = query_text(req, "chat_id");
            qml_status_t st = qml_kn_settings_get(kn, &who, chat.c_str(), &keys, &rig, &found);
            if (st != QML_OK)
                return send_status(req, st);
            std::string b = "{\"chat_id\":";
            qml_json_escape(b, chat.data(), chat.size());
            b += std::string(",\"own\":") + (found ? "true" : "false") + ",\"rig\":" + (rig ? "true" : "false") + ",\"collections\":[";
            // the files chosen for the chat (their reference collections "f-<hex>") are listed apart, as attachment ids
            std::string files;
            bool first = true;
            for (const char * a = keys; a && *a;)
            {
                const char * e = strchr(a, '\n');
                const size_t len = e ? QML_CAST(size_t, e - a) : strlen(a);
                const std::string k(a, len);
                const size_t sl = k.find('/');
                const std::string cid = sl == std::string::npos ? k : k.substr(sl + 1);
                if (cid.size() == 18 && cid.compare(0, 2, "f-") == 0)
                    files += (files.empty() ? "\"att_" : ",\"att_") + cid.substr(2) + "\"";
                else
                {
                    b += first ? "" : ",";
                    qml_json_escape(b, a, len);
                    first = false;
                }
                a = e ? e + 1 : a + len;
            }
            free(keys);
            return send_json(req, 200, b + "],\"attachments\":[" + files + "]}");
        }
        if (cmd != EVHTTP_REQ_PUT)
            return bad_method();
        std::vector<std::string> refs, files;
        if (!str_list(j.get("collections"), refs))
            return send_error(req, 400, "collections: an array of collection ids", "invalid_request_error");
        if (!str_list(j.get("attachments"), files))
            return send_error(req, 400, "attachments: an array of attachment ids", "invalid_request_error");
        if (has_file_ref(refs))
            return send_error(req, 400, "collections: the index of an attached file is chosen with attachments", "invalid_request_error");
        // files the chat refers to (RAG): their reference collections, indexed in the background if not yet
        for (const std::string & f : files)
        {
            if (!att_index_enqueue(s, who, f))
                return send_error(req, 404, "no attachment " + f + " of this user (or no reference data store)", "invalid_request_error");
            if (!att_encrypted(s, who, f))
                refs.push_back(att_coll_id(f));
        }
        std::vector<const char *> rp;
        for (const auto & r : refs)
            rp.push_back(r.c_str());
        const std::string chat = text("chat_id");
        const qml_status_t st = qml_kn_settings_put(kn, &who, chat.c_str(), rp.data(), rp.size(), boolean("rig", true));
        return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : send_status(req, st);
    }
    // the change log of the reference data (tenant administrators: their tenant's; root: all)
    if (seg.size() == 1 && seg[0] == "log")
    {
        if (cmd != EVHTTP_REQ_GET)
            return bad_method();
        qml_kn_change_t * v = nullptr;
        size_t n = 0;
        const uint64_t lim = std::min<uint64_t>(std::max<uint64_t>(query_u64(req, "limit", 200), 1), 1000);
        const qml_status_t st = qml_kn_changes(kn, &who, query_text(req, "collection").c_str(), QML_CAST(int64_t, query_u64(req, "after", 0)),
                                               QML_CAST(uint32_t, lim), &v, &n);
        if (st != QML_OK)
            return send_status(req, st);
        std::string b = "{\"changes\":[";
        for (size_t i = 0; i < n; i++)
        {
            b += i ? ",{\"seq\":" : "{\"seq\":";
            b += std::to_string(v[i].seq) + ",\"t_us\":" + std::to_string(v[i].at_us) + ",\"actor\":";
            qml_json_escape(b, v[i].actor, strlen(v[i].actor));
            b += ",\"action\":";
            qml_json_escape(b, v[i].action, strlen(v[i].action));
            b += ",\"collection\":";
            qml_json_escape(b, v[i].coll_key, strlen(v[i].coll_key));
            b += ",\"detail\":";
            qml_json_escape(b, v[i].detail, strlen(v[i].detail));
            b += "}";
        }
        const int64_t next = n ? v[n - 1].seq : QML_CAST(int64_t, query_u64(req, "after", 0));
        free(v);
        return send_json(req, 200, b + "],\"next\":" + std::to_string(next) + "}");
    }
    // an agent's default collections (its chats without a setting of their own; before the user's default)
    if (seg.size() == 2 && seg[0] == "agents")
    {
        const std::string agent = seg[1];
        if (cmd == EVHTTP_REQ_GET)
        {
            char * keys = nullptr;
            int rig = 1, found = 0;
            const qml_status_t st = qml_kn_agent_get(kn, &who, agent.c_str(), &keys, &rig, &found);
            if (st != QML_OK)
                return send_status(req, st);
            std::string b = "{\"agent\":";
            qml_json_escape(b, agent.data(), agent.size());
            b += std::string(",\"stored\":") + (found ? "true" : "false") + ",\"rig\":" + (rig ? "true" : "false") + ",\"collections\":[";
            bool first = true;
            for (const char * a = keys; a && *a;)
            {
                const char * e = strchr(a, '\n');
                const size_t len = e ? QML_CAST(size_t, e - a) : strlen(a);
                b += first ? "" : ",";
                qml_json_escape(b, a, len);
                first = false;
                a = e ? e + 1 : a + len;
            }
            free(keys);
            return send_json(req, 200, b + "]}");
        }
        if (cmd == EVHTTP_REQ_DELETE)
        {
            const qml_status_t st = qml_kn_agent_delete(kn, &who, agent.c_str());
            return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : send_status(req, st);
        }
        if (cmd != EVHTTP_REQ_PUT)
            return bad_method();
        std::vector<std::string> refs;
        if (!str_list(j.get("collections"), refs))
            return send_error(req, 400, "collections: an array of collection ids", "invalid_request_error");
        std::vector<const char *> rp;
        for (const auto & r : refs)
            rp.push_back(r.c_str());
        const qml_status_t st = qml_kn_agent_put(kn, &who, agent.c_str(), rp.data(), rp.size(), boolean("rig", true));
        return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : send_status(req, st);
    }
    if (seg.size() == 1 && seg[0] == "search")
    {
        if (cmd != EVHTTP_REQ_POST)
            return bad_method();
        kjob_t * m = new kjob_t;
        m->who = who;
        m->search = true;
        m->query = text("query");
        m->chat_key = text("chat_id");
        const qml_json_t * kv = j.get("k");
        m->k = kv && kv->kind == qml_json_t::NUM && kv->num >= 1 && kv->num <= 50 ? QML_CAST(uint32_t, kv->num) : 5;
        if (!m->query.empty() && str_list(j.get("collections"), m->refs) && has_file_ref(m->refs))
        {
            delete m;
            return send_error(req, 400, "collections: the index of an attached file is chosen with attachments", "invalid_request_error");
        }
        if (m->query.empty() || !str_list(j.get("collections"), m->refs))
        {
            delete m;
            return send_error(req, 400, "query: text; collections: an array of collection ids (or chat_id / the default)",
                              "invalid_request_error");
        }
        return kjob_start(io, req, m);
    }
    if (seg.empty() || seg[0] != "collections")
        return send_error(req, 404, "unknown knowledge path", "invalid_request_error");
    if (seg.size() == 1)
    {
        if (cmd == EVHTTP_REQ_GET)
        {
            qml_kn_coll_t * v = nullptr;
            size_t n = 0;
            qml_status_t st = qml_kn_coll_list(kn, &who, &v, &n);
            if (st != QML_OK)
                return send_status(req, st);
            // the reference collections of attached files ("f-<hex>") belong to the file library: listed with files=1
            const bool with_files = query_text(req, "files") == "1";
            std::string b = "{\"collections\":[";
            bool first = true;
            for (size_t i = 0; i < n; i++)
            {
                if (!with_files && strlen(v[i].coll_id) == 18 && !strncmp(v[i].coll_id, "f-", 2))
                    continue;
                b += (first ? "" : ",") + coll_json(v[i]);
                first = false;
            }
            free(v);
            return send_json(req, 200, b + "]}");
        }
        if (cmd != EVHTTP_REQ_POST)
            return bad_method();
        qml_kn_coll_t c;
        memset(&c, 0, sizeof c);
        const std::string layer = text("layer");
        c.layer = layer == "system" ? QML_KN_SYSTEM : layer == "task" ? QML_KN_TASK : layer == "user" ? QML_KN_USER
                : layer == "agent" ? QML_KN_AGENT : 255;
        snprintf(c.coll_id, sizeof c.coll_id, "%s", text("id").c_str());
        snprintf(c.tenant_id, sizeof c.tenant_id, "%s", text("tenant").c_str());
        snprintf(c.owner, sizeof c.owner, "%s", text("owner").c_str());
        snprintf(c.name, sizeof c.name, "%s", text("name").c_str());
        snprintf(c.description, sizeof c.description, "%s", text("description").c_str());
        if (text("id").size() >= QML_KN_ID_MAX || c.layer == 255)
            return send_error(req, 400, "id (1-63 of [A-Za-z0-9_.-]) and layer (system / task / user / agent) required", "invalid_request_error");
        const qml_status_t st = qml_kn_coll_create(kn, &who, &c);
        const std::string key = std::string(c.tenant_id[0] ? c.tenant_id : who.tenant_id) + "/" + c.coll_id;
        kn_audit(s, who, key, st == QML_OK);
        if (st != QML_OK)
            return send_status(req, st);
        qml_kn_coll_t out;
        const qml_status_t got = qml_kn_coll_get(kn, &who, key.c_str(), &out);
        if (got != QML_OK)
            return send_status(req, got);
        return send_json(req, 200, coll_json(out));
    }
    // one collection: "id" (the caller's tenant, then "*") or ?tenant= for another tenant (ROOT)
    const std::string tenant = query_text(req, "tenant");
    const std::string ref = tenant.empty() ? seg[1] : tenant + "/" + seg[1];
    qml_kn_coll_t c;
    qml_status_t st = qml_kn_coll_get(kn, &who, ref.c_str(), &c);
    if (st != QML_OK)
        return send_status(req, st);
    const std::string key = std::string(c.tenant_id) + "/" + c.coll_id;
    if (seg.size() == 2)
    {
        if (cmd == EVHTTP_REQ_GET)
            return send_json(req, 200, coll_json(c));
        if (cmd != EVHTTP_REQ_DELETE)
            return bad_method();
        st = qml_kn_coll_delete(kn, &who, key.c_str());
        kn_audit(s, who, key, st == QML_OK);
        return st == QML_OK ? send_json(req, 200, "{\"deleted\":true}") : send_status(req, st);
    }
    if (seg[2] == "members")
    {
        if (seg.size() == 3 && cmd == EVHTTP_REQ_GET)
        {
            qml_kn_member_t * v = nullptr;
            size_t n = 0;
            st = qml_kn_member_list(kn, &who, key.c_str(), &v, &n);
            if (st != QML_OK)
                return send_status(req, st);
            std::string b = "{\"members\":[";
            for (size_t i = 0; i < n; i++)
            {
                b += (i ? "," : "") + std::string("{\"user\":");
                qml_json_escape(b, v[i].user_id, strlen(v[i].user_id));
                b += std::string(",\"write\":") + (v[i].can_write ? "true" : "false") + "}";
            }
            free(v);
            return send_json(req, 200, b + "]}");
        }
        if (seg.size() != 4)
            return bad_method();
        if (cmd == EVHTTP_REQ_PUT)
            st = qml_kn_member_put(kn, &who, key.c_str(), seg[3].c_str(), boolean("write", false) ? 1 : 0);
        else if (cmd == EVHTTP_REQ_DELETE)
            st = qml_kn_member_delete(kn, &who, key.c_str(), seg[3].c_str());
        else
            return bad_method();
        kn_audit(s, who, key, st == QML_OK);
        return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : send_status(req, st);
    }
    if (seg[2] == "files" && seg.size() == 3)
    {
        if (cmd != EVHTTP_REQ_POST)
            return bad_method();
        return knowledge_upload(io, req, who, key);
    }
    if (seg[2] != "records")
        return send_error(req, 404, "unknown knowledge path", "invalid_request_error");
    if (seg.size() == 4)
    {
        const int64_t rec_id = strtoll(seg[3].c_str(), nullptr, 10);
        if (cmd == EVHTTP_REQ_GET)
        {
            qml_kn_rec_t meta;
            char * t = nullptr;
            st = qml_kn_rec_get(kn, &who, key.c_str(), rec_id, &meta, &t);
            if (st != QML_OK)
                return send_status(req, st);
            std::string b = "{\"id\":" + std::to_string(meta.rec_id) + ",\"source\":";
            qml_json_escape(b, meta.source, strlen(meta.source));
            b += ",\"title\":";
            qml_json_escape(b, meta.title, strlen(meta.title));
            b += ",\"created\":" + std::to_string(meta.created_us / 1000000) + ",\"vector\":" + (meta.dim ? "true" : "false") +
                 ",\"text\":";
            qml_json_escape(b, t, strlen(t));
            free(t);
            return send_json(req, 200, b + "}");
        }
        if (cmd != EVHTTP_REQ_DELETE)
            return bad_method();
        st = qml_kn_rec_delete(kn, &who, key.c_str(), rec_id, nullptr, nullptr);
        kn_audit(s, who, key, st == QML_OK);
        return st == QML_OK ? send_json(req, 200, "{\"deleted\":1}") : send_status(req, st);
    }
    if (seg.size() != 3)
        return send_error(req, 404, "unknown knowledge path", "invalid_request_error");
    if (cmd == EVHTTP_REQ_GET)
    {
        qml_kn_rec_t * v = nullptr;
        size_t n = 0;
        const uint64_t after = QML_CAST(uint64_t, strtoull(query_text(req, "after").c_str(), nullptr, 10));
        const uint32_t limit = QML_CAST(uint32_t, strtoul(query_text(req, "limit").c_str(), nullptr, 10));
        st = qml_kn_rec_list(kn, &who, key.c_str(), QML_CAST(int64_t, after), limit ? limit : 100, &v, &n);
        if (st != QML_OK)
            return send_status(req, st);
        std::string b = "{\"records\":[";
        for (size_t i = 0; i < n; i++)
        {
            b += (i ? "," : "") + std::string("{\"id\":") + std::to_string(v[i].rec_id) + ",\"source\":";
            qml_json_escape(b, v[i].source, strlen(v[i].source));
            b += ",\"title\":";
            qml_json_escape(b, v[i].title, strlen(v[i].title));
            b += ",\"chars\":" + std::to_string(v[i].chars) + ",\"vector\":" + (v[i].dim ? "true" : "false") + "}";
        }
        free(v);
        return send_json(req, 200, b + "]}");
    }
    if (cmd == EVHTTP_REQ_DELETE)
    {
        const std::string source = query_text(req, "source");
        if (source.empty())
            return send_error(req, 400, "DELETE .../records needs ?source= (one record: .../records/{id})", "invalid_request_error");
        size_t n = 0;
        st = qml_kn_rec_delete(kn, &who, key.c_str(), 0, source.c_str(), &n);
        kn_audit(s, who, key, st == QML_OK);
        return st == QML_OK ? send_json(req, 200, "{\"deleted\":" + std::to_string(n) + "}") : send_status(req, st);
    }
    if (cmd != EVHTTP_REQ_POST)
        return bad_method();
    // records: each text cut into pieces of chunk_chars (default 1200), embedded off the loop
    const qml_json_t * recs = j.get("records");
    const qml_json_t * cc = j.get("chunk_chars");
    const size_t chunk = cc && cc->kind == qml_json_t::NUM && cc->num >= 100 && cc->num <= 8000 ? QML_CAST(size_t, cc->num) : 1200;
    // from_attachment: an attachment's text as records (the text is read on the worker: extraction / OCR may take time)
    if (const qml_json_t * fa = j.get("from_attachment"))
    {
        if (fa->kind != qml_json_t::STR || recs)
            return send_error(req, 400, "from_attachment: an attachment id, without records", "invalid_request_error");
        qml_attach_t * att = qml_engine_attachments(s->e);
        qml_attach_meta_t am;
        if (!att)
            return send_error(req, 501, "attachments are not available on this server", "server_error");
        if (qml_attach_get(att, &who, fa->str, &am, nullptr) != QML_OK)
            return send_error(req, 404, "no attachment " + fa->str + " of this user", "invalid_request_error");
        if (am.encrypted)
            return send_error(req, 400, "from_attachment: the file is stored encrypted (tenant encrypt_at_rest); reference data keeps "
                                        "text in the clear", "invalid_request_error");
        kjob_t * m = new kjob_t;
        m->who = who;
        m->ref = key;
        m->key = key;
        m->att_id = fa->str;
        m->chunk = chunk;
        return kjob_start(io, req, m);
    }
    if (!recs || recs->kind != qml_json_t::ARR || recs->arr.empty() || recs->arr.size() > 1000)
        return send_error(req, 400, "records: an array of 1-1000 {text, source, title}", "invalid_request_error");
    kjob_t * m = new kjob_t;
    m->who = who;
    m->ref = key;
    m->key = key;
    for (const auto & r : recs->arr)
    {
        const qml_json_t * t = r.get("text");
        if (r.kind != qml_json_t::OBJ || !t || t->kind != qml_json_t::STR)
        {
            delete m;
            return send_error(req, 400, "every record needs a text", "invalid_request_error");
        }
        const qml_json_t * so = r.get("source");
        const qml_json_t * ti = r.get("title");
        for (const std::string & piece : chunks_of(t->str, chunk))
        {
            m->texts.push_back(piece);
            m->sources.push_back(so && so->kind == qml_json_t::STR ? so->str.substr(0, QML_KN_SOURCE_MAX - 1) : "");
            m->titles.push_back(ti && ti->kind == qml_json_t::STR ? ti->str.substr(0, QML_KN_SOURCE_MAX - 1) : "");
        }
    }
    if (m->texts.empty() || m->texts.size() > 20000)
    {
        delete m;
        return send_error(req, 400, "records: no text, or more than 20000 pieces", "invalid_request_error");
    }
    kjob_start(io, req, m);
}
