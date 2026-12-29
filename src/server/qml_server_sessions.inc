// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_sessions.inc — attachments, session fork / forget / search / list / cost / RIG policy / title / delete.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : handle_attachments
//QML_API_ATTACHMENTS: POST (upload), GET (list), GET /{id}, GET /{id}/content, DELETE /{id}
//  in: s — server; req; who; sub — path after the prefix; cmd
// out: none
//------------------------------------------------------------
void handle_attachments(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & sub, evhttp_cmd_type cmd)
{
    qml_attach_t * att = qml_engine_attachments(s->e);
    if (!att)
        return send_error(req, 501, "attachments are not available on this server", "server_error");
    // members of the tenant's shared files (tenant administrators)
    if (sub == "/library/members")
    {
        if (who.role != QML_PRINCIPAL_TENANT && who.role != QML_PRINCIPAL_ROOT)
            return send_error(req, 403, "members: tenant administrators only", "permission_error");
        if (cmd == EVHTTP_REQ_PUT)
        {
            evbuffer * inb = evhttp_request_get_input_buffer(req);
            const size_t n = evbuffer_get_length(inb);
            const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
            qml_json_t j;
            const qml_json_t * mv = n && qml_json_parse(body, n, &j, nullptr) && j.kind == qml_json_t::OBJ ? j.get("members") : nullptr;
            if (!mv || mv->kind != qml_json_t::ARR || mv->arr.size() > 10000)
                return send_error(req, 400, "members: an array of {user, write}", "invalid_request_error");
            std::vector<qml_attach_member_t> v;
            for (const qml_json_t & x : mv->arr)
            {
                const qml_json_t * u = x.get("user");
                const qml_json_t * w = x.get("write");
                if (!u || u->kind != qml_json_t::STR)
                    return send_error(req, 400, "members: each {user, write}", "invalid_request_error");
                qml_attach_member_t m;
                m.user = u->str;
                m.can_write = w && w->kind == qml_json_t::BOOL && w->b;
                v.push_back(m);
            }
            const qml_status_t r = qml_attach_members_put(att, &who, v);
            if (QML_STATUS_CODE(r) == QML_E_INVALID_ARG)
                return send_error(req, 400, qml_last_error_detail(), "invalid_request_error");
            return r == QML_OK ? send_json(req, 200, "{\"ok\":true}") : send_status(req, r);
        }
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET or PUT", "invalid_request_error");
        std::vector<qml_attach_member_t> v;
        const qml_status_t r = qml_attach_members_get(att, &who, &v);
        if (r != QML_OK)
            return send_status(req, r);
        std::string b = "{\"members\":[";
        for (size_t i = 0; i < v.size(); i++)
        {
            b += i ? ",{\"user\":" : "{\"user\":";
            qml_json_escape(b, v[i].user.data(), v[i].user.size());
            b += std::string(",\"write\":") + (v[i].can_write ? "true" : "false") + "}";
        }
        return send_json(req, 200, b + "]}");
    }
    // an agent's default files (tenant files; tenant administrators set them, callers of the tenant read the list)
    if (sub.compare(0, 8, "/agents/") == 0)
    {
        const std::string agent = sub.substr(8);
        if (agent.empty() || agent.size() >= QML_AGENT_ID_MAX || agent.find('/') != std::string::npos)
            return send_error(req, 400, "agents: /agents/{agent}", "invalid_request_error");
        if (cmd == EVHTTP_REQ_GET)
        {
            std::vector<std::string> v;
            const qml_status_t r = qml_attach_agent_get(att, &who, agent, &v);
            if (r != QML_OK && QML_STATUS_CODE(r) != QML_E_NOT_FOUND)
                return send_status(req, r);
            std::string b = "{\"agent\":";
            qml_json_escape(b, agent.data(), agent.size());
            b += ",\"attachments\":[";
            for (size_t i = 0; i < v.size(); i++)
                b += (i ? ",\"" : "\"") + v[i] + "\"";
            return send_json(req, 200, b + "]}");
        }
        if (cmd == EVHTTP_REQ_DELETE)
        {
            const qml_status_t r = qml_attach_agent_delete(att, &who, agent);
            if (QML_STATUS_CODE(r) == QML_E_DENIED)
                return send_error(req, 403, qml_last_error_detail(), "permission_error");
            return r == QML_OK ? send_json(req, 200, "{\"ok\":true}") : send_status(req, r);
        }
        if (cmd != EVHTTP_REQ_PUT)
            return send_error(req, 405, "GET, PUT or DELETE", "invalid_request_error");
        evbuffer * inb = evhttp_request_get_input_buffer(req);
        const size_t n = evbuffer_get_length(inb);
        const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
        qml_json_t j;
        std::vector<std::string> v;
        if (!n || !qml_json_parse(body, n, &j, nullptr) || j.kind != qml_json_t::OBJ || !j.get("attachments") ||
            !str_list(j.get("attachments"), v))
            return send_error(req, 400, "agents: {\"attachments\": [\"att_...\"]}", "invalid_request_error");
        const qml_status_t r = qml_attach_agent_put(att, &who, agent, v);
        if (QML_STATUS_CODE(r) == QML_E_DENIED)
            return send_error(req, 403, qml_last_error_detail(), "permission_error");
        if (QML_STATUS_CODE(r) == QML_E_INVALID_ARG)
            return send_error(req, 400, qml_last_error_detail(), "invalid_request_error");
        if (r != QML_OK)
            return send_status(req, r);
        // the reference index of each file (RAG), built in the background before the agent's first chat
        for (const std::string & f : v)
            att_index_enqueue(s, who, f);
        return send_json(req, 200, "{\"ok\":true}");
    }
    // the change log of the library: administrators their tenant's, users their own files' and changes
    if (sub == "/log")
    {
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET", "invalid_request_error");
        std::vector<qml_attach_change_t> v;
        const qml_status_t r = qml_attach_changes(att, &who, QML_CAST(int64_t, query_u64(req, "after", 0)),
                                                  QML_CAST(uint32_t, std::min<uint64_t>(std::max<uint64_t>(query_u64(req, "limit", 200), 1), 1000)), &v);
        if (r != QML_OK)
            return send_status(req, r);
        std::string b = "{\"changes\":[";
        for (size_t i = 0; i < v.size(); i++)
        {
            b += (i ? ",{\"seq\":" : "{\"seq\":") + std::to_string(v[i].seq) + ",\"t_us\":" + std::to_string(v[i].t_us) + ",\"actor\":";
            qml_json_escape(b, v[i].actor.data(), v[i].actor.size());
            b += ",\"action\":\"" + v[i].action + "\",\"attachment\":\"" + v[i].att_id + "\",\"detail\":";
            qml_json_escape(b, v[i].detail.data(), v[i].detail.size());
            b += "}";
        }
        return send_json(req, 200, b + "],\"next\":" + std::to_string(v.empty() ? QML_CAST(int64_t, query_u64(req, "after", 0)) : v.back().seq) + "}");
    }
    if (sub.empty() || sub == "/")
    {
        if (cmd == EVHTTP_REQ_GET)
        {
            // the library: filters, newest first, pages by cursor ("<created>:<id>" of the previous page's last file)
            qml_attach_filter_t f;
            f.scope = query_text(req, "scope").empty() ? "user" : query_text(req, "scope");
            if (f.scope != "user" && f.scope != "tenant" && f.scope != "all")
                return send_error(req, 400, "scope: user, tenant or all", "invalid_request_error");
            f.chat_id = query_text(req, "chat_id");
            f.name_part = query_text(req, "q");
            f.mime_prefix = query_text(req, "type");
            f.tag = query_text(req, "tag");
            f.after = QML_CAST(int64_t, query_u64(req, "after", 0));
            f.before = QML_CAST(int64_t, query_u64(req, "before", 0));
            f.limit = QML_CAST(uint32_t, std::min<uint64_t>(std::max<uint64_t>(query_u64(req, "limit", 100), 1), 500));
            const std::string cur = query_text(req, "cursor");
            const size_t colon = cur.find(':');
            if (colon != std::string::npos)
            {
                f.cursor_created = strtoll(cur.substr(0, colon).c_str(), nullptr, 10);
                f.cursor_id = cur.substr(colon + 1);
            }
            std::vector<qml_attach_meta_t> v;
            bool more = false;
            const qml_status_t r = qml_attach_find(att, &who, f, &v, &more);
            if (r != QML_OK)
                return send_status(req, r);
            std::string b = "{\"attachments\":[";
            for (size_t i = 0; i < v.size(); i++)
                b += (i ? "," : "") + att_json(v[i]);
            b += "]";
            if (more && !v.empty())
                b += ",\"next_cursor\":\"" + std::to_string(v.back().created) + ":" + v.back().id + "\"";
            return send_json(req, 200, b + "}");
        }
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "GET or POST", "invalid_request_error");
        evbuffer * inb = evhttp_request_get_input_buffer(req);
        const size_t n = evbuffer_get_length(inb);
        const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
        const std::string type = header(req, "Content-Type");
        std::string data, name = query_text(req, "name"), part_type;
        if (type.compare(0, 19, "multipart/form-data") == 0)
        {
            std::string pn;
            if (!multipart_file(std::string(body ? body : "", n), type, &data, &pn, &part_type))
                return send_error(req, 400, "upload: no file part in the multipart body", "invalid_request_error");
            if (name.empty())
                name = pn;
        }
        else
        {
            data.assign(body ? body : "", n);
            part_type = type;
        }
        if (name.empty())
            name = "file";
        std::string chat = query_text(req, "chat_id");
        if (chat.empty())
            chat = header(req, "X-QML-Chat-Id");
        const std::string scope = query_text(req, "scope").empty() ? "user" : query_text(req, "scope");
        qml_attach_meta_t m;
        qml_status_t r = qml_attach_put(att, &who, chat, name, part_type, data.data(), data.size(), &m, scope);
        if (r != QML_OK)
            return QML_STATUS_CODE(r) == QML_E_INVALID_ARG ? send_error(req, 400, qml_last_error_detail(), "invalid_request_error")
                   : QML_STATUS_CODE(r) == QML_E_DENIED    ? send_error(req, 403, qml_last_error_detail(), "permission_error")
                   : QML_STATUS_CODE(r) == QML_E_QUOTA     ? send_error(req, 429, qml_last_error_detail(), "insufficient_quota")
                                                           : send_status(req, r);
        const std::string tags = query_text(req, "tags"), desc = query_text(req, "description");
        if (!tags.empty() || !desc.empty())
            qml_attach_update(att, &who, m.id, nullptr, tags.empty() ? nullptr : &tags, desc.empty() ? nullptr : &desc, &m);
        if (m.index_state.empty() && query_text(req, "index") != "false")
            att_index_enqueue(s, who, m.id);                    // the reference index (RAG) is made in the background
        qml_attach_get(att, &who, m.id, &m, nullptr);
        return send_json(req, 201, att_json(m));
    }
    std::string id = sub.substr(1), part;
    const size_t slash = id.find('/');
    if (slash != std::string::npos)
    {
        part = id.substr(slash + 1);
        id.resize(slash);
    }
    qml_attach_meta_t m;
    if (qml_attach_get(att, &who, id, &m, nullptr) != QML_OK)
        return send_error(req, 404, "no such attachment", "invalid_request_error");
    if (part.empty() && cmd == EVHTTP_REQ_DELETE)
    {
        const qml_status_t r = qml_attach_delete(att, &who, id);
        if (QML_STATUS_CODE(r) == QML_E_DENIED)
            return send_error(req, 403, qml_last_error_detail(), "permission_error");
        if (r != QML_OK)
            return send_error(req, 404, "no such attachment", "invalid_request_error");
        if (qml_knowledge_t * kn = qml_engine_knowledge(s->e))
        {
            const qml_principal_t o = att_owner(m);
            qml_kn_coll_delete(kn, &o, att_coll_id(id).c_str());   // its reference index goes with it
        }
        return send_json(req, 200, "{\"ok\":true}");
    }
    if (part.empty() && cmd == EVHTTP_REQ_PATCH)
    {
        evbuffer * inb = evhttp_request_get_input_buffer(req);
        const size_t n = evbuffer_get_length(inb);
        const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
        qml_json_t j;
        if (!body || !qml_json_parse(body, n, &j, nullptr) || j.kind != qml_json_t::OBJ)
            return send_error(req, 400, "a JSON object {name, tags, description}", "invalid_request_error");
        std::string nm, tg, ds;
        const qml_json_t * vn = j.get("name");
        const qml_json_t * vt = j.get("tags");
        const qml_json_t * vd = j.get("description");
        if ((vn && vn->kind != qml_json_t::STR) || (vd && vd->kind != qml_json_t::STR) ||
            (vt && vt->kind != qml_json_t::ARR && vt->kind != qml_json_t::STR))
            return send_error(req, 400, "name, description: strings; tags: an array of strings", "invalid_request_error");
        if (vn)
            nm = vn->str;
        if (vd)
            ds = vd->str;
        if (vt && vt->kind == qml_json_t::STR)
            tg = vt->str;
        else if (vt)
            for (const qml_json_t & x : vt->arr)
                if (x.kind == qml_json_t::STR)
                    tg += (tg.empty() ? "" : ",") + x.str;
        const qml_status_t r = qml_attach_update(att, &who, id, vn ? &nm : nullptr, vt ? &tg : nullptr, vd ? &ds : nullptr, &m);
        if (r != QML_OK)
            return QML_STATUS_CODE(r) == QML_E_INVALID_ARG ? send_error(req, 400, qml_last_error_detail(), "invalid_request_error")
                   : QML_STATUS_CODE(r) == QML_E_DENIED    ? send_error(req, 403, qml_last_error_detail(), "permission_error")
                                                           : send_status(req, r);
        return send_json(req, 200, att_json(m));
    }
    if (part == "copy")
    {
        // into the other scope: one's own file into the tenant library, or a tenant file into one's own
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST", "invalid_request_error");
        evbuffer * inb = evhttp_request_get_input_buffer(req);
        const size_t n = evbuffer_get_length(inb);
        const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
        qml_json_t j;
        const qml_json_t * sc = n && qml_json_parse(body, n, &j, nullptr) && j.kind == qml_json_t::OBJ ? j.get("scope") : nullptr;
        if (!sc || sc->kind != qml_json_t::STR)
            return send_error(req, 400, "scope: user or tenant", "invalid_request_error");
        qml_attach_meta_t c;
        const qml_status_t r = qml_attach_copy(att, &who, id, sc->str, &c);
        if (r != QML_OK)
            return QML_STATUS_CODE(r) == QML_E_INVALID_ARG ? send_error(req, 400, qml_last_error_detail(), "invalid_request_error")
                   : QML_STATUS_CODE(r) == QML_E_DENIED    ? send_error(req, 403, qml_last_error_detail(), "permission_error")
                                                           : send_status(req, r);
        if (c.index_state.empty())
            att_index_enqueue(s, who, c.id);
        qml_attach_get(att, &who, c.id, &c, nullptr);
        return send_json(req, 201, att_json(c));
    }
    if (part == "index")
    {
        // the reference index (RAG): POST makes it again, GET its state
        if (cmd == EVHTTP_REQ_POST)
        {
            if (m.index_state != "pending")
                qml_attach_index_put(att, id, "", 0, "");
            if (!att_index_enqueue(s, who, id))
                return send_error(req, 501, "no reference data store on this server", "server_error");
            qml_attach_get(att, &who, id, &m, nullptr);
            return send_json(req, 202, att_json(m));
        }
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET or POST", "invalid_request_error");
        return send_json(req, 200, att_json(m));
    }
    if (part == "text")
    {
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET", "invalid_request_error");
        std::string t;
        if (qml_attach_text_get(att, id, &t) != QML_OK)
        {
            // not read yet: the indexer reads it (text extraction or OCR off the request), ask again
            att_index_enqueue(s, who, id);
            return send_json(req, 202, "{\"state\":\"pending\",\"id\":\"" + id + "\"}");
        }
        size_t off = std::min<size_t>(query_u64(req, "offset", 0), t.size());
        while (off < t.size() && (QML_CAST(unsigned char, t[off]) & 0xC0) == 0x80)
            off++;
        const size_t lim = QML_CAST(size_t, std::min<uint64_t>(std::max<uint64_t>(query_u64(req, "limit", 65536), 1), 1u << 20));
        const std::string piece = qml_utf8_cut(t.substr(off), lim);
        std::string b = "{\"id\":\"" + id + "\",\"text\":";
        qml_json_escape(b, piece.data(), piece.size());
        b += ",\"offset\":" + std::to_string(off);
        if (off + piece.size() < t.size())
            b += ",\"next_offset\":" + std::to_string(off + piece.size());
        return send_json(req, 200, b + ",\"total_bytes\":" + std::to_string(t.size()) + "}");
    }
    if (!part.empty() && part != "content")
        return send_error(req, 404, "unknown attachment path", "invalid_request_error");
    if (cmd != EVHTTP_REQ_GET)
        return send_error(req, 405, "GET, PATCH or DELETE", "invalid_request_error");
    if (part.empty())
        return send_json(req, 200, att_json(m));
    std::string data;
    if (qml_attach_get(att, &who, id, &m, &data) != QML_OK)
        return send_error(req, 404, "no such attachment", "invalid_request_error");
    evkeyvalq * h = evhttp_request_get_output_headers(req);
    evhttp_add_header(h, "Content-Type", m.mime.c_str());
    std::string disp = "attachment; filename=\"";
    for (char ch : m.name)
        disp.push_back(ch == '"' || ch == '\\' || QML_CAST(unsigned char, ch) < 0x20 ? '_' : ch);
    disp += "\"";
    evhttp_add_header(h, "Content-Disposition", disp.c_str());
    evhttp_add_header(h, "X-Content-Type-Options", "nosniff");
    evbuffer * b = evbuffer_new();
    evbuffer_add(b, data.data(), data.size());
    evhttp_send_reply(req, 200, "OK", b);
    evbuffer_free(b);
}

//------------------------------------------------------------
//Type : fork_turns_t — turns collected for a fork
//------------------------------------------------------------
struct fork_turns_t
{
    std::vector<uint8_t>     role, archived;
    std::vector<std::string> text;
};

//------------------------------------------------------------
//Func : fork_collect
//export callback: one turn into the fork's list
//  in: user — fork_turns_t; t — turn
// out: none
//------------------------------------------------------------
void fork_collect(void * user, const qml_turn_text_t * t)
{
    fork_turns_t * f = QML_PTR_CAST(fork_turns_t *, user);
    f->role.push_back(t->role);
    f->archived.push_back(t->archived);
    f->text.emplace_back(t->text);
}

//------------------------------------------------------------
//Func : handle_session_fork
//POST QML_API_SESSION{id}/fork {"turns": N}: a new session of the caller holding the first N turns of
//one of its sessions (all when N is absent). Editing a message = fork before it and send the new
//text; regenerating an answer = fork before it and send the same question. The new session's KV is
//computed on its first request.
//  in: s; req; who; key — session id
// out: none
//------------------------------------------------------------
void handle_session_fork(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & key)
{
    qml_identity_t id;
    if (key.empty() || session_key(s, &who, key, &id) != QML_OK)
        return send_error(req, 400, "bad session id", "invalid_request_error");
    if (qml_engine_authorize_use(&who, &id) != QML_OK)
        return send_error(req, 403, "fork: only the session's own user", "permission_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_json_t j;
    long long keep = -1;
    if (n && qml_json_parse(body, n, &j, nullptr) && j.kind == qml_json_t::OBJ)
        if (const qml_json_t * t = j.get("turns"))
        {
            int64_t k = 0;
            if (!qml_json_int(t, 0, INT32_MAX, &k))
                return send_error(req, 400, "turns: a whole number >= 0", "invalid_request_error");
            keep = QML_CAST(long long, k);
        }
    fork_turns_t f;
    qml_status_t r = qml_engine_export_turns(s->e, &who, &id, fork_collect, &f);
    if (r != QML_OK)
        return send_status(req, r);
    const size_t k = keep < 0 ? f.text.size() : std::min<size_t>(QML_CAST(size_t, keep), f.text.size());
    std::vector<qml_turn_text_t> turns;
    for (size_t i = 0; i < k; i++)
        turns.push_back({ f.role[i], f.archived[i], f.text[i].c_str() });
    qml_identity_t dest, out;
    memset(&dest, 0, sizeof dest);
    snprintf(dest.tenant_id, sizeof dest.tenant_id, "%s", id.tenant_id);
    snprintf(dest.user_id, sizeof dest.user_id, "%s", id.user_id);
    snprintf(dest.agent_id, sizeof dest.agent_id, "%s", id.agent_id);
    // the copy's turns join its conversation memory (RIG), as the source's did: its archived turns are reached only so
    r = qml_engine_import_turns_ex(s->e, &who, &dest, turns.data(), turns.size(), QML_IMPORT_RIG, &out, nullptr);
    if (r != QML_OK)
        return send_status(req, r);
    if (client_left(s, req, who, out))
        return;
    qml_store_t * st = qml_engine_store(s->e);
    qml_session_meta_t m;
    if (qml_engine_session_info(s->e, &who, &id, &m) == QML_OK && m.title[0] && st->ops->session_title)
        st->ops->session_title(st, out.hash, m.title, 0);              // the source's chat title
    std::string b = "{\"session_id\":";
    qml_json_escape(b, out.session_id, strlen(out.session_id));
    b += ",\"from\":";
    qml_json_escape(b, id.session_id, strlen(id.session_id));
    b += ",\"turns\":" + std::to_string(k) + "}";
    evhttp_add_header(evhttp_request_get_output_headers(req), "X-QML-Session", out.session_id);
    send_json(req, 201, b);
}

//------------------------------------------------------------
//Func : handle_session_kv_import
//POST QML_API_SESSION{id}/kv-import {"from", "turns": [first, last], "mode": "kv" | "tokens"}: turns of another session
//of the caller put at the end of this one as KV
//  in: s; req; who; key — target session id
// out: none
//------------------------------------------------------------
void handle_session_kv_import(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & key)
{
    qml_identity_t dst, src;
    if (key.empty() || session_key(s, &who, key, &dst) != QML_OK)
        return send_error(req, 400, "bad session id", "invalid_request_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_json_t j;
    if (!n || !qml_json_parse(body, n, &j, nullptr) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "a JSON object {from, turns, mode}", "invalid_request_error");
    const qml_json_t * f = j.get("from");
    if (!f || f->kind != qml_json_t::STR || f->str.empty() || session_key(s, &who, f->str, &src) != QML_OK)
        return send_error(req, 400, "from: the source session id", "invalid_request_error");
    int64_t a = -1, b = -1;
    if (const qml_json_t * t = j.get("turns"))
    {
        int64_t x = 0, y = 0;
        if (t->kind != qml_json_t::ARR || t->arr.size() != 2 || !qml_json_int(&t->arr[0], 0, INT64_MAX, &x) ||
            !qml_json_int(&t->arr[1], 0, INT64_MAX, &y) || y < x)
            return send_error(req, 400, "turns: [first, last] turn numbers of the source, first <= last", "invalid_request_error");
        a = x;
        b = y;
    }
    std::string mode = "kv";
    if (const qml_json_t * m = j.get("mode"))
    {
        if (m->kind != qml_json_t::STR || (m->str != "kv" && m->str != "tokens"))
            return send_error(req, 400, "mode: kv or tokens", "invalid_request_error");
        mode = m->str;
    }
    qml_kv_import_t o;
    const qml_status_t r = qml_engine_kv_import(s->e, &who, &dst, &src, a, b, mode == "tokens", &o);
    if (r != QML_OK)
    {
        const int code = QML_STATUS_CODE(r);
        if (code == QML_E_UNSUPPORTED || code == QML_E_INVALID_ARG)
            return send_error(req, 400, qml_last_error_detail(), "invalid_request_error");
        if (code == QML_E_BUSY)
            return send_error(req, 409, qml_last_error_detail(), "conflict_error");
        return send_status(req, r);
    }
    char ms[32];
    snprintf(ms, sizeof ms, "%.1f", o.ms);
    send_json(req, 200, "{\"rows\":" + std::to_string(o.rows) + ",\"from_turns\":[" + std::to_string(o.turn_first) + "," +
                            std::to_string(o.turn_last) + "],\"at\":" + std::to_string(o.at) + ",\"mode\":\"" + mode + "\",\"ms\":" + ms + "}");
}

//------------------------------------------------------------
//Func : handle_session_forget
//POST QML_API_SESSION{id}/forget {"turns": [i, ...]}: the session forgets those turns (indices of GET {id}/export):
//they leave its log, archive and RIG index, and its KV is recomputed from the first of them. Or
//{"messages": [mid, ...]}: message ids of GET {id}/messages, the stored turn of each forgotten
//  in: s; req; who; key — session id
// out: none
//------------------------------------------------------------
void handle_session_forget(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & key)
{
    qml_identity_t id;
    if (key.empty() || session_key(s, &who, key, &id) != QML_OK)
        return send_error(req, 400, "bad session id", "invalid_request_error");
    if (qml_engine_authorize(&who, &id) != QML_OK)
        return send_error(req, 403, "not allowed for this principal", "permission_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_json_t j;
    const bool obj = n && qml_json_parse(body, n, &j, nullptr) && j.kind == qml_json_t::OBJ;
    const qml_json_t * ms = obj ? j.get("messages") : nullptr;
    if (ms && !j.get("turns"))
    {
        // message ids of GET {id}/messages
        if (ms->kind != qml_json_t::ARR || ms->arr.empty() || ms->arr.size() > 4096)
            return send_error(req, 400, "messages: an array of 1..4096 message ids (GET .../messages)", "invalid_request_error");
        std::vector<std::string> ids;
        for (const qml_json_t & x : ms->arr)
        {
            if (x.kind != qml_json_t::STR || x.str.empty() || x.str.size() > 31)
                return send_error(req, 400, "messages: message ids (strings)", "invalid_request_error");
            if (std::find(ids.begin(), ids.end(), x.str) == ids.end())
                ids.push_back(x.str);
        }
        std::vector<const char *> pv;
        for (const auto & x : ids)
            pv.push_back(x.c_str());
        int32_t from = -1;
        const qml_status_t r = qml_engine_forget_messages(s->e, &who, &id, pv.data(), pv.size(), &from);
        if (r != QML_OK)
            return send_status(req, r);
        std::string b = "{\"session_id\":";
        qml_json_escape(b, id.session_id, strlen(id.session_id));
        b += ",\"forgotten\":[";
        for (size_t i = 0; i < ids.size(); i++)
        {
            if (i)
                b += ",";
            qml_json_escape(b, ids[i].data(), ids[i].size());
        }
        b += "],\"from_pos\":" + std::to_string(from) + "}";
        return send_json(req, 200, b);
    }
    const qml_json_t * t = obj ? j.get("turns") : nullptr;
    if (!t || t->kind != qml_json_t::ARR || t->arr.empty() || t->arr.size() > 4096)
        return send_error(req, 400, "turns: an array of 1..4096 turn indices (GET .../export)", "invalid_request_error");
    std::vector<uint32_t> idx;
    for (const qml_json_t & x : t->arr)
    {
        int64_t k = 0;
        if (!qml_json_int(&x, 0, 1000000000, &k))
            return send_error(req, 400, "turns: whole numbers >= 0", "invalid_request_error");
        idx.push_back(QML_CAST(uint32_t, k));
    }
    int32_t from = -1;
    const qml_status_t r = qml_engine_forget_turns(s->e, &who, &id, idx.data(), idx.size(), &from);
    if (r != QML_OK)
        return send_status(req, r);
    std::sort(idx.begin(), idx.end());
    idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
    std::string b = "{\"session_id\":";
    qml_json_escape(b, id.session_id, strlen(id.session_id));
    b += ",\"forgotten\":[";
    for (size_t i = 0; i < idx.size(); i++)
        b += (i ? "," : "") + std::to_string(idx[i]);
    b += "],\"from_pos\":" + std::to_string(from) + "}";
    send_json(req, 200, b);
}

//------------------------------------------------------------
//Func : handle_search
//GET QML_API_SEARCH?q=&limit=: the caller's conversations by words (the RIG index:
//turns of sessions without the encryption option, on a server with an embedding model)
//  in: s; req; who
// out: none
//------------------------------------------------------------
void handle_search(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    const std::string q = query_text(req, "q");
    if (q.empty() || q.size() > 500)
        return send_error(req, 400, "q: 1..500 characters", "invalid_request_error");
    const uint32_t asked = QML_CAST(uint32_t, strtoul(query_text(req, "limit").c_str(), nullptr, 10));
    const uint32_t limit = asked ? std::min<uint32_t>(50, asked) : 20;
    qml_store_t * st = qml_engine_store(s->e);
    if (!st->ops->rig_lex || !st->ops->rig_row || !qml_engine_embed_dim(s->e))
        return send_error(req, 501, "conversation search needs the RIG index (qml_serve --embed-model)", "server_error");
    qml_identity_t me;
    memset(&me, 0, sizeof me);
    snprintf(me.tenant_id, sizeof me.tenant_id, "%s", who.tenant_id);
    snprintf(me.user_id, sizeof me.user_id, "%s", who.user_id);
    snprintf(me.agent_id, sizeof me.agent_id, "%s", who.agent_id);
    char * fq = qml_rig_lex(q.c_str(), 1);
    std::vector<int64_t> ids(limit * 2);
    int n = 0;
    const qml_status_t r = fq && *fq ? st->ops->rig_lex(st, qml_identity_scope_hash(&me), fq, QML_CAST(int, ids.size()), ids.data(), &n) : QML_OK;
    free(fq);
    if (r != QML_OK)
        return send_status(req, r);
    // the caller's sessions (hash -> id, title); rows of deleted sessions are left out
    qml_session_meta_t * v = nullptr;
    size_t nv = 0;
    st->ops->session_list(st, who.tenant_id, who.user_id, 0, 10000, &v, &nv);
    std::unordered_map<uint64_t, const qml_session_meta_t *> by_hash;
    for (size_t i = 0; i < nv; i++)
        if (!who.agent_id[0] || !strcmp(v[i].id.agent_id, who.agent_id))
            by_hash[QML_CAST(uint64_t, v[i].id.hash)] = &v[i];         // a copy of the key: the packed member is not aligned for a reference
    std::string b = "{\"results\":[";
    uint32_t got = 0;
    for (int i = 0; i < n && got < limit; i++)
    {
        uint64_t owner = 0;
        int64_t turn = 0;
        int64_t created = 0;
        char * text = nullptr;
        if (st->ops->rig_row(st, ids[QML_CAST(size_t, i)], &owner, &turn, &created, &text) != QML_OK)
            continue;
        auto it = by_hash.find(owner);
        if (it != by_hash.end())
        {
            const std::string t = qml_utf8_cut(text ? text : "", 400);
            b += got++ ? ",{\"session_id\":" : "{\"session_id\":";
            qml_json_escape(b, it->second->id.session_id, strlen(it->second->id.session_id));
            b += ",\"title\":";
            qml_json_escape(b, it->second->title, strlen(it->second->title));
            b += ",\"turn\":" + std::to_string(turn) + ",\"created\":" + std::to_string(created / 1000000) + ",\"text\":";
            qml_json_escape(b, t.data(), t.size());
            b += "}";
        }
        free(text);
    }
    free(v);
    send_json(req, 200, b + "]}");
}

//------------------------------------------------------------
//Func : handle_collab_formats
//QML_API_TENANT {t}/collab-formats[/{id}]: GET the list / one (the tenant's people), PUT / DELETE one (its admins, root)
//  in: s; req; who; tenant; id ("" = the list); cmd
// out: none
//------------------------------------------------------------
void handle_collab_formats(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & tenant,
                           const std::string & id, evhttp_cmd_type cmd)
{
    const bool admin = who.role == QML_PRINCIPAL_ROOT || (who.role == QML_PRINCIPAL_TENANT && tenant == who.tenant_id);
    if (!admin && tenant != who.tenant_id)
        return send_error(req, 404, "no such tenant", "invalid_request_error");
    qml_store_t * st = qml_engine_store(s->e);
    if (!st->ops->tenant_doc_get || !st->ops->tenant_doc_put)
        return send_error(req, 501, "the store has no tenant documents", "server_error");
    qml_json_t doc;
    qml_status_t r = collab_formats_load(s, tenant, &doc);
    if (r != QML_OK)
        return send_status(req, r);
    std::vector<qml_json_t> & list = const_cast<qml_json_t *>(doc.get("formats"))->arr;
    auto at = std::find_if(list.begin(), list.end(), [&](const qml_json_t & x) { return x.get("id") && x.get("id")->str == id; });
    if (cmd == EVHTTP_REQ_GET)
    {
        if (id.empty())
            return send_json(req, 200, qml_json_dump(doc));
        return at == list.end() ? send_error(req, 404, "no such collaboration format", "invalid_request_error") : send_json(req, 200, qml_json_dump(*at));
    }
    if (!admin)
        return send_error(req, 403, "collaboration formats are changed by the tenant's admins", "permission_error");
    if (id.empty())
        return send_error(req, 405, "PUT or DELETE /{id}", "invalid_request_error");
    std::string resp = "{\"ok\":true}";
    if (cmd == EVHTTP_REQ_DELETE)
    {
        if (at == list.end())
            return send_error(req, 404, "no such collaboration format", "invalid_request_error");
        list.erase(at);
    }
    else if (cmd == EVHTTP_REQ_PUT)
    {
        evbuffer * inb = evhttp_request_get_input_buffer(req);
        const size_t n = evbuffer_get_length(inb);
        const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
        qml_json_t j;
        std::string err;
        if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
            return send_error(req, 400, "body: a collaboration format (JSON object)", "invalid_request_error");
        bool has_id = false;
        for (auto & m : j.obj)
            if (m.first == "id")
                m.second.kind = qml_json_t::STR, m.second.str = id, has_id = true;
        if (!has_id)
        {
            qml_json_t v;
            v.kind = qml_json_t::STR;
            v.str = id;
            j.obj.emplace_back("id", v);
        }
        qml_collab_format_t f;
        if (!qml_collab_format_parse(j, &f, &err))
            return send_error(req, 400, err, "invalid_request_error");
        // the reply schema of every state must convert to a grammar (tools this server lacks: any object)
        std::vector<qml_collab_tool_t> defs;
        std::vector<std::string> missing;
        collab_tool_defs(s, f, &defs, &missing);
        for (const std::string & m : missing)
        {
            qml_collab_tool_t d;
            d.name = m;
            defs.push_back(d);
        }
        for (int rec = 0; rec < 2; rec++)
        {
            std::string g;
            if (qml_json_schema_to_gbnf(qml_collab_reply_schema(f, defs, "record", rec != 0, true).c_str(), g, &err) != QML_OK)
                return send_error(req, 400, "record / answer schema: " + err, "invalid_request_error");
        }
        qml_json_t norm;
        resp = qml_collab_format_json(f);
        qml_json_parse(resp.data(), resp.size(), &norm, nullptr);
        if (at != list.end())
            *at = norm;
        else
            list.push_back(norm);
    }
    else
        return send_error(req, 405, "GET, PUT or DELETE", "invalid_request_error");
    const std::string out = qml_json_dump(doc);
    r = st->ops->tenant_doc_put(st, tenant.c_str(), "collab_formats", out.c_str());
    kn_audit(s, who, tenant + "/collab-formats/" + id, r == QML_OK, QML_AUDIT_TOOL_POLICY);
    return r == QML_OK ? send_json(req, 200, resp) : send_status(req, r);
}

//------------------------------------------------------------
//Func : handle_tenant_tools
//GET / PUT / DELETE QML_API_TENANT{tenant}/tools: the tenant's tool policy (engine/tools/qml_tool_gate.h). GET also gives
//"providers": the connected tool servers of --mcp-config, those no rule names too, so an administrator can allow them
//  in: s — server; req; who; tenant; cmd
// out: none
//------------------------------------------------------------
void handle_tenant_tools(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & tenant,
                         evhttp_cmd_type cmd)
{
    if (!(who.role == QML_PRINCIPAL_ROOT || (who.role == QML_PRINCIPAL_TENANT && tenant == who.tenant_id)))
        return send_error(req, 403, "tool policy: the tenant's admin or root", "permission_error");
    if (tenant.empty() || tenant.size() >= QML_TENANT_ID_MAX)
        return send_error(req, 400, "bad tenant", "invalid_request_error");
    qml_store_t * st = qml_engine_store(s->e);
    if (!st->ops->tenant_doc_get || !st->ops->tenant_doc_put)
        return send_error(req, 501, "the store has no tenant documents", "server_error");
    const std::string key = tenant + "/tools";
    auto forget = [&] {
        std::lock_guard<std::mutex> g(s->tp_mu);
        s->tool_policies.erase(tenant);
    };
    if (cmd == EVHTTP_REQ_GET)
    {
        std::vector<std::string> prov;
        if (s->mcp)
            for (const qml_mcp_tool_t & t : qml_mcp_catalog(s->mcp))
                if (std::find(prov.begin(), prov.end(), t.provider) == prov.end())
                    prov.push_back(t.provider);
        std::string pl = ",\"providers\":[";
        for (size_t i = 0; i < prov.size(); i++)
        {
            pl += i ? "," : "";
            qml_json_escape(pl, prov[i].data(), prov[i].size());
        }
        pl += "]}";
        char * doc = nullptr;
        const qml_status_t r = st->ops->tenant_doc_get(st, tenant.c_str(), "tools", &doc);
        if (r != QML_OK)
        {
            free(doc);
            if (QML_STATUS_CODE(r) != QML_E_NOT_FOUND)
                return send_status(req, r);
            return send_json(req, 200, "{\"stored\":false,\"policy\":" + qml_tool_policy_json(qml_tool_policy_t()) + pl);
        }
        qml_tool_policy_t p;
        std::string err;
        const bool ok = qml_tool_policy_parse(doc, strlen(doc), &p, &err) == QML_OK;
        free(doc);
        if (!ok)
            return send_error(req, 500, "stored tool policy does not parse (every tool is denied): " + err, "server_error");
        return send_json(req, 200, "{\"stored\":true,\"policy\":" + qml_tool_policy_json(p) + pl);
    }
    if (cmd == EVHTTP_REQ_DELETE)
    {
        const qml_status_t r = st->ops->tenant_doc_put(st, tenant.c_str(), "tools", nullptr);
        forget();
        kn_audit(s, who, key, r == QML_OK, QML_AUDIT_TOOL_POLICY);
        return r == QML_OK ? send_json(req, 200, "{\"ok\":true}") : send_status(req, r);
    }
    if (cmd != EVHTTP_REQ_PUT)
        return send_error(req, 405, "GET, PUT or DELETE", "invalid_request_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_tool_policy_t p;
    std::string err;
    if (qml_tool_policy_parse(body ? body : "", n, &p, &err) != QML_OK)
        return send_error(req, 400, err, "invalid_request_error");
    const std::string doc = qml_tool_policy_json(p);         // stored as read back (normalized)
    const qml_status_t r = st->ops->tenant_doc_put(st, tenant.c_str(), "tools", doc.c_str());
    forget();
    kn_audit(s, who, key, r == QML_OK, QML_AUDIT_TOOL_POLICY);
    return r == QML_OK ? send_json(req, 200, "{\"stored\":true,\"policy\":" + doc + "}") : send_status(req, r);
}

//------------------------------------------------------------
//Func : handle_session_list
//GET QML_API_SESSIONS: a user's chats, most recently updated first
//  in: s — server; req; who
// out: none
//------------------------------------------------------------
void handle_session_list(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    std::string tenant = query_text(req, "tenant"), user = query_text(req, "user");
    if (tenant.empty())
        tenant = who.tenant_id;
    if (user.empty())
        user = who.user_id;
    const bool own = tenant == who.tenant_id && user == who.user_id;
    if (!own && !(who.role == QML_PRINCIPAL_ROOT || (who.role == QML_PRINCIPAL_TENANT && tenant == who.tenant_id)))
        return send_error(req, 403, "another user's chats: the tenant's admin or root", "permission_error");
    if (tenant.size() >= QML_TENANT_ID_MAX || user.size() >= QML_USER_ID_MAX)
        return send_error(req, 400, "bad tenant or user", "invalid_request_error");
    if (!own)
    {
        // another user's chat list (titles are the first messages): kept with an audit record
        qml_log(QML_LOG_INFO, "audit", "admin read: %s::%s listed the chats of %s::%s", who.tenant_id, who.user_id, tenant.c_str(),
                user.c_str());
        kn_audit(s, who, tenant + "::" + user, true, QML_AUDIT_ADMIN_READ);
    }
    const int64_t before = strtoll(query_text(req, "before").c_str(), nullptr, 10);
    const uint32_t limit = std::min<uint32_t>(200, QML_CAST(uint32_t, strtoul(query_text(req, "limit").c_str(), nullptr, 10)));
    qml_store_t * st = qml_engine_store(s->e);
    qml_session_meta_t * v = nullptr;
    size_t n = 0;
    const qml_status_t r = st->ops->session_list(st, tenant.c_str(), user.c_str(), before, limit ? limit : 50, &v, &n);
    if (r != QML_OK)
        return send_status(req, r);
    std::string b = "{\"sessions\":[";
    bool first = true;
    int64_t last = 0;
    for (size_t i = 0; i < n; i++)
    {
        if (own && who.agent_id[0] && strcmp(v[i].id.agent_id, who.agent_id) != 0)
            continue;                                         // an agent principal sees its own chats
        b += first ? "{\"id\":" : ",{\"id\":";
        first = false;
        qml_json_escape(b, v[i].id.session_id, strlen(v[i].id.session_id));
        b += ",\"title\":";
        qml_json_escape(b, v[i].title, strlen(v[i].title));
        b += ",\"agent\":";
        qml_json_escape(b, v[i].id.agent_id, strlen(v[i].id.agent_id));
        b += ",\"tokens\":" + std::to_string(v[i].n_tokens) + ",\"created\":" + std::to_string(v[i].created_at) + ",\"updated\":" +
             std::to_string(v[i].updated_at) + ",\"encrypted\":" + (v[i].encrypted ? "true" : "false") + "}";
        last = v[i].updated_at;
    }
    free(v);
    send_json(req, 200, b + "],\"next_before\":" + std::to_string(n ? last : 0) + "}");
}

//------------------------------------------------------------
//Func : session_cost
//GET /v1/qml/sessions/{id}/cost: the session's usage record (engine/runtime/qml_cost.h) and its cost at the server's prices
//  in: s; req; who — caller (the owner, the tenant's admin or root: checked here); id — session
// out: none (replies: {"session_id", "tokens_in", "tokens_out", "prompt_tokens", "cached_tokens", "gpu_seconds", "cost"};
//      cost null without --price-file; prompt_tokens / cached_tokens: sums of the usage fields, 0 for requests before qml-cost-2)
//------------------------------------------------------------
void session_cost(qml_server * s, evhttp_request * req, const qml_principal_t & who, const qml_identity_t & id)
{
    if (qml_engine_authorize(&who, &id) != QML_OK)
        return send_error(req, 403, "not allowed on this session", "permission_error");
    qml_store_t * st = qml_engine_store(s->e);
    qml_cost_t c;
    char * doc = nullptr;
    if (st->ops->tenant_doc_get && st->ops->tenant_doc_get(st, id.tenant_id, qml_cost_kind(id).c_str(), &doc) == QML_OK)
        qml_cost_parse(doc, &c);
    free(doc);
    const double gpu_s = QML_CAST(double, c.gpu_us) / 1e6;
    std::string b = "{\"session_id\":";
    qml_json_escape(b, id.session_id, strlen(id.session_id));
    char n[256];
    snprintf(n, sizeof n, ",\"tokens_in\":%llu,\"tokens_out\":%llu,\"prompt_tokens\":%llu,\"cached_tokens\":%llu,\"gpu_seconds\":%.3f,\"cost\":",
             QML_CAST(unsigned long long, c.tokens_in), QML_CAST(unsigned long long, c.tokens_out), QML_CAST(unsigned long long, c.prompt_tokens),
             QML_CAST(unsigned long long, c.cached_tokens), gpu_s);
    b += n;
    if (s->priced)
    {
        snprintf(n, sizeof n, "%.6f", QML_CAST(double, c.tokens_in) / 1e6 * s->in_per_mtok + QML_CAST(double, c.tokens_out) / 1e6 * s->out_per_mtok +
                                      gpu_s / 3600.0 * s->gpu_per_hour);
        b += n;
    }
    else
        b += "null";
    send_json(req, 200, b + "}");
}

//------------------------------------------------------------
//Func : rig_policy_kind
//the tenant document that holds a session's RIG policy (no stored-format change: a document kind per session)
//  in: id
// out: kind
//------------------------------------------------------------
std::string rig_policy_kind(const qml_identity_t & id)
{
    char k[64];
    snprintf(k, sizeof k, "session-rig/%016llx", QML_CAST(unsigned long long, id.hash));
    return k;
}

//------------------------------------------------------------
//Func : rig_policy_get
//a session's RIG policy (cached after the first read)
//  in: s; id; mode (out) — 0 server, 1 every turn, 2 on match, 3 off; match (out) — lines
// out: none
//------------------------------------------------------------
void rig_policy_get(qml_server * s, const qml_identity_t & id, uint8_t & mode, std::string & match)
{
    {
        std::lock_guard<std::mutex> g(s->rig_mu);
        auto it = s->rig_pol.find(id.hash);
        if (it != s->rig_pol.end())
        {
            mode = it->second.first, match = it->second.second;
            return;
        }
    }
    mode = 0, match.clear();
    qml_store_t * st = qml_engine_store(s->e);
    char * doc = nullptr;
    qml_json_t j;
    if (st->ops->tenant_doc_get && st->ops->tenant_doc_get(st, id.tenant_id, rig_policy_kind(id).c_str(), &doc) == QML_OK && doc &&
        qml_json_parse(doc, strlen(doc), &j, nullptr) && j.kind == qml_json_t::OBJ)
    {
        const qml_json_t * m = j.get("mode");
        const std::string ms = m && m->kind == qml_json_t::STR ? m->str : "";
        mode = ms == "every_turn" ? 1 : ms == "on_match" ? 2 : ms == "off" ? 3 : 0;
        if (const qml_json_t * a = j.get("match"))
            for (const qml_json_t & x : a->arr)
                if (x.kind == qml_json_t::STR)
                    match += (match.empty() ? "" : "\n") + x.str;
    }
    free(doc);
    std::lock_guard<std::mutex> g(s->rig_mu);
    s->rig_pol[id.hash] = { mode, match };
}

//------------------------------------------------------------
//Func : rig_policy_json
//  in: mode; match — lines
// out: the RigPolicy object
//------------------------------------------------------------
std::string rig_policy_json(uint8_t mode, const std::string & match)
{
    static const char * names[] = { "server", "every_turn", "on_match", "off" };
    std::string b = std::string("{\"mode\":\"") + names[mode & 3] + "\"";
    if (mode == 2)
    {
        b += ",\"match\":[";
        size_t at = 0, k = 0;
        while (at <= match.size())
        {
            const size_t e = match.find('\n', at);
            const std::string line = match.substr(at, e == std::string::npos ? std::string::npos : e - at);
            b += (k++ ? "," : "");
            qml_json_escape(b, line.data(), line.size());
            if (e == std::string::npos)
                break;
            at = e + 1;
        }
        b += "]";
    }
    return b + "}";
}

//------------------------------------------------------------
//Func : handle_session_title
//PUT QML_API_SESSION{id} {"title"} and / or {"rig"}: renames a chat, sets its RIG policy
//  in: s — server; req; who; key — session id
// out: none
//------------------------------------------------------------
void handle_session_title(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & key)
{
    qml_identity_t id;
    if (session_key(s, &who, key, &id) != QML_OK)
        return send_error(req, 400, "bad session id", "invalid_request_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    const qml_json_t * ti = nullptr, * rg = nullptr;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ || (!(ti = j.get("title")) && !(rg = j.get("rig"))) ||
        (ti && ti->kind != qml_json_t::STR))
        return send_error(req, 400, "body: {\"title\": text} and / or {\"rig\": {\"mode\", \"match\"}}", "invalid_request_error");
    rg = j.get("rig");
    // the RIG policy: mode server | every_turn | on_match | off; match: 1 .. 16 strings of 1 .. 200 bytes (on_match)
    uint8_t mode = 0;
    std::string match;
    if (rg)
    {
        const qml_json_t * m = rg->kind == qml_json_t::OBJ ? rg->get("mode") : nullptr;
        const std::string ms = m && m->kind == qml_json_t::STR ? m->str : "";
        if (ms != "server" && ms != "every_turn" && ms != "on_match" && ms != "off")
            return send_error(req, 400, "rig.mode: server, every_turn, on_match or off", "invalid_request_error");
        mode = ms == "every_turn" ? 1 : ms == "on_match" ? 2 : ms == "off" ? 3 : 0;
        const qml_json_t * a = rg->get("match");
        if (mode == 2)
        {
            if (!a || a->kind != qml_json_t::ARR || a->arr.empty() || a->arr.size() > 16)
                return send_error(req, 400, "rig.match: 1 to 16 strings (on_match)", "invalid_request_error");
            for (const qml_json_t & x : a->arr)
            {
                if (x.kind != qml_json_t::STR || x.str.empty() || x.str.size() > 200 || x.str.find('\n') != std::string::npos)
                    return send_error(req, 400, "rig.match: strings of 1 to 200 bytes, one line each", "invalid_request_error");
                match += (match.empty() ? "" : "\n") + x.str;
            }
        }
        else if (a && a->kind != qml_json_t::NUL)
            return send_error(req, 400, "rig.match: with mode on_match only", "invalid_request_error");
    }
    qml_session_meta_t m;
    qml_status_t r = qml_engine_session_info(s->e, &who, &id, &m);       // the caller's session, and it exists
    if (r != QML_OK)
        return send_status(req, r);
    qml_store_t * st = qml_engine_store(s->e);
    std::string t = m.title;
    if (ti)
    {
        t = title_of(ti->str);
        r = st->ops->session_title ? st->ops->session_title(st, id.hash, t.c_str(), 0) : QML_ERR_UNSUPPORTED;
        if (r != QML_OK)
            return send_status(req, r);
    }
    if (rg)
    {
        const std::string doc = rig_policy_json(mode, match);
        r = st->ops->tenant_doc_put ? st->ops->tenant_doc_put(st, id.tenant_id, rig_policy_kind(id).c_str(), mode ? doc.c_str() : nullptr)
                                    : QML_ERR_UNSUPPORTED;
        if (r != QML_OK)
            return send_status(req, r);
        std::lock_guard<std::mutex> g(s->rig_mu);
        s->rig_pol[id.hash] = { mode, match };
    }
    else
        rig_policy_get(s, id, mode, match);
    std::string b = "{\"id\":";
    qml_json_escape(b, id.session_id, strlen(id.session_id));
    b += ",\"title\":";
    qml_json_escape(b, t.data(), t.size());
    send_json(req, 200, b + ",\"rig\":" + rig_policy_json(mode, match) + "}");
}

//------------------------------------------------------------
//Func : handle_session_delete
//DELETE QML_API_SESSION{id}: the control plane's delete (asynchronous, 202 + cmd_id)
//  in: s — server; req; who; key — session id
// out: none
//------------------------------------------------------------
void handle_session_delete(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & key)
{
    qml_control_cmd_t c;
    memset(&c, 0, sizeof c);
    c.cmd_type = QML_CMD_DELETE;
    c.target_node = qml_engine_store(s->e)->params.node_id;
    c.target_pid = getpid();
    c.issuer = who;
    if (session_key(s, &who, key, &c.target) != QML_OK)
        return send_error(req, 400, "bad session id", "invalid_request_error");
    if (qml_engine_authorize(&who, &c.target) != QML_OK)
        return send_error(req, 403, "not allowed for this principal", "permission_error");
    int64_t id = 0;
    const qml_status_t r = qml_control_submit(qml_engine_store(s->e), &c, &id);
    if (r != QML_OK)
        return send_status(req, r);
    // the session's RIG policy goes with it
    qml_store_t * st = qml_engine_store(s->e);
    if (st->ops->tenant_doc_put)
        st->ops->tenant_doc_put(st, c.target.tenant_id, rig_policy_kind(c.target).c_str(), nullptr);
    {
        std::lock_guard<std::mutex> g(s->rig_mu);
        s->rig_pol.erase(c.target.hash);
    }
    send_json(req, 202, "{\"cmd_id\":" + std::to_string(id) + ",\"command\":\"delete\",\"status\":\"pending\"}");
}
