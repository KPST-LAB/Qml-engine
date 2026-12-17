// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_shared.inc — shared sessions and their assistant.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : att_json
//  in: m — attachment
// out: its JSON object
//------------------------------------------------------------
std::string att_json(const qml_attach_meta_t & m)
{
    std::string b = "{\"id\":\"" + m.id + "\",\"label\":\"" + qml_attach_label(m) + "\",\"name\":";
    qml_json_escape(b, m.name.data(), m.name.size());
    b += ",\"type\":";
    qml_json_escape(b, m.mime.data(), m.mime.size());
    b += ",\"bytes\":" + std::to_string(m.bytes) + ",\"sha256\":\"" + m.sha256 + "\",\"chat_id\":";
    qml_json_escape(b, m.chat_id.data(), m.chat_id.size());
    b += ",\"created\":" + std::to_string(m.created) + ",\"text_read\":" + (m.has_text ? "true" : "false");
    // library fields: scope (user: the owner's; tenant: a shared file of the tenant), tags, description, the kept text's size
    // and the reference index (RAG) of the file
    b += ",\"scope\":\"" + m.scope + "\",\"encrypted\":" + (m.encrypted ? "true" : "false") + ",\"tags\":[";
    for (size_t a = 0, k = 0; a < m.tags.size(); k++)
    {
        size_t e = m.tags.find(',', a);
        if (e == std::string::npos)
            e = m.tags.size();
        b += k ? "," : "";
        qml_json_escape(b, m.tags.data() + a, e - a);
        a = e + 1;
    }
    b += "],\"description\":";
    qml_json_escape(b, m.description.data(), m.description.size());
    b += ",\"updated\":" + std::to_string(m.updated) + ",\"text_bytes\":" + std::to_string(m.text_bytes) + ",\"index\":{\"state\":\"" +
         (m.index_state.empty() ? std::string("none") : m.index_state) + "\",\"chunks\":" + std::to_string(m.index_chunks) +
         ",\"at\":" + std::to_string(m.index_at) + ",\"collection\":\"" + att_coll_id(m.id) + "\"";
    if (!m.index_error.empty())
    {
        b += ",\"error\":";
        qml_json_escape(b, m.index_error.data(), m.index_error.size());
    }
    return b + "}}";
}

//------------------------------------------------------------
//Func : ss_status
//a shared session store failure as HTTP: an existing id and a moved version are 409, the rest as send_status
//  in: req; st
// out: none
//------------------------------------------------------------
void ss_status(evhttp_request * req, qml_status_t st)
{
    if (QML_STATUS_CODE(st) == QML_E_STATE || QML_STATUS_CODE(st) == QML_E_MISMATCH)
        return send_error(req, 409, qml_last_error_detail(), "conflict_error");
    if (QML_STATUS_CODE(st) == QML_E_INVALID_ARG)
        return send_error(req, 400, qml_last_error_detail(), "invalid_request_error");
    if (QML_STATUS_CODE(st) == QML_E_DENIED)
        return send_error(req, 403, qml_last_error_detail(), "permission_error");
    if (QML_STATUS_CODE(st) == QML_E_NOT_FOUND)
        return send_error(req, 404, qml_last_error_detail(), "invalid_request_error");
    return send_status(req, st);
}

//------------------------------------------------------------
//Func : ss_policy_of
//policy members of a request body (left out: the value in r)
//  in: j — body; r (in / out) — shared session
// out: "" or the reason the body is refused
//------------------------------------------------------------
std::string ss_policy_of(const qml_json_t & j, qml_ss_info_t * r)
{
    if (const qml_json_t * v = j.get("name"))
        r->name = v->str;
    if (const qml_json_t * v = j.get("kind"))
    {
        if (v->str != "agents" && v->str != "group")
            return "kind: agents or group";
        r->kind = v->str == "group" ? QML_SS_GROUP : QML_SS_AGENTS;
    }
    const qml_json_t * p = j.get("policy");
    if (!p)
        return "";
    if (const qml_json_t * v = p->get("history"))
    {
        if (v->str != "all" && v->str != "since_join")
            return "policy.history: all or since_join";
        r->history = v->str == "since_join" ? QML_SHARED_SESSION_HIST_SINCE_JOIN : QML_SHARED_SESSION_HIST_ALL;
    }
    if (const qml_json_t * v = p->get("budget"))
        r->budget = v->num >= 0 && v->num < 1e9 ? QML_CAST(uint32_t, v->num) : 0;
    if (const qml_json_t * v = p->get("max_peers"))
        r->max_peers = v->num >= 0 && v->num < 1e9 ? QML_CAST(uint32_t, v->num) : 0;
    if (const qml_json_t * v = p->get("tag"))
        r->tag = v->str;
    if (const qml_json_t * v = p->get("format"))
        r->format_id = v->kind == qml_json_t::STR ? v->str : "";
    if (const qml_json_t * v = p->get("mode"))
    {
        if (v->str != "G1" && v->str != "G2")
            return "policy.mode: G1 or G2";
        r->mode = v->str == "G2" ? 1 : 0;
    }
    return "";
}

//------------------------------------------------------------
//Func : asst_token
//on_token of a shared session assistant call (engine thread)
//  in: user — asst_t; piece, len
// out: 0 (go on)
//------------------------------------------------------------
int asst_token(void * user, int32_t, const char * piece, size_t len)
{
    asst_t * a = QML_PTR_CAST(asst_t *, user);
    std::lock_guard<std::mutex> g(a->mu);
    a->text.append(piece, len);
    return 0;
}

//------------------------------------------------------------
//Func : asst_done
//on_done of a shared session assistant call (engine thread): wakes the I/O thread
//  in: user — asst_t; res
// out: none
//------------------------------------------------------------
void asst_done(void * user, const qml_result_t * res)
{
    asst_t * a = QML_PTR_CAST(asst_t *, user);
    {
        std::lock_guard<std::mutex> g(a->mu);
        a->res = *res;
    }
    event_active(a->ev, EV_READ, 0);
}

//------------------------------------------------------------
//Func : asst_wake
//a shared session assistant call finished (I/O thread): the answer becomes the assistant's message in the shared session, the shared session
//session's ledger moves past the messages it got, the reply is sent (unless the client left), the call is freed
//  in: arg — asst_t
// out: none
//------------------------------------------------------------
void asst_wake(evutil_socket_t, short, void * arg)
{
    asst_t * a = QML_PTR_CAST(asst_t *, arg);
    qml_server * s = a->io->srv;
    qml_ss_store_t * rs = qml_engine_shared_sessions(s->e);
    std::string text;
    qml_result_t res;
    {
        std::lock_guard<std::mutex> g(a->mu);
        text = a->text;
        res = a->res;
    }
    // a reasoning model: the message is what follows the reasoning; reasoning that did not end (the token limit came first)
    // is not a message: nothing is posted and the reply says so
    const size_t th = text.rfind("</think>");
    bool unfinished = false;
    if (th != std::string::npos)
        text = text.substr(th + 8);
    else
    {
        const size_t o = text.find_first_not_of(" \t\r\n");
        unfinished = o != std::string::npos && text.compare(o, 7, "<think>") == 0;
        if (unfinished)
            text.clear();
    }
    size_t b = text.find_first_not_of(" \t\r\n");
    // the model may copy the "[speaker · number]" form of the messages it read: the message is what follows
    if (b != std::string::npos && text[b] == '[')
    {
        const size_t e2 = text.find(']', b);
        if (e2 != std::string::npos && e2 - b < 80)
            b = text.find_first_not_of(" \t\r\n", e2 + 1);
    }
    text = b == std::string::npos ? std::string() : text.substr(b);
    std::string reply;
    int code = 200;
    if (res.status != QML_OK || !rs)
    {
        code = http_code(res.status);
        reply = "{\"error\":{\"message\":\"shared session assistant: " + std::string(qml_status_str(res.status)) + "\",\"type\":\"server_error\"}}";
    }
    else
    {
        qml_principal_t as;
        memset(&as, 0, sizeof as);
        snprintf(as.tenant_id, sizeof as.tenant_id, "%s", a->tenant.c_str());
        snprintf(as.user_id, sizeof as.user_id, "%s", QML_SS_ASSISTANT);
        as.role = QML_PRINCIPAL_SERVICE;
        char key[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + QML_SESSION_ID_MAX + 8];
        qml_identity_format(&res.id, key, sizeof key);
        qml_ss_ledger_commit(rs, &as, a->ss, key, a->recs);
        if (a->session.empty())
            qml_ss_session_set(rs, a->tenant, a->ss, res.id.session_id);
        qml_ss_record_t rec;
        const qml_status_t pr = text.empty() ? QML_ERR_INVALID_ARG : qml_ss_post_assistant(rs, a->tenant, a->ss, text, &rec);
        reply = "{\"messages\":" + std::to_string(a->recs.size()) + ",\"record\":" + (pr == QML_OK ? ss_record_json(rec) : "null") +
                (unfinished ? std::string(",\"note\":\"the answer ran out of tokens while reasoning: nothing was posted (raise max_tokens, or leave "
                                          "enable_thinking off)\"")
                            : std::string()) +
                ",\"qml\":" + qml_ext(res) + "}";
    }
    if (!a->gone)
    {
        evhttp_connection_set_closecb(a->conn, nullptr, nullptr);
        send_json(a->req, code, reply);
    }
    {
        std::lock_guard<std::mutex> g(s->mu);
        if (!a->gone)
            s->asst_by_conn.erase(a->conn);
        s->assts.erase(a);
    }
    s->cv.notify_all();
    event_free(a->ev);
    delete a;
}

//------------------------------------------------------------
//Func : ss_assistant
//POST QML_API_SHARED /{id}/assistant {text?, max_tokens?, temperature?}: a participant's message (when given) goes
//to the shared session, then the shared session's shared assistant (G1 group shared sessions) answers in the assistant session from the messages
//it has not seen; its answer is posted to the shared session as QML_SS_ASSISTANT
//  in: io; req; who; rs; id; j — body
// out: none (the reply comes from asst_wake)
//------------------------------------------------------------
void ss_assistant(io_t * io, evhttp_request * req, const qml_principal_t & who, qml_ss_store_t * rs, const std::string & id,
                    const qml_json_t & j)
{
    qml_server * s = io->srv;
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = qml_ss_get(rs, &who, id, &r, &mm);
    if (st != QML_OK)
        return ss_status(req, st);
    std::string why;
    if (!qml_ss_allowed(r, mm, &who, QML_SS_POST, &why))
        return send_error(req, 403, why, "permission_error");
    if (r.kind != QML_SS_GROUP || r.mode != 0)
        return send_error(req, 400, "the shared assistant is for group shared sessions in mode G1", "invalid_request_error");
    if (const qml_json_t * tv = j.get("text"))
        if (tv->kind == qml_json_t::STR && !tv->str.empty())
        {
            qml_ss_record_t rec;
            if ((st = qml_ss_post(rs, &who, id, "message", tv->str, &rec)) != QML_OK)
                return ss_status(req, st);
        }
    asst_t * a = new asst_t;
    a->io = io;
    a->req = req;
    a->conn = evhttp_request_get_connection(req);
    a->tenant = r.tenant;
    a->ss = id;
    qml_ss_session_get(rs, r.tenant, id, &a->session);
    qml_request_t q;
    memset(&q, 0, sizeof q);
    q.who.role = QML_PRINCIPAL_SERVICE;
    snprintf(q.who.tenant_id, sizeof q.who.tenant_id, "%s", r.tenant.c_str());
    snprintf(q.who.user_id, sizeof q.who.user_id, "%s", QML_SS_ASSISTANT);
    snprintf(q.who.agent_id, sizeof q.who.agent_id, "%s", id.c_str());
    snprintf(q.id.tenant_id, sizeof q.id.tenant_id, "%s", r.tenant.c_str());
    snprintf(q.id.user_id, sizeof q.id.user_id, "%s", QML_SS_ASSISTANT);
    snprintf(q.id.agent_id, sizeof q.id.agent_id, "%s", id.c_str());
    std::string key;
    if (!a->session.empty())
    {
        qml_identity_set(&q.id, r.tenant.c_str(), QML_SS_ASSISTANT, id.c_str(), a->session.c_str());
        char k[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + QML_SESSION_ID_MAX + 8];
        qml_identity_format(&q.id, k, sizeof k);
        key = k;
    }
    std::string block;
    st = qml_ss_pending(rs, r.tenant, id, key, &a->recs, &block);
    if (st != QML_OK || a->recs.empty())
    {
        delete a;
        return st != QML_OK ? ss_status(req, st) : send_error(req, 400, "no new messages in the shared session", "invalid_request_error");
    }
    // RIG stays off: one person's earlier turns must not reach the whole shared session (G1)
    a->system_text = "You are the assistant of the group chat \"" + (r.name.empty() ? id : r.name) +
                     "\". You are not one of its members: the people are the speakers named in the messages, and you never speak as one of "
                     "them (never \"I am <name>\"). Each user message lists "
                     "the shared session's new messages, one per line, as [speaker · number] text. Answer the shared session in the "
                     "language of the newest message, without repeating the messages; address people by name when it helps.";
    // the instruction once more after the messages: a small model continued the transcript as one of the people
    // the instruction once more after the messages, with the newest message's language named: a small model continued the
    // transcript as one of the people; "in the language of the newest message" alone gave English answers to Korean questions
    const bool en = a->recs.empty() || qml_rig_english(a->recs.back().text.c_str());
    a->user_text = block + "\n\n(Reply as the group's assistant, not as any of the people above. Answer in " +
                   std::string(en ? "English" : "Korean") + ".)";
    q.system_text = a->session.empty() ? a->system_text.c_str() : nullptr;
    q.user_text = a->user_text.c_str();
    q.rig_off = 1;
    q.sampling.temperature = std::min(2.0f, std::max(0.0f, QML_CAST(float, num(j, "temperature", 0.7))));
    q.sampling.top_p = 1.0f;
    q.sampling.repeat_penalty = 1.0f;
    q.sampling.seed = std::random_device{}();
    q.sampling.n_predict = QML_CAST(int32_t, std::min(4096.0, std::max(1.0, num(j, "max_tokens", 512))));
    // thinking off unless asked (enable_thinking, top level or in chat_template_kwargs): a reasoning model's default
    // (Qwen3) spent the 512 tokens the web UI gives on reasoning, and the unfinished reasoning became the group's message
    {
        const qml_json_t * ctk = j.get("chat_template_kwargs");
        const qml_json_t * et = ctk && ctk->kind == qml_json_t::OBJ ? ctk->get("enable_thinking") : j.get("enable_thinking");
        const bool think = et && et->kind == qml_json_t::BOOL && et->b;
        if (qml_engine_think_vars(s->e))
            q.think = QML_CAST(uint8_t, think ? 2 : 1);                 // the template's enable_thinking (think_off: setting + 1)
        else if (!think && s->fam == FAM_THINK && *qml_engine_think_off(s->e))
            q.prefill = qml_engine_think_off(s->e);              // the empty reasoning block opens the answer
    }
    q.on_token = asst_token;
    q.on_done = asst_done;
    q.user = a;
    a->ev = event_new(io->base, -1, 0, asst_wake, a);
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->assts.insert(a);
        s->asst_by_conn[a->conn] = a;
    }
    evhttp_connection_set_closecb(a->conn, conn_closed, s);
    std::unique_lock<std::mutex> g(a->mu);
    st = qml_engine_submit_async(s->e, &q, &a->req_id, nullptr);
    g.unlock();
    if (st != QML_OK)
    {
        {
            std::lock_guard<std::mutex> g2(s->mu);
            s->assts.erase(a);
            s->asst_by_conn.erase(a->conn);
        }
        evhttp_connection_set_closecb(a->conn, nullptr, nullptr);
        event_free(a->ev);
        delete a;
        return send_status(req, st);
    }
}

//------------------------------------------------------------
//Func : handle_shared_sessions
//QML_API_SHARED: POST / GET (create, list), /{id} GET / PUT / DELETE, /{id}/members/{user}[:{agent}] PUT / DELETE,
///{id}/records POST / GET, /{id}/log GET, /{id}/events GET (server-sent events of new records)
//  in: io — I/O thread; req; who; sub — path after the prefix; cmd
// out: none
//------------------------------------------------------------
void handle_shared_sessions(io_t * io, evhttp_request * req, const qml_principal_t & who, const std::string & sub, evhttp_cmd_type cmd)
{
    qml_server * s = io->srv;
    qml_ss_store_t * rs = qml_engine_shared_sessions(s->e);
    if (!rs)
        return send_error(req, 501, "shared sessions are not available on this server", "server_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_json_t j;
    const bool has_body = n > 0;
    if (has_body && !qml_json_parse(body, n, &j, nullptr))
        return send_error(req, 400, "body: JSON object expected", "invalid_request_error");
    if (sub.empty() || sub == "/")
    {
        if (cmd == EVHTTP_REQ_GET)
        {
            std::vector<qml_ss_info_t> v;
            const qml_status_t r = qml_ss_list(rs, &who, QML_CAST(uint32_t, query_u64(req, "limit", 100)), &v);
            if (r != QML_OK)
                return ss_status(req, r);
            std::string b = "{\"shared_sessions\":[";
            for (size_t i = 0; i < v.size(); i++)
                b += (i ? "," : "") + ss_json(v[i], nullptr);
            return send_json(req, 200, b + "]}");
        }
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "GET or POST", "invalid_request_error");
        qml_ss_info_t in, out;
        if (const qml_json_t * v = j.get("id"))
            in.id = v->str;
        const std::string why = ss_policy_of(j, &in);
        if (!why.empty())
            return send_error(req, 400, why, "invalid_request_error");
        qml_collab_format_t cf;
        if (!in.format_id.empty() && !collab_format_find(s, who.tenant_id, in.format_id, &cf))
            return send_error(req, 400, "policy.format: the tenant has no collaboration format " + in.format_id, "invalid_request_error");
        const qml_status_t r = qml_ss_create(rs, &who, in, &out);
        if (r != QML_OK)
            return ss_status(req, r);
        std::vector<qml_ss_member_t> mm;
        qml_ss_get(rs, &who, out.id, &out, &mm);
        return send_json(req, 201, ss_json(out, &mm));
    }
    // /{id}[/what[/rest]]
    std::string id = sub.substr(1), what, rest;
    const size_t a = id.find('/');
    if (a != std::string::npos)
    {
        what = id.substr(a + 1);
        id.resize(a);
        const size_t b = what.find('/');
        if (b != std::string::npos)
        {
            rest = what.substr(b + 1);
            what.resize(b);
        }
    }
    if (what.empty())
    {
        qml_ss_info_t r;
        std::vector<qml_ss_member_t> mm;
        if (cmd == EVHTTP_REQ_GET)
        {
            const qml_status_t st = qml_ss_get(rs, &who, id, &r, &mm);
            return st == QML_OK ? send_json(req, 200, ss_json(r, &mm)) : ss_status(req, st);
        }
        if (cmd == EVHTTP_REQ_DELETE)
        {
            const qml_status_t st = qml_ss_delete(rs, &who, id);
            return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : ss_status(req, st);
        }
        if (cmd != EVHTTP_REQ_PUT)
            return send_error(req, 405, "GET, PUT or DELETE", "invalid_request_error");
        qml_status_t st = qml_ss_get(rs, &who, id, &r, nullptr);
        if (st != QML_OK)
            return ss_status(req, st);
        const qml_json_t * ver = j.get("version");
        int64_t ver_v = 0;
        if (!qml_json_int(ver, 0, INT64_MAX / 2, &ver_v))
            return send_error(req, 400, "version: the version the change is based on", "invalid_request_error");
        if (j.get("kind"))
            return send_error(req, 400, "kind does not change", "invalid_request_error");
        const std::string why = ss_policy_of(j, &r);
        if (!why.empty())
            return send_error(req, 400, why, "invalid_request_error");
        qml_collab_format_t cf;
        if (!r.format_id.empty() && !collab_format_find(s, r.tenant, r.format_id, &cf))
            return send_error(req, 400, "policy.format: the tenant has no collaboration format " + r.format_id, "invalid_request_error");
        r.version = ver_v;
        qml_ss_info_t out;
        st = qml_ss_update(rs, &who, r, &out);
        return st == QML_OK ? send_json(req, 200, ss_json(out, nullptr)) : ss_status(req, st);
    }
    if (what == "members")
    {
        // {user}[:{agent}]
        std::string user = rest, agent;
        const size_t c = user.find(':');
        if (c != std::string::npos)
        {
            agent = user.substr(c + 1);
            user.resize(c);
        }
        if (user.empty())
            return send_error(req, 400, "members/{user}[:{agent}]", "invalid_request_error");
        if (cmd == EVHTTP_REQ_DELETE)
        {
            const qml_status_t st = qml_ss_member_del(rs, &who, id, user, agent);
            return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : ss_status(req, st);
        }
        if (cmd != EVHTTP_REQ_PUT)
            return send_error(req, 405, "PUT or DELETE", "invalid_request_error");
        const qml_json_t * rv = j.get("role");
        const int role = rv ? ss_role_of_name(rv->str) : (agent.empty() ? QML_SS_MEMBER : QML_SS_AGENT);
        if (role < 0)
            return send_error(req, 400, "role: observer, agent, member or admin", "invalid_request_error");
        const qml_status_t st = qml_ss_member_put(rs, &who, id, user, agent, role);
        return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : ss_status(req, st);
    }
    if (what == "records" && rest.empty())
    {
        if (cmd == EVHTTP_REQ_GET)
        {
            std::vector<qml_ss_record_t> v;
            const qml_status_t st = qml_ss_records(rs, &who, id, QML_CAST(int64_t, query_u64(req, "after", 0)),
                                                      QML_CAST(uint32_t, query_u64(req, "limit", 100)), &v);
            if (st != QML_OK)
                return ss_status(req, st);
            std::string b = "{\"records\":[";
            for (size_t i = 0; i < v.size(); i++)
                b += (i ? "," : "") + ss_record_json(v[i]);
            return send_json(req, 200, b + "]}");
        }
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "GET or POST", "invalid_request_error");
        const qml_json_t * tv = j.get("text");
        if (!tv || tv->kind != qml_json_t::STR)
            return send_error(req, 400, "text: string", "invalid_request_error");
        const qml_json_t * kv = j.get("kind");
        qml_ss_record_t rec;
        const qml_status_t st = qml_ss_post(rs, &who, id, kv ? kv->str : "", tv->str, &rec);
        return st == QML_OK ? send_json(req, 201, ss_record_json(rec)) : ss_status(req, st);
    }
    if (what == "assistant" && rest.empty())
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST", "invalid_request_error");
        return ss_assistant(io, req, who, rs, id, j);
    }
    if (what == "values")
    {
        // the caller's own named values in this shared session (collaboration inputs "input.*", saved results "store.*")
        if (rest.empty() && cmd == EVHTTP_REQ_GET)
        {
            std::vector<std::string> names;
            const qml_status_t st = qml_ss_value_names(rs, &who, id, &names);
            if (st != QML_OK)
                return ss_status(req, st);
            std::string b = "{\"names\":[";
            for (size_t i = 0; i < names.size(); i++)
            {
                b += i ? "," : "";
                qml_json_escape(b, names[i].data(), names[i].size());
            }
            return send_json(req, 200, b + "]}");
        }
        if (rest.empty())
            return send_error(req, 405, "GET", "invalid_request_error");
        if (cmd == EVHTTP_REQ_GET)
        {
            std::string v;
            const qml_status_t st = qml_ss_value_get(rs, &who, id, rest, &v);
            return st == QML_OK ? send_json(req, 200, "{\"name\":\"" + rest + "\",\"value\":" + v + "}") : ss_status(req, st);
        }
        if (cmd != EVHTTP_REQ_PUT)
            return send_error(req, 405, "GET or PUT", "invalid_request_error");
        const qml_json_t * v = j.get("value");
        if (!has_body || !v)
            return send_error(req, 400, "{\"value\": any JSON}", "invalid_request_error");
        const qml_status_t st = qml_ss_value_put(rs, &who, id, rest, qml_json_dump(*v));
        return st == QML_OK ? send_json(req, 200, "{\"ok\":true}") : ss_status(req, st);
    }
    if (what == "log" && rest.empty() && cmd == EVHTTP_REQ_GET)
    {
        std::vector<qml_ss_log_t> v;
        const qml_status_t st = qml_ss_log(rs, &who, id, QML_CAST(uint32_t, query_u64(req, "limit", 100)), &v);
        if (st != QML_OK)
            return ss_status(req, st);
        std::string b = "{\"log\":[";
        for (size_t i = 0; i < v.size(); i++)
        {
            const qml_ss_log_t & g = v[i];
            b += (i ? ",{\"id\":" : "{\"id\":") + std::to_string(g.id) + ",\"ts\":" + std::to_string(g.ts) + ",\"user\":";
            qml_json_escape(b, g.actor_user.data(), g.actor_user.size());
            b += ",\"agent\":";
            qml_json_escape(b, g.actor_agent.data(), g.actor_agent.size());
            b += ",\"action\":";
            qml_json_escape(b, g.action.data(), g.action.size());
            b += ",\"detail\":";
            qml_json_escape(b, g.detail.data(), g.detail.size());
            b += "}";
        }
        return send_json(req, 200, b + "]}");
    }
    if (what == "events" && rest.empty() && cmd == EVHTTP_REQ_GET)
    {
        std::vector<qml_ss_record_t> probe;
        const qml_status_t st = qml_ss_records(rs, &who, id, INT64_MAX, 1, &probe);   // the caller reads the shared session
        if (st != QML_OK)
            return ss_status(req, st);
        events_t * ev = new events_t;
        ev->io = io;
        ev->req = req;
        ev->conn = evhttp_request_get_connection(req);
        ev->who = who;
        ev->ss = id;
        ev->after = query_u64(req, "after", 0);
        ev->timer = evtimer_new(io->base, events_tick, ev);
        {
            std::lock_guard<std::mutex> g(s->mu);
            s->ev_by_conn[ev->conn] = ev;
        }
        evhttp_connection_set_closecb(ev->conn, conn_closed, s);
        evhttp_add_header(evhttp_request_get_output_headers(req), "Content-Type", "text/event-stream");
        evhttp_send_reply_start(req, 200, "OK");
        events_tick(-1, 0, ev);
        return;
    }
    return send_error(req, 404, "shared sessions: /{id}, /{id}/members/{user}[:{agent}], /{id}/records, /{id}/log, /{id}/events",
                      "invalid_request_error");
}
