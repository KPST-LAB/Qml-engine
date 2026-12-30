// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_admin.inc — tool calls, load, env, requests, me, props, tenant policy, shared-session JSON helpers.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : meta_json
//  in: m — session row
// out: JSON object
//------------------------------------------------------------
std::string meta_json(const qml_session_meta_t & m)
{
    char key[QML_SESSION_ID_MAX + 300];
    qml_identity_format(&m.id, key, sizeof key);
    std::string b = "{\"session_key\":";
    qml_json_escape(b, key, strlen(key));
    b += ",\"title\":";
    qml_json_escape(b, m.title, strlen(m.title));
    char t[640];
    snprintf(t, sizeof t,
             ",\"n_tokens\":%lld,\"version\":%lld,\"created_at\":%lld,\"updated_at\":%lld,\"kv_tokens\":%u,\"kv_bytes\":%lld,"
             "\"n_segments\":%u,\"state\":%u,\"lock_state\":%u,\"chat_fixed_day\":%d,\"chat_last_day\":%d,\"encrypted\":%s}",
             QML_CAST(long long, m.n_tokens), QML_CAST(long long, m.version), QML_CAST(long long, m.created_at), QML_CAST(long long, m.updated_at), m.kv_tokens,
             QML_CAST(long long, m.kv_bytes), m.n_segments, m.state, m.lock_state, m.chat_fixed_day, m.chat_last_day,
             m.encrypted ? "true" : "false");
    return b + t;
}

//------------------------------------------------------------
//Func : session_tm_json
//  in: t — session telemetry
// out: JSON object (counts, sizes and times only)
//------------------------------------------------------------
std::string session_tm_json(const qml_tm_session_t & t)
{
    char b[2048];
    snprintf(b, sizeof b,
             "{\"phase\":%u,\"req_id\":%llu,\"queue_wait_us\":%lld,\"restore_us\":%lld,\"ttft_us\":%lld,\"n_prompt\":%u,"
             "\"n_generated\":%u,\"prefill_tps\":%.1f,\"decode_tps\":%.1f,\"kv_bytes_l1\":%llu,\"kv_tokens_l1\":%u,"
             "\"n_requests\":%u,\"hit_resident\":%u,\"hit_l3\":%u,\"hit_prefix\":%u,\"rebuild\":%u,\"tokens_reused\":%llu,"
             "\"tokens_recomputed\":%llu,\"tokenlog_tokens\":%llu,\"tokens_in\":%llu,\"tokens_out\":%llu}",
             t.phase, QML_CAST(unsigned long long, t.req_id), QML_CAST(long long, t.queue_wait_us), QML_CAST(long long, t.restore_us),
             QML_CAST(long long, t.ttft_us), t.n_prompt, t.n_generated, QML_CAST(double, t.prefill_tps), QML_CAST(double, t.decode_tps),
             QML_CAST(unsigned long long, t.kv_bytes_l1), t.kv_tokens_l1, t.n_requests, t.hit_resident, t.hit_l3, t.hit_prefix,
             t.rebuild, QML_CAST(unsigned long long, t.tokens_reused), QML_CAST(unsigned long long, t.tokens_recomputed),
             QML_CAST(unsigned long long, t.tokenlog_tokens), QML_CAST(unsigned long long, t.tokens_in), QML_CAST(unsigned long long, t.tokens_out));
    return b;
}

//------------------------------------------------------------
//Func : ss_role_name
//  in: role — qml_ss_role_t
// out: its name in the API
//------------------------------------------------------------
const char * ss_role_name(int role)
{
    static const char * const n[] = { "observer", "agent", "member", "admin", "owner" };
    return role >= 0 && role <= 4 ? n[role] : "none";
}

//------------------------------------------------------------
//Func : ss_role_of_name
//  in: name
// out: qml_ss_role_t, -1 for an unknown name
//------------------------------------------------------------
int ss_role_of_name(const std::string & name)
{
    for (int r = 0; r <= 4; r++)
        if (name == ss_role_name(r))
            return r;
    return -1;
}

//------------------------------------------------------------
//Func : ss_record_json
//  in: x — record
// out: {"gseq", "from": {"user", "agent"}, "seq", "kind", "text", "ts", "superseded"}
//------------------------------------------------------------
std::string ss_record_json(const qml_ss_record_t & x)
{
    std::string b = "{\"gseq\":" + std::to_string(x.gseq) + ",\"from\":{\"user\":";
    qml_json_escape(b, x.from_user.data(), x.from_user.size());
    b += ",\"agent\":";
    qml_json_escape(b, x.from_agent.data(), x.from_agent.size());
    b += "},\"seq\":" + std::to_string(x.seq) + ",\"kind\":";
    qml_json_escape(b, x.kind.data(), x.kind.size());
    b += ",\"text\":";
    qml_json_escape(b, x.text.data(), x.text.size());
    b += ",\"ts\":" + std::to_string(x.ts) + ",\"superseded\":" + (x.superseded ? "true" : "false");
    if (!x.src_session.empty())
        b += ",\"source\":{\"turn\":" + std::to_string(x.src_turn) + "}";   // a line of its author's turn (not copied)
    return b + "}";
}

//------------------------------------------------------------
//Func : ss_json
//  in: r — shared session; members — its participants (NULL = left out)
// out: {"id", "kind", "name", "owner", "policy": {...}, "version", "created", "members"?}
//------------------------------------------------------------
std::string ss_json(const qml_ss_info_t & r, const std::vector<qml_ss_member_t> * members)
{
    std::string b = "{\"id\":";
    qml_json_escape(b, r.id.data(), r.id.size());
    b += std::string(",\"kind\":\"") + (r.kind == QML_SS_GROUP ? "group" : "agents") + "\",\"name\":";
    qml_json_escape(b, r.name.data(), r.name.size());
    b += ",\"owner\":";
    qml_json_escape(b, r.owner_user.data(), r.owner_user.size());
    b += std::string(",\"policy\":{\"history\":\"") + (r.history == QML_SHARED_SESSION_HIST_SINCE_JOIN ? "since_join" : "all") +
         "\",\"budget\":" + std::to_string(r.budget) + ",\"max_peers\":" + std::to_string(r.max_peers) + ",\"mode\":\"" +
         (r.mode ? "G2" : "G1") + "\",\"tag\":\"" + r.tag + "\",\"format\":\"" + r.format_id + "\"},\"version\":" + std::to_string(r.version) + ",\"created\":" + std::to_string(r.created);
    if (members)
    {
        b += ",\"members\":[";
        for (size_t i = 0; i < members->size(); i++)
        {
            const qml_ss_member_t & m = (*members)[i];
            b += i ? ",{\"user\":" : "{\"user\":";
            qml_json_escape(b, m.user.data(), m.user.size());
            b += ",\"agent\":";
            qml_json_escape(b, m.agent.data(), m.agent.size());
            b += std::string(",\"role\":\"") + ss_role_name(m.role) + "\",\"joined\":" + std::to_string(m.joined) + "}";
        }
        b += "]";
    }
    return b + "}";
}

//------------------------------------------------------------
//Func : event_json
//  in: e — event
// out: JSON object
//------------------------------------------------------------
std::string event_json(const qml_tm_event_t & e)
{
    // the name of each qml_tm_event_type_t (type stays the number; clients filter by name)
    static const char * const names[] = { "", "req_start", "restore_done", "first_token", "req_done", "capture", "evict", "tawt",
                                          "reject", "error" };
    const char * nm = e.type < sizeof names / sizeof *names ? names[e.type] : "";
    char b[320];
    snprintf(b, sizeof b, "{\"seq\":%llu,\"t_us\":%lld,\"type\":%u,\"name\":\"%s\",\"owner\":\"%016llx\",\"value0\":%lld,\"value1\":%lld}",
             QML_CAST(unsigned long long, e.seq), QML_CAST(long long, e.t_us), e.type, nm, QML_CAST(unsigned long long, e.owner_hash), QML_CAST(long long, e.value0),
             QML_CAST(long long, e.value1));
    return b;
}

//------------------------------------------------------------
//Func : log_line_json
//  in: x — line of the recent log
// out: {"seq", "t_us" (unix microseconds, as /v1/qml/events), "level", "module", "text"}
//------------------------------------------------------------
std::string log_line_json(const qml_log_line_t & x)
{
    static const char * const names[] = { "debug", "info", "warn", "error" };
    std::string b = "{\"seq\":" + std::to_string(x.seq) + ",\"t_us\":" + std::to_string(x.us) + ",\"level\":\"" + names[x.level & 3] +
                    "\",\"module\":";
    qml_json_escape(b, x.tag.data(), x.tag.size());
    b += ",\"text\":";
    qml_json_escape(b, x.text.data(), x.text.size());
    return b + "}";
}

//------------------------------------------------------------
//Func : events_tick
//sends new events of an SSE subscription (every 200 ms; a comment every 5 s keeps it alive)
//  in: arg — subscription
// out: none
//------------------------------------------------------------
void events_tick(evutil_socket_t, short, void * arg)
{
    events_t * ev = QML_PTR_CAST(events_t *, arg);
    std::string out;
    if (!ev->ss.empty())
    {
        // shared records after the last one sent; the caller's permission is checked on every tick, so a
        // participant taken out (or a deleted shared session) gets "event: closed" and nothing more
        std::vector<qml_ss_record_t> v;
        qml_ss_store_t * rs = qml_engine_shared_sessions(ev->io->srv->e);
        const qml_status_t r = rs ? qml_ss_records(rs, &ev->who, ev->ss, QML_CAST(int64_t, ev->after), 100, &v) : QML_ERR_NOT_FOUND;
        if (r != QML_OK)
        {
            out = "event: closed\ndata: {\"reason\":\"not a participant of the shared session (any more)\"}\n\n";
            ev->ended = true;
        }
        for (const qml_ss_record_t & x : v)
        {
            out += "data: " + ss_record_json(x) + "\n\n";
            ev->after = QML_CAST(uint64_t, x.gseq);
        }
    }
    else if (ev->logs)
    {
        std::vector<qml_log_line_t> v;
        const uint64_t last = qml_log_recent(ev->after, ev->log_level, ev->log_module, 256, &v);
        for (const qml_log_line_t & x : v)
            out += "data: " + log_line_json(x) + "\n\n";
        ev->after = v.size() < 256 ? last : v.back().seq;
    }
    else
    {
        qml_tm_event_t buf[256];
        int32_t n = qml_telemetry_events(qml_engine_telemetry(ev->io->srv->e), &ev->who, ev->after, buf, 256);
        for (int32_t i = 0; i < n; i++)
        {
            out += "data: " + event_json(buf[i]) + "\n\n";
            ev->after = buf[i].seq;
        }
    }
    if (out.empty() && ++ev->idle_ticks >= 25)
    {
        out = ": ping\n\n";
        ev->idle_ticks = 0;
    }
    if (!out.empty())
    {
        evbuffer * b = evbuffer_new();
        evbuffer_add(b, out.data(), out.size());
        evhttp_send_reply_chunk(ev->req, b);
        evbuffer_free(b);
    }
    if (ev->ended)
        return;                                   // freed when the client closes (conn_closed)
    timeval tv = { 0, 200000 };
    evtimer_add(ev->timer, &tv);
}

//------------------------------------------------------------
//Func : query_u64
//  in: req — request; key — query parameter; def — default
// out: value
//------------------------------------------------------------
uint64_t query_u64(evhttp_request * req, const char * key, uint64_t def)
{
    const evhttp_uri * u = evhttp_request_get_evhttp_uri(req);
    const char * q = u ? evhttp_uri_get_query(u) : nullptr;
    if (!q)
        return def;
    evkeyvalq kv;
    if (evhttp_parse_query_str(q, &kv) != 0)
        return def;
    const char * v = evhttp_find_header(&kv, key);
    uint64_t r = v ? strtoull(v, nullptr, 10) : def;
    evhttp_clear_headers(&kv);
    return r;
}

//------------------------------------------------------------
//Func : role_name
//  in: role — qml_principal_role_t
// out: "user" / "tenant" / "service" / "root"
//------------------------------------------------------------
const char * role_name(uint8_t role)
{
    return role == QML_PRINCIPAL_TENANT ? "tenant" : role == QML_PRINCIPAL_SERVICE ? "service" : role == QML_PRINCIPAL_ROOT ? "root"
                                                                                                                         : "user";
}

//------------------------------------------------------------
//Type : tjob_t — one call of POST QML_API_TOOLS /{name}/call (runs off the loop thread)
//------------------------------------------------------------
struct tjob_t
{
    io_t *           io = nullptr;
    evhttp_request * req = nullptr;
    event *          ev = nullptr;
    qml_principal_t  who;
    std::string      name, args, run;
    uint64_t         session = 0;
    qml_tool_meta_t  meta;
    int              code = 200;
    std::string      reply;
};

//------------------------------------------------------------
//Func : tjob_reply
//loop thread: sends the result of a tool call
//  in: arg — tjob_t
// out: none
//------------------------------------------------------------
void tjob_reply(evutil_socket_t, short, void * arg)
{
    tjob_t * m = QML_PTR_CAST(tjob_t *, arg);
    qml_server * s = m->io->srv;
    if (m->code == 200)
        send_json(m->req, 200, m->reply);
    else
        send_error(m->req, m->code, m->reply, "server_error");
    event_free(m->ev);
    delete m;
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb--;
    }
    s->cv.notify_all();
}

//------------------------------------------------------------
//Func : tjob_work
//worker thread: the MCP call, the session's taint, the audit record
//  in: m — job
// out: none
//------------------------------------------------------------
void tjob_work(tjob_t * m)
{
    qml_server * s = m->io->srv;
    const auto t0 = std::chrono::steady_clock::now();
    std::string text, err, outputs;
    bool is_err = false;
    std::vector<qml_mcp_file_t> files;
    const qml_status_t r = qml_mcp_call(s->mcp, m->name, m->args, &text, &is_err, &err, &files);
    if (r == QML_OK && !is_err && !files.empty())
        tool_files(s, m->who, std::string(), files, &text, &outputs);   // kept as the caller's attachments
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (qml_tool_gate_t * g = qml_engine_tool_gate(s->e))
        if (r == QML_OK)
            qml_tool_gate_result(g, m->session, m->meta);
    kn_audit(s, m->who, std::string(m->who.tenant_id) + "/tools/" + m->name, r == QML_OK && !is_err, QML_AUDIT_TOOL_CALL);
    qml_log(QML_LOG_INFO, "tools", "call %s by %s/%s%s%s run %s: %s, %.1f ms", m->name.c_str(), m->who.tenant_id, m->who.user_id,
            m->who.agent_id[0] ? "/" : "", m->who.agent_id, m->run.empty() ? "-" : m->run.c_str(),
            r != QML_OK ? "failed" : is_err ? "tool error" : "ok", ms);
    if (r != QML_OK)
    {
        m->code = 502;
        m->reply = "tool call failed: " + err;
    }
    else
    {
        m->reply = "{\"name\":";
        qml_json_escape(m->reply, m->name.data(), m->name.size());
        m->reply += ",\"content\":";
        qml_json_escape(m->reply, text.data(), text.size());
        char t[64];
        snprintf(t, sizeof t, ",\"is_error\":%s,\"ms\":%.1f", is_err ? "true" : "false", ms);
        m->reply += t;
        m->reply += outputs.empty() ? "}" : ",\"outputs\":[" + outputs + "]}";
    }
    event_active(m->ev, EV_READ, 0);
}

//------------------------------------------------------------
//Func : handle_tool_call
//POST QML_API_TOOLS /{name}/call (qml_api.h)
//  in: io; req; who; name — exposed tool name
// out: none
//------------------------------------------------------------
void handle_tool_call(io_t * io, evhttp_request * req, const qml_principal_t & who, const std::string & name)
{
    qml_server * s = io->srv;
    evbuffer * in = evhttp_request_get_input_buffer(req);
    std::string body(evbuffer_get_length(in), '\0');
    evbuffer_copyout(in, &body[0], body.size());
    qml_json_t j;
    if (!body.empty() && (!qml_json_parse(body.data(), body.size(), &j, nullptr) || j.kind != qml_json_t::OBJ))
        return send_error(req, 400, "body: a JSON object {arguments, session_id?, approved_by?}", "invalid_request_error");
    const qml_mcp_tool_t * tool = nullptr;
    std::vector<qml_mcp_tool_t> cat;
    if (s->mcp)
        cat = qml_mcp_catalog(s->mcp);
    for (const qml_mcp_tool_t & t : cat)
        if (t.exposed == name)
            tool = &t;
    if (!tool)
        return send_error(req, 404, "no server tool " + name + " (GET /v1/qml/me lists them)", "invalid_request_error");
    const std::shared_ptr<const qml_tool_policy_t> gate = tool_policy_of(s, who.tenant_id);
    if (!gate)
        return send_error(req, 403, "this tenant has no tool policy: server tools are called only under one", "permission_denied");
    const qml_tool_meta_t meta = qml_tool_meta_of(*gate, tool->provider, tool->name);
    const qml_tool_decision_t d = qml_tool_decide(*gate, role_name(who.role), who.agent_id, meta);
    if (d == QML_TOOL_DENY)
        return send_error(req, 403, "the tenant's tool policy denies " + name + " to this caller", "permission_denied");
    const qml_json_t * ab = j.get("approved_by");
    const bool approved = ab && ab->kind == qml_json_t::STR && !ab->str.empty() &&
                          (who.role == QML_PRINCIPAL_TENANT || who.role == QML_PRINCIPAL_SERVICE || who.role == QML_PRINCIPAL_ROOT);
    if (d == QML_TOOL_APPROVE && !approved)
        return send_error(req, 403, "approval_required: the tool policy needs a person's approval for " + name +
                          " (a tenant admin / service caller sends approved_by)", "permission_denied");
    std::string args = "{}";
    if (const qml_json_t * a = j.get("arguments"))
    {
        if (a->kind == qml_json_t::OBJ)
            args = qml_json_dump(*a);
        else if (a->kind == qml_json_t::STR)
            args = a->str;                                    // OpenAI tool calls carry arguments as a JSON string
        else if (a->kind != qml_json_t::NUL)
            return send_error(req, 400, "arguments: an object (or its JSON text)", "invalid_request_error");
    }
    std::string why, fixed;
    if (!qml_tool_args_check(meta, tool->schema.kind == qml_json_t::NUL ? nullptr : &tool->schema, args, &why, &fixed))
        return send_error(req, 400, "arguments of " + name + ": " + why, "invalid_request_error");
    if (!fixed.empty())
        args = fixed;
    qml_identity_t id;
    const qml_json_t * sid = j.get("session_id");
    if (qml_identity_set(&id, who.tenant_id, who.user_id, who.agent_id, sid && sid->kind == qml_json_t::STR ? sid->str.c_str() : "") != QML_OK)
    {
        // no session_id (or one that is no identity part): the budget is counted for the caller without a session
        memset(&id, 0, sizeof id);
        snprintf(id.tenant_id, sizeof id.tenant_id, "%s", who.tenant_id);
        snprintf(id.user_id, sizeof id.user_id, "%s", who.user_id);
        snprintf(id.agent_id, sizeof id.agent_id, "%s", who.agent_id);
        id.hash = qml_identity_hash(&id);
    }
    if (qml_tool_gate_t * g = qml_engine_tool_gate(s->e))
        if (qml_tool_gate_call(g, id.hash, *gate, d, meta, 0) == QML_TOOL_DENY)
            return send_error(req, 429, "tool call budget of this session used up", "rate_limit_exceeded");
    if (d == QML_TOOL_APPROVE)
        qml_log(QML_LOG_INFO, "tools", "call %s approved by %s (caller %s/%s)", name.c_str(), ab->str.c_str(), who.tenant_id, who.user_id);
    tjob_t * m = new tjob_t;
    m->io = io;
    m->req = req;
    m->who = who;
    m->name = name;
    m->args = args;
    m->session = id.hash;
    m->meta = meta;
    if (const char * h = evhttp_find_header(evhttp_request_get_input_headers(req), "X-QML-Run"))
        m->run.assign(h, strnlen(h, 128));
    m->ev = event_new(io->base, -1, 0, tjob_reply, m);
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb++;
    }
    std::thread(tjob_work, m).detach();
}

//------------------------------------------------------------
//Func : handle_load
//GET QML_API_LOAD: this engine's load (qml_engine_load) for a router choosing among engines; a user or a tenant
//administrator gets the state, the slots and the waiting requests only
//  in: s — server; req; who
// out: none
//------------------------------------------------------------
void handle_load(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    qml_engine_load_t l;
    qml_engine_load(s->e, &l);
    const bool draining = l.draining || s->stopping.load();
    if (who.role != QML_PRINCIPAL_SERVICE && who.role != QML_PRINCIPAL_ROOT)
    {
        // a user or a tenant administrator: how busy the engine is (a client shows the wait), not its memory
        return send_json(req, 200, std::string("{\"state\":\"") + (draining ? "draining" : "ok") + "\",\"slots\":{\"total\":" +
                                   std::to_string(l.slots_total) + ",\"busy\":" + std::to_string(l.slots_busy) + "},\"queued\":" +
                                   std::to_string(l.queued) + "}");
    }
    std::string b = "{\"t_us\":" + std::to_string(l.t_us) + ",\"state\":\"" + (draining ? "draining" : "ok") +
                    "\",\"api_version\":\"" QML_API_VERSION "\",\"model\":{\"id\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    b += ",\"ctx\":" + std::to_string(l.ctx) + ",\"embedding\":" + (qml_engine_embed_dim(s->e) ? "true" : "false") +
         "},\"slots\":{\"total\":" + std::to_string(l.slots_total) + ",\"busy\":" + std::to_string(l.slots_busy) +
         "},\"queued\":" + std::to_string(l.queued) + ",\"background\":{\"queued\":" + std::to_string(l.background_queued) +
         ",\"running\":" + std::to_string(l.background_running) + ",\"max\":" + std::to_string(l.background_max) +
         "},\"kv\":{\"pages_total\":" + std::to_string(l.kv_chunks_total) + ",\"pages_free\":" + std::to_string(l.kv_chunks_free) +
         "},\"gpu\":{\"mem_total\":" + std::to_string(l.gpu_mem_total) + ",\"mem_used\":" + std::to_string(l.gpu_mem_used) + "}}";
    send_json(req, 200, b);
}

//------------------------------------------------------------
//Func : handle_env
//GET QML_API_ENV: the QML_* environment switches the engine reads, with their values now (common/qml_env.h)
//  in: s; req; who
// out: none
//------------------------------------------------------------
void handle_env(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    (void) s;
    if (who.role != QML_PRINCIPAL_SERVICE && who.role != QML_PRINCIPAL_ROOT)
        return send_error(req, 403, "env: service and root principals only", "permission_denied");
    std::string b = "{\"switches\":[";
    for (int i = 0; i < QML_ENV_COUNT; i++)
    {
        const qml_env_desc_t * d = qml_env_desc(QML_CAST(qml_env_id_t, i));
        const char * v = qml_env_get(QML_CAST(qml_env_id_t, i));
        b += i ? ",{\"name\":" : "{\"name\":";
        qml_json_escape(b, d->name, strlen(d->name));
        b += std::string(",\"kind\":\"") + (d->kind == QML_ENV_DIAGNOSIS ? "diagnosis" : "operation") + "\",\"value\":";
        if (v)
            qml_json_escape(b, v, strlen(v));
        else
            b += "null";
        b += ",\"default\":";
        qml_json_escape(b, d->def, strlen(d->def));
        b += ",\"description\":";
        qml_json_escape(b, d->about, strlen(d->about));
        b += "}";
    }
    send_json(req, 200, b + "]}");
}

//------------------------------------------------------------
//Func : may_see_request
//  in: who — caller; c — a request in flight
// out: true for root / service, the tenant's administrators, and the user who sent it (its agents included)
//------------------------------------------------------------
bool may_see_request(const qml_principal_t & who, const chat_t * c)
{
    if (who.role == QML_PRINCIPAL_ROOT || who.role == QML_PRINCIPAL_SERVICE)
        return true;
    if (strncmp(who.tenant_id, c->owner.tenant_id, QML_TENANT_ID_MAX) != 0)
        return false;
    return who.role == QML_PRINCIPAL_TENANT || strncmp(who.user_id, c->owner.user_id, QML_USER_ID_MAX) == 0;
}

//------------------------------------------------------------
//Func : handle_requests
//QML_API_REQUESTS: GET the requests in flight, POST /{id}/abort
//  in: s — server; req; who; sub — path after the prefix; cmd
// out: none
//------------------------------------------------------------
void handle_requests(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & sub, evhttp_cmd_type cmd)
{
    const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (sub.empty() || sub == "/")
    {
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET required", "invalid_request_error");
        std::string b = "{\"requests\":[";
        bool first = true;
        std::lock_guard<std::mutex> g(s->mu);
        for (chat_t * c : s->chats)
        {
            std::lock_guard<std::mutex> cg(c->mu);
            if (!c->req_id0 || c->gone.load() || c->sent || !may_see_request(who, c))   // sent: replied, only its commit runs
                continue;
            const std::string id = (c->completion ? "cmpl-" : "chatcmpl-") + std::to_string(c->req_id0);
            b += first ? "{\"id\":" : ",{\"id\":";
            first = false;
            qml_json_escape(b, id.data(), id.size());
            b += ",\"request_id\":";
            qml_json_escape(b, c->rid.data(), c->rid.size());
            b += ",\"run\":";
            qml_json_escape(b, c->run_tag.data(), c->run_tag.size());
            b += ",\"client\":";
            qml_json_escape(b, c->client.data(), c->client.size());
            b += ",\"tenant\":";
            qml_json_escape(b, c->owner.tenant_id, strnlen(c->owner.tenant_id, QML_TENANT_ID_MAX));
            b += ",\"user\":";
            qml_json_escape(b, c->owner.user_id, strnlen(c->owner.user_id, QML_USER_ID_MAX));
            b += ",\"agent\":";
            qml_json_escape(b, c->owner.agent_id, strnlen(c->owner.agent_id, QML_AGENT_ID_MAX));
            b += ",\"session_id\":";
            qml_json_escape(b, c->sess.session_id, strnlen(c->sess.session_id, QML_SESSION_ID_MAX));
            b += std::string(",\"kind\":\"") + (c->completion ? "completion" : "chat") + "\",\"priority\":\"" +
                 (c->q0.priority == 1 ? "background" : "foreground") + "\",\"stream\":" + (c->stream ? "true" : "false") +
                 ",\"auth\":\"" + auth_name(c->auth) + "\",\"round\":" + std::to_string(c->rounds) + ",\"aborted\":" + (c->aborted.load() ? "true" : "false") +
                 ",\"age_ms\":" + std::to_string((now - c->t_start_us) / 1000) + "}";
        }
        return send_json(req, 200, b + "]}");
    }
    const std::string tail = "/abort";
    if (sub.size() <= tail.size() + 1 || sub.compare(sub.size() - tail.size(), tail.size(), tail) != 0)
        return send_error(req, 404, "unknown requests path", "invalid_request_error");
    if (cmd != EVHTTP_REQ_POST)
        return send_error(req, 405, "POST required", "invalid_request_error");
    const std::string id = sub.substr(1, sub.size() - 1 - tail.size());
    uint64_t rid = 0;
    {
        std::lock_guard<std::mutex> g(s->mu);
        for (chat_t * c : s->chats)
        {
            std::lock_guard<std::mutex> cg(c->mu);
            const std::string own = (c->completion ? "cmpl-" : "chatcmpl-") + std::to_string(c->req_id0);
            if (!c->req_id0 || c->gone.load() || c->sent || (id != own && (c->rid.empty() || id != c->rid)) || !may_see_request(who, c))
                continue;
            // the flag first: a server tool loop checks it under the same lock before it submits another round
            c->aborted.store(true);
            rid = c->req_id;
            break;
        }
    }
    if (!rid)
        return send_error(req, 404, "no such request in flight", "invalid_request_error");
    qml_engine_cancel(s->e, rid);
    qml_engine_resume(s->e, rid);                    // a paused stream ends too
    qml_log(QML_LOG_INFO, "server", "request %s aborted by %s/%s", id.c_str(), who.tenant_id, who.user_id);
    send_json(req, 200, "{\"ok\":true}");
}

//------------------------------------------------------------
//Func : handle_me
//GET QML_API_ME: the caller (identity, what it may do, the server tools its chats can use)
//  in: s — server; req; who
// out: none
//------------------------------------------------------------
void handle_me(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    const bool root = who.role == QML_PRINCIPAL_ROOT, admin = root || who.role == QML_PRINCIPAL_TENANT;
    std::string b = "{\"api_version\":\"" QML_API_VERSION "\",\"tenant\":";
    qml_json_escape(b, who.tenant_id, strlen(who.tenant_id));
    b += ",\"user\":";
    qml_json_escape(b, who.user_id, strlen(who.user_id));
    b += ",\"agent\":";
    qml_json_escape(b, who.agent_id, strlen(who.agent_id));
    b += std::string(",\"auth_used\":\"") + auth_name(auth_used(s, req)) + "\"";
    b += std::string(",\"role\":\"") + role_name(who.role) + "\",\"can\":{\"manage_tenant\":" + (admin ? "true" : "false") +
         ",\"manage_all\":" + (root ? "true" : "false") + ",\"knowledge_system\":" + (admin ? "true" : "false") +
         ",\"knowledge_task\":" + (admin ? "true" : "false") + ",\"operations\":" +
         (root || who.role == QML_PRINCIPAL_SERVICE ? "true" : "false") + "}";
    // server tools this caller's chat requests can use: the MCP tools of this server the tenant's tool policy allows
    // ("default": on when a request names no server_tools: the policy's server_tools) and the server's own tools (kind
    // builtin: qml__search_chats / qml__read_chat with RIG per chat, qml__read_attachment when the messages carry attachments). Client
    // tools are the request's own and are not listed
    const std::shared_ptr<const qml_tool_policy_t> gate = tool_policy_of(s, who.tenant_id);
    const std::string role = role_name(who.role), agent = who.agent_id;
    std::string tl;
    // ?schema=1: each tool's arguments (MCP inputSchema), for callers that check an action's arguments before calling
    const bool with_schema = query_u64(req, "schema", 0) != 0;
    auto add = [&](const std::string & name, const std::string & provider, const std::string & desc, bool dflt, bool builtin,
                   const qml_json_t * schema = nullptr) {
        tl += tl.empty() ? "{\"name\":" : ",{\"name\":";
        qml_json_escape(tl, name.data(), name.size());
        tl += ",\"provider\":";
        qml_json_escape(tl, provider.data(), provider.size());
        tl += ",\"description\":";
        qml_json_escape(tl, desc.data(), desc.size());
        tl += std::string(",\"default\":") + (dflt ? "true" : "false") + ",\"kind\":\"" + (builtin ? "builtin" : "mcp") + "\"";
        if (with_schema)
            tl += ",\"inputSchema\":" + (schema && schema->kind == qml_json_t::OBJ ? qml_json_dump(*schema) : std::string("null"));
        tl += "}";
    };
    auto allowed = [&](const std::string & provider, const std::string & name) {
        return !gate || qml_tool_decide(*gate, role, agent, qml_tool_meta_of(*gate, provider, name)) == QML_TOOL_ALLOW;
    };
    if (s->mcp)
        for (const qml_mcp_tool_t & t : qml_mcp_catalog(s->mcp))
        {
            if (!gate || !allowed(t.provider, t.name))
                continue;                                  // server tools need a policy that allows them
            bool dflt = false;
            for (const std::string & w : gate->server_tools)
                dflt = dflt || w == "*" || w == t.provider || w == t.exposed;
            add(t.exposed, t.provider, t.description, dflt, false, &t.schema);
        }
    // the tenant's admin MCP connections this user may use (on by default: a request that names no server_tools gets them)
    {
        const std::shared_ptr<const mcp_tenant_t> mt = mcp_tenant_of(s, who.tenant_id);
        if (mt->client)
            for (const qml_mcp_tool_t & t : qml_mcp_catalog(mt->client.get()))
            {
                const mcp_conn_t * cn = mcp_conn_of(*mt, t.provider);
                if (cn && mcp_tool_kept(*cn, t.name) && mcp_may_use(*cn, who.user_id))
                    add(t.exposed, t.provider, t.description, true, false, &t.schema);
            }
    }
    bool search_dflt = false;                              // on in chats that name no server_tools: the policy's list names it
    if (gate)
        for (const std::string & w : gate->server_tools)
            search_dflt = search_dflt || w == "*" || w == "qml" || w == "qml__search_chats";
    if (qml_engine_rig_per_chat(s->e) && allowed("qml", "search_chats"))
        add("qml__search_chats", "qml", "Search the user's other, earlier chats (not this one) for what was said there.", search_dflt, true);
    if (qml_engine_rig_per_chat(s->e) && allowed("qml", "read_chat"))
        add("qml__read_chat", "qml", "Read the full text of turns of one of the user's other chats, at the place qml__search_chats found.",
            gate && std::find(gate->server_tools.begin(), gate->server_tools.end(), "qml__read_chat") != gate->server_tools.end(), true);
    if (allowed("qml", "read_attachment"))
        add("qml__read_attachment", "qml", "Read a file attached to the chat (documents; images and scanned PDFs by OCR).", true, true);
    b += ",\"tools\":[" + tl + "]}";
    send_json(req, 200, b);
}

//------------------------------------------------------------
//Func : handle_props
//GET QML_API_PROPS and QML_API_PROPS_COMPAT (llama.cpp's GET /props, the same body): the server's properties, the same for
//every caller. llama.cpp's members that apply here (context, slots, the model's name in place of its file path, the chat
//template), then the QML members (authentication modes, features, the tool call syntax found from the template)
//  in: s — server; req; who
// out: none
//------------------------------------------------------------
void handle_props(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    (void) who;
    qml_model_base_t * m = const_cast<qml_model_base_t *>(qml_engine_model(s->e));
    const char * tmpl = m && m->ops->chat_template ? m->ops->chat_template(m) : nullptr;
    qml_engine_load_t ld;
    qml_engine_load(s->e, &ld);
    std::string b = "{\"default_generation_settings\":{\"n_ctx\":" + std::to_string(qml_engine_max_ctx(s->e)) +
                    "},\"total_slots\":" + std::to_string(ld.slots_total) + ",\"model_path\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    b += ",\"model_alias\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    b += ",\"chat_template\":";
    qml_json_escape(b, tmpl ? tmpl : "", tmpl ? strlen(tmpl) : 0);
    // modalities: what the model takes besides text, from its media spec (src/model/media): vision = images (a vision file,
    // --vision), video = video_url videos as frames, audio = audio parts (no audio encoder yet: false)
    const qml_media_spec_t md = media_of(s);
    b += std::string(",\"modalities\":{\"vision\":") + (s->p.vision_path[0] && md.image ? "true" : "false") + ",\"video\":" +
         (md.video.on ? "true" : "false") + ",\"audio\":false},\"build_info\":\"qml-engine api " QML_API_VERSION "\",\"is_sleeping\":false";
    b += ",\"api_version\":\"" QML_API_VERSION "\",\"model\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    std::string modes;
    for (int k = QML_AUTH_KEY; k <= QML_AUTH_GATEWAY; k++)
        if (s->p.auth_modes ? (s->p.auth_modes >> k) & 1 : k == s->p.auth_mode)
            modes += std::string(modes.empty() ? "\"" : ",\"") + auth_name(k) + "\"";
    b += std::string(",\"auth\":\"") + (s->p.auth_mode == 1 ? "jwt" : s->p.auth_mode == 2 ? "gateway" : "key") + "\",\"auth_modes\":[" +
         modes + "]";
    // the tool call syntax found from the model's chat template (diagnostics; mode none = the fixed parsers only)
    if (s->syntax)
        b += ",\"call_syntax\":" + qml_call_syntax_json(*s->syntax);
    bool ocr = false;
    if (s->mcp)
        for (const qml_mcp_tool_t & t : qml_mcp_catalog(s->mcp))
            ocr = ocr || (t.provider == "ocr" && t.name == "read");
    b += std::string(",\"embedding\":") + (qml_engine_embed_dim(s->e) ? "true" : "false") + ",\"knowledge\":" +
         (qml_engine_knowledge(s->e) ? "true" : "false") + ",\"encryption\":" + (qml_engine_encryption(s->e) ? "true" : "false") +
         ",\"ocr\":" + (ocr ? "true" : "false") + "}";
    send_json(req, 200, b);
}

//------------------------------------------------------------
//Func : share_name
//  in: v — qml_share_scope_t
// out: "none" / "tenant" / "global"
//------------------------------------------------------------
const char * share_name(uint8_t v)
{
    return v == QML_SHARE_TENANT ? "tenant" : v == QML_SHARE_GLOBAL ? "global" : "none";
}

//------------------------------------------------------------
//Func : policy_json
//  in: p — policy; stored — 1 = a stored row; att_max, att_max_user — attachment limits (kept by the attachments)
// out: JSON object
//------------------------------------------------------------
std::string policy_json(const qml_tenant_policy_t & p, bool stored, uint64_t att_max, uint64_t att_max_user)
{
    std::string b = "{\"tenant\":";
    qml_json_escape(b, p.tenant_id, strlen(p.tenant_id));
    b += std::string(",\"stored\":") + (stored ? "true" : "false") + ",\"max_store_bytes\":" + std::to_string(p.max_store_bytes) +
         ",\"max_sessions\":" + std::to_string(p.max_sessions) + ",\"max_resident_slots\":" + std::to_string(p.max_resident_slots) +
         ",\"max_ctx\":" + std::to_string(p.max_ctx) + ",\"max_rps\":" + std::to_string(p.max_rps) + ",\"max_tokens\":" +
         std::to_string(p.max_tokens) + ",\"max_n\":" + std::to_string(p.max_n) + ",\"max_grammar_bytes\":" +
         std::to_string(p.max_grammar_bytes) + ",\"grammar_ms\":" + std::to_string(p.grammar_ms) + ",\"weight\":" +
         std::to_string(p.weight) + ",\"share_scope\":\"" + share_name(p.share_scope) + "\",\"encrypt_at_rest\":" +
         (p.encrypt_at_rest ? "true" : "false") + ",\"retrieval_enabled\":" + (p.retrieval_enabled ? "true" : "false") +
         ",\"max_attach_bytes\":" + std::to_string(att_max) + ",\"max_attach_bytes_user\":" + std::to_string(att_max_user) + "}";
    return b;
}

//------------------------------------------------------------
//Func : handle_tenant_policy
//GET / PUT QML_API_TENANT{tenant}/policy
//  in: s — server; req; who; tenant; cmd
// out: none
//------------------------------------------------------------
void handle_tenant_policy(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & tenant,
                          evhttp_cmd_type cmd)
{
    if (!(who.role == QML_PRINCIPAL_ROOT || (who.role == QML_PRINCIPAL_TENANT && tenant == who.tenant_id)))
        return send_error(req, 403, "tenant policy: the tenant's admin or root", "permission_error");
    if (tenant.empty() || tenant.size() >= QML_TENANT_ID_MAX)
        return send_error(req, 400, "bad tenant", "invalid_request_error");
    qml_store_t * st = qml_engine_store(s->e);
    qml_tenant_policy_t p;
    memset(&p, 0, sizeof p);
    const bool stored = st->ops->tenant_get(st, tenant.c_str(), &p) == QML_OK;
    if (!stored)
    {
        memset(&p, 0, sizeof p);
        p.weight = 1;
        p.retrieval_enabled = 1;
    }
    snprintf(p.tenant_id, sizeof p.tenant_id, "%s", tenant.c_str());
    qml_attach_t * att = qml_engine_attachments(s->e);
    uint64_t att_max = 0, att_max_user = 0;
    if (att)
        qml_attach_quota_get(att, tenant, &att_max, &att_max_user);
    if (cmd == EVHTTP_REQ_GET)
        return send_json(req, 200, policy_json(p, stored, att_max, att_max_user));
    if (cmd != EVHTTP_REQ_PUT)
        return send_error(req, 405, "GET or PUT", "invalid_request_error");
    evbuffer * inb = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(inb);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(inb, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    // members left out keep their value; numbers must be whole and not negative
    bool ok = true;
    auto num = [&](const char * k, uint64_t max, auto * dst) {
        const qml_json_t * v = j.get(k);
        if (!v)
            return;
        if (v->kind != qml_json_t::NUM || v->num < 0 || v->num > QML_CAST(double, max) || QML_FLOAT_NOT_EQ(v->num, QML_CAST(double, QML_CAST(uint64_t, v->num))))
            ok = false;
        else
            *dst = QML_CAST(std::remove_pointer_t<decltype(dst)>, v->num);
    };
    auto flag = [&](const char * k, uint8_t * dst) {
        const qml_json_t * v = j.get(k);
        if (!v)
            return;
        if (v->kind != qml_json_t::BOOL)
            ok = false;
        else
            *dst = v->b ? 1 : 0;
    };
    num("max_store_bytes", UINT64_MAX >> 1, &p.max_store_bytes);
    num("max_sessions", UINT32_MAX, &p.max_sessions);
    num("max_resident_slots", UINT32_MAX, &p.max_resident_slots);
    num("max_ctx", UINT32_MAX, &p.max_ctx);
    num("max_rps", UINT32_MAX, &p.max_rps);
    num("max_tokens", UINT32_MAX, &p.max_tokens);
    num("max_n", UINT32_MAX, &p.max_n);
    num("max_grammar_bytes", UINT32_MAX, &p.max_grammar_bytes);
    num("grammar_ms", UINT32_MAX, &p.grammar_ms);
    num("weight", UINT16_MAX, &p.weight);
    const bool att_set = j.get("max_attach_bytes") || j.get("max_attach_bytes_user");
    num("max_attach_bytes", UINT64_MAX >> 1, &att_max);
    num("max_attach_bytes_user", UINT64_MAX >> 1, &att_max_user);
    flag("encrypt_at_rest", &p.encrypt_at_rest);
    flag("retrieval_enabled", &p.retrieval_enabled);
    if (const qml_json_t * v = j.get("share_scope"))
    {
        if (v->kind == qml_json_t::STR && (v->str == "none" || v->str == "tenant" || v->str == "global"))
            p.share_scope = v->str == "tenant" ? QML_SHARE_TENANT : v->str == "global" ? QML_SHARE_GLOBAL : QML_SHARE_NONE;
        else
            ok = false;
    }
    if (p.share_scope == QML_SHARE_GLOBAL && who.role != QML_PRINCIPAL_ROOT)
        return send_error(req, 403, "share_scope global: root only (prefixes shared across tenants)", "permission_error");
    if (!ok)
        return send_error(req, 400, "policy members: whole numbers >= 0, booleans, share_scope none / tenant / global",
                          "invalid_request_error");
    if (att_set && !att)
        return send_error(req, 501, "max_attach_bytes: attachments are not available on this server", "server_error");
    const qml_status_t r = qml_engine_tenant_policy_put(s->e, &who, &p);
    if (r != QML_OK)
        return send_status(req, r);
    // the attachment limits are kept by the attachments (their own database)
    if (att_set)
    {
        const qml_status_t ra = qml_attach_quota_put(att, tenant, att_max, att_max_user);
        if (ra != QML_OK)
            return send_status(req, ra);
    }
    return send_json(req, 200, policy_json(p, true, att_max, att_max_user));
}

//------------------------------------------------------------
//Func : apr_json
//  in: a — approval (apr_mu held)
// out: its JSON object (QML_API_APPROVALS)
//------------------------------------------------------------
std::string apr_json(const approval_t & a)
{
    static const char * const k_state[] = { "pending", "approved", "rejected", "expired" };
    std::string b = "{\"id\":";
    qml_json_escape(b, a.id.data(), a.id.size());
    b += std::string(",\"state\":\"") + k_state[a.state] + "\",\"name\":";
    qml_json_escape(b, a.name.data(), a.name.size());
    b += ",\"arguments\":";
    qml_json_escape(b, a.args.data(), a.args.size());
    b += ",\"call_id\":";
    qml_json_escape(b, a.call_id.data(), a.call_id.size());
    b += ",\"session_id\":";
    qml_json_escape(b, a.session_id.data(), a.session_id.size());
    b += ",\"user\":";
    qml_json_escape(b, a.owner.user_id, strlen(a.owner.user_id));
    b += ",\"agent\":";
    qml_json_escape(b, a.owner.agent_id, strlen(a.owner.agent_id));
    b += std::string(",\"approver\":\"") + (a.approver_user ? "user" : "admin") + "\",\"created_at\":" + std::to_string(a.created_at) +
         ",\"expires_at\":" + std::to_string(a.expires_at);
    if (a.state != 0)
    {
        b += ",\"decided_at\":" + std::to_string(a.decided_at) + ",\"decided_by\":";
        qml_json_escape(b, a.decided_by.data(), a.decided_by.size());
        b += a.state == 2 ? ",\"reason\":" : ",\"note\":";
        qml_json_escape(b, a.note.data(), a.note.size());
    }
    if (a.state == 1 && a.ran)
    {
        b += ",\"content\":";
        qml_json_escape(b, a.content.data(), a.content.size());
        char t[64];
        snprintf(t, sizeof t, ",\"is_error\":%s,\"ms\":%.1f", a.is_error ? "true" : "false", a.ms);
        b += t;
    }
    return b + "}";
}

//------------------------------------------------------------
//Func : apr_audit
//the audit record and log line of a decision
//  in: s; a — approval (a copy: written without apr_mu)
// out: none
//------------------------------------------------------------
void apr_audit(qml_server * s, const approval_t & a)
{
    kn_audit(s, a.owner, std::string(a.owner.tenant_id) + "/tools/" + a.name, a.state == 1, QML_AUDIT_TOOL_APPROVAL);
    static const char * const k_state[] = { "pending", "approved", "rejected", "expired" };
    qml_log(QML_LOG_INFO, "tools", "approval %s of %s (%s/%s%s%s): %s by %s", a.id.c_str(), a.name.c_str(), a.owner.tenant_id,
            a.owner.user_id, a.owner.agent_id[0] ? "/" : "", a.owner.agent_id, k_state[a.state], a.decided_by.empty() ? "-" : a.decided_by.c_str());
}

//------------------------------------------------------------
//Func : apr_expire
//pending approvals past their time become expired; decided ones beyond k_apr_kept are dropped, oldest first
//  in: s; now — unix seconds
// out: none (audit records written after apr_mu is released)
//------------------------------------------------------------
void apr_expire(qml_server * s, int64_t now)
{
    const size_t k_apr_kept = 10000;
    std::vector<approval_t> gone;
    {
        std::lock_guard<std::mutex> g(s->apr_mu);
        for (auto & kv : s->approvals)
            if (kv.second.state == 0 && now >= kv.second.expires_at)
            {
                approval_t & a = kv.second;
                a.state = 3;
                a.decided_at = now;
                a.content = "The call was not run: no one approved it in time.";
                a.is_error = true;
                gone.push_back(a);
            }
        while (s->approvals.size() > k_apr_kept)
        {
            auto old = s->approvals.end();
            for (auto it = s->approvals.begin(); it != s->approvals.end(); ++it)
                if (it->second.state != 0 && (old == s->approvals.end() || it->second.created_at < old->second.created_at))
                    old = it;
            if (old == s->approvals.end())
                break;
            s->apr_by_call.erase(old->second.call_id);
            s->approvals.erase(old);
        }
    }
    for (const approval_t & a : gone)
        apr_audit(s, a);
}

//------------------------------------------------------------
//Func : apr_run
//worker thread: runs an approved call (MCP) and records its result; taint and the call's audit record as a direct call
//  in: s; id — approval id
// out: none
//------------------------------------------------------------
void apr_run(qml_server * s, const std::string & id)
{
    approval_t a;
    {
        std::lock_guard<std::mutex> g(s->apr_mu);
        auto it = s->approvals.find(id);
        if (it == s->approvals.end())
            return;
        a = it->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string text, err, outputs;
    bool is_err = false;
    std::vector<qml_mcp_file_t> files;
    qml_mcp_t * const via = a.via ? a.via.get() : s->mcp;    // an admin connection's or a request's own tool: its client
    const qml_status_t r = via ? qml_mcp_call(via, a.name, a.args, &text, &is_err, &err, &files) : QML_ERR_MAKE(QML_MOD_SERVER, QML_E_UNSUPPORTED);
    if (r == QML_OK && !is_err && !files.empty())
        tool_files(s, a.owner, std::string(), files, &text, &outputs);
    if (r != QML_OK)
    {
        text = "tool call failed: " + (err.empty() ? std::string("no tool server") : err);
        is_err = true;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (qml_tool_gate_t * g = qml_engine_tool_gate(s->e))
        if (r == QML_OK)
            qml_tool_gate_result(g, a.session, a.meta);
    kn_audit(s, a.owner, std::string(a.owner.tenant_id) + "/tools/" + a.name, r == QML_OK && !is_err, QML_AUDIT_TOOL_CALL);
    std::lock_guard<std::mutex> g(s->apr_mu);
    auto it = s->approvals.find(id);
    if (it == s->approvals.end())
        return;
    it->second.content = text;
    it->second.is_error = is_err;
    it->second.ms = ms;
    it->second.ran = true;
}

//------------------------------------------------------------
//Func : apr_round
//an answer whose calls all go to server tools and one of them waits for a person (policy "approval": "wait"): every
//call of it gets an approval; allowed ones are approved by the policy and run at once, refused ones (call_errors)
//carry the reason; the answer is returned with its calls and their approval ids in qml.tool_gate
//  in: c — chat (mu held); res — the answer's result
// out: true when the calls wait (the answer is returned as it is)
//------------------------------------------------------------
bool apr_round(chat_t * c, const qml_result_t * res)
{
    if (!c->gate || !c->gate->approval_wait || c->call_ids.size() != c->calls.size())
        return false;
    bool wait = false;
    for (const auto & call : c->calls)
    {
        auto it = c->exposed.find(call.first);
        wait = wait || (it != c->exposed.end() && it->second.server && it->second.decision == QML_TOOL_APPROVE);
    }
    if (!wait)
        return false;
    qml_server * s = c->io->srv;
    const int64_t now = now_s();
    std::vector<std::string> run;
    std::lock_guard<std::mutex> g(s->apr_mu);
    for (size_t i = 0; i < c->calls.size(); i++)
    {
        approval_t a;
        uint8_t rnd[8];
        if (RAND_bytes(rnd, sizeof rnd) != 1)
            return false;
        char hx[17];
        for (int k = 0; k < 8; k++)
            snprintf(hx + 2 * k, 3, "%02x", rnd[k]);
        a.id = std::string("apr_") + hx;
        a.call_id = c->call_ids[i];
        a.name = c->calls[i].first;
        a.args = c->calls[i].second;
        a.session_id = res->id.session_id;
        a.session = res->id.hash;
        a.owner = c->owner;
        a.approver_user = c->gate->approver_user;
        a.created_at = now;
        a.expires_at = now + c->gate->approval_ttl_s;
        auto x = c->exposed.find(a.name);
        auto bad = c->call_errors.find(a.name + "\n" + a.args);
        std::string reason;
        if (bad != c->call_errors.end())
        {
            a.state = 2;                                      // refused by the gateway: the model gets the reason
            a.decided_by = "policy";
            a.content = bad->second;
            a.is_error = true;
            reason = "arguments refused";
        }
        else if (x != c->exposed.end() && x->second.builtin)
        {
            a.state = 2;
            a.decided_by = "policy";
            a.content = "Not run: built-in tool calls next to calls waiting for approval are not run; call it again.";
            a.is_error = true;
            reason = "not run";
        }
        else if (x != c->exposed.end() && x->second.decision == QML_TOOL_APPROVE)
        {
            a.meta = x->second.meta;
            a.via = x->second.via;
            reason = "waits for approval (POST /v1/qml/approvals/" + a.id + "/approve)";
        }
        else
        {
            a.meta = x != c->exposed.end() ? x->second.meta : qml_tool_meta_t();
            a.via = x != c->exposed.end() ? x->second.via : nullptr;
            a.state = 1;                                      // allowed: approved by the policy, runs now
            a.decided_by = "policy";
            a.decided_at = now;
            run.push_back(a.id);
            reason = "allowed by the policy; runs now";
        }
        if (a.state != 0 && a.decided_at == 0)
            a.decided_at = now;
        c->gate_note += c->gate_note.empty() ? "" : ",";
        c->gate_note += "{\"choice\":0,\"name\":";
        qml_json_escape(c->gate_note, a.name.data(), a.name.size());
        c->gate_note += std::string(",\"decision\":\"") + (a.state == 0 ? "approve" : a.state == 1 ? "allow" : "deny") + "\",\"reason\":";
        qml_json_escape(c->gate_note, reason.data(), reason.size());
        c->gate_note += ",\"id\":";
        qml_json_escape(c->gate_note, a.call_id.data(), a.call_id.size());
        c->gate_note += ",\"approval_id\":\"" + a.id + "\"}";
        s->apr_by_call[a.call_id] = a.id;
        s->approvals[a.id] = a;
    }
    for (const std::string & id : run)
        std::thread(apr_run, s, id).detach();
    return true;
}

//------------------------------------------------------------
//Func : apr_fill
//a tool message of a new turn that answers a call which waited for a person: its content becomes the recorded result
//  in: s; who — the request's principal; session — owner hash of the request's session; sid_given — the request named it
//  in: m (in/out) — the message
// out: 0 (filled, or not such a call), 403 (another user's / session's call), 409 (still pending or running); why (out)
//------------------------------------------------------------
int apr_fill(qml_server * s, const qml_principal_t & who, uint64_t session, bool sid_given, smsg_t & m, std::string * why)
{
    if (m.call_id.empty())
        return 0;
    apr_expire(s, now_s());
    std::lock_guard<std::mutex> g(s->apr_mu);
    auto c = s->apr_by_call.find(m.call_id);
    if (c == s->apr_by_call.end())
        return 0;
    auto it = s->approvals.find(c->second);
    if (it == s->approvals.end())
        return 0;
    const approval_t & a = it->second;
    if (strcmp(a.owner.tenant_id, who.tenant_id) || strcmp(a.owner.user_id, who.user_id) || strcmp(a.owner.agent_id, who.agent_id) ||
        (sid_given && a.session != session))
    {
        *why = "the call " + a.id + " belongs to another session";
        return 403;
    }
    if (a.state == 0 || (a.state == 1 && !a.ran))
    {
        *why = std::string("the call ") + (a.state == 0 ? "still waits for approval (" : "is still running (") + a.id + ")";
        return 409;
    }
    m.text = a.state == 2 && a.decided_by != "policy" ? "Not run: " + a.decided_by + " rejected the call" + (a.note.empty() ? "." : ": " + a.note)
                                                     : a.content;
    return 0;
}

//------------------------------------------------------------
//Type : ajob_t — POST QML_API_APPROVALS /{id}/approve: the run of the call, answered on the loop thread
//------------------------------------------------------------
struct ajob_t
{
    io_t *           io = nullptr;
    evhttp_request * req = nullptr;
    event *          ev = nullptr;
    std::string      id;
};

//------------------------------------------------------------
//Func : ajob_reply
//loop thread: the approval after its call ran
//  in: arg — ajob_t
// out: none
//------------------------------------------------------------
void ajob_reply(evutil_socket_t, short, void * arg)
{
    ajob_t * m = QML_PTR_CAST(ajob_t *, arg);
    qml_server * s = m->io->srv;
    std::string b;
    {
        std::lock_guard<std::mutex> g(s->apr_mu);
        auto it = s->approvals.find(m->id);
        b = it == s->approvals.end() ? std::string() : apr_json(it->second);
    }
    if (b.empty())
        send_error(m->req, 404, "no approval " + m->id, "invalid_request_error");
    else
        send_json(m->req, 200, b);
    event_free(m->ev);
    delete m;
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb--;
    }
    s->cv.notify_all();
}

//------------------------------------------------------------
//Func : handle_approvals
//QML_API_APPROVALS (qml_api.h)
//  in: io; req; who; sub — path after the prefix ("", "/{id}", "/{id}/approve", "/{id}/reject"); cmd
// out: none
//------------------------------------------------------------
void handle_approvals(io_t * io, evhttp_request * req, const qml_principal_t & who, const std::string & sub, evhttp_cmd_type cmd)
{
    qml_server * s = io->srv;
    const int64_t now = now_s();
    apr_expire(s, now);
    const bool admin = who.role == QML_PRINCIPAL_TENANT || who.role == QML_PRINCIPAL_SERVICE || who.role == QML_PRINCIPAL_ROOT;
    const bool any_tenant = who.role == QML_PRINCIPAL_SERVICE || who.role == QML_PRINCIPAL_ROOT;
    auto may_see = [&](const approval_t & a) {
        if (!any_tenant && strcmp(a.owner.tenant_id, who.tenant_id))
            return false;
        return admin || !strcmp(a.owner.user_id, who.user_id);
    };
    auto may_decide = [&](const approval_t & a) {
        if (!any_tenant && strcmp(a.owner.tenant_id, who.tenant_id))
            return false;
        // "user": the session's owner, never an agent (an agent does not approve its own calls)
        return admin || (a.approver_user && !strcmp(a.owner.user_id, who.user_id) && !who.agent_id[0]);
    };
    if (sub.empty() || sub == "/")
    {
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET required", "invalid_request_error");
        std::string state, session;
        {
            const evhttp_uri * u = evhttp_request_get_evhttp_uri(req);
            const char * qs = u ? evhttp_uri_get_query(u) : nullptr;
            evkeyvalq kv;
            if (qs && evhttp_parse_query_str(qs, &kv) == 0)
            {
                if (const char * v = evhttp_find_header(&kv, "state"))
                    state = v;
                if (const char * v = evhttp_find_header(&kv, "session_id"))
                    session = v;
                evhttp_clear_headers(&kv);
            }
        }
        static const char * const k_state[] = { "pending", "approved", "rejected", "expired" };
        if (!state.empty() && state != "pending" && state != "approved" && state != "rejected" && state != "expired")
            return send_error(req, 400, "state: pending, approved, rejected or expired", "invalid_request_error");
        std::string b = "{\"approvals\":[";
        size_t n = 0;
        std::lock_guard<std::mutex> g(s->apr_mu);
        for (const auto & kv : s->approvals)
        {
            const approval_t & a = kv.second;
            if (!may_see(a) || (!state.empty() && state != k_state[a.state]) || (!session.empty() && session != a.session_id))
                continue;
            b += n++ ? "," : "";
            b += apr_json(a);
        }
        return send_json(req, 200, b + "]}");
    }
    const size_t sl = sub.find('/', 1);
    const std::string id = sub.substr(1, sl == std::string::npos ? std::string::npos : sl - 1);
    const std::string act = sl == std::string::npos ? std::string() : sub.substr(sl + 1);
    if (act.empty())
    {
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET required", "invalid_request_error");
        std::lock_guard<std::mutex> g(s->apr_mu);
        auto it = s->approvals.find(id);
        if (it == s->approvals.end() || !may_see(it->second))
            return send_error(req, 404, "no approval " + id, "invalid_request_error");
        return send_json(req, 200, apr_json(it->second));
    }
    if (act != "approve" && act != "reject")
        return send_error(req, 404, "unknown approvals path", "invalid_request_error");
    if (cmd != EVHTTP_REQ_POST)
        return send_error(req, 405, "POST required", "invalid_request_error");
    evbuffer * in = evhttp_request_get_input_buffer(req);
    std::string body(evbuffer_get_length(in), '\0');
    evbuffer_copyout(in, &body[0], body.size());
    qml_json_t j;
    const char * key = act == "approve" ? "note" : "reason";
    if (!body.empty() && (!qml_json_parse(body.data(), body.size(), &j, nullptr) || j.kind != qml_json_t::OBJ ||
                          (j.get(key) && j.get(key)->kind != qml_json_t::STR)))
        return send_error(req, 400, std::string("body: a JSON object {") + key + "?: text}", "invalid_request_error");
    approval_t done;
    {
        std::lock_guard<std::mutex> g(s->apr_mu);
        auto it = s->approvals.find(id);
        if (it == s->approvals.end() || (!may_see(it->second) && !may_decide(it->second)))
            return send_error(req, 404, "no approval " + id, "invalid_request_error");
        approval_t & a = it->second;
        if (!may_decide(a))
            return send_error(req, 403, std::string("the tool policy lets ") + (a.approver_user ? "the session's owner or a tenant administrator" : "a tenant administrator") +
                              " decide this call", "permission_denied");
        if (a.state != 0)
            return send_error(req, 409, "approval " + id + " is already decided", "conflict");
        a.state = act == "approve" ? 1 : 2;
        a.decided_at = now;
        a.decided_by = who.user_id[0] ? who.user_id : role_name(who.role);
        if (const qml_json_t * v = j.get(key))
            a.note = v->str.substr(0, 1000);
        done = a;
    }
    apr_audit(s, done);
    if (done.state == 2)
    {
        std::lock_guard<std::mutex> g(s->apr_mu);
        return send_json(req, 200, apr_json(s->approvals[id]));
    }
    ajob_t * m = new ajob_t;
    m->io = io;
    m->req = req;
    m->id = id;
    m->ev = event_new(io->base, -1, 0, ajob_reply, m);
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb++;
    }
    std::thread([s, m]() {
        apr_run(s, m->id);
        event_active(m->ev, EV_READ, 0);
    }).detach();
}

//------------------------------------------------------------
//Type : rjob_t — POST QML_API_KEK /rewrap: the store pass off the loop thread
//------------------------------------------------------------
struct rjob_t
{
    io_t *           io = nullptr;
    evhttp_request * req = nullptr;
    event *          ev = nullptr;
    qml_status_t     r = QML_OK;
    uint64_t         done = 0, failed = 0;
    std::string      err;
};

//------------------------------------------------------------
//Func : rjob_reply
//loop thread: the counts of the rewrap
//  in: arg — rjob_t
// out: none
//------------------------------------------------------------
void rjob_reply(evutil_socket_t, short, void * arg)
{
    rjob_t * m = QML_PTR_CAST(rjob_t *, arg);
    qml_server * s = m->io->srv;
    if (m->r == QML_OK)
        send_json(m->req, 200, "{\"rewrapped\":" + std::to_string(m->done) + ",\"failed\":" + std::to_string(m->failed) + "}");
    else if (QML_IS(m->r, QML_E_UNSUPPORTED))
        send_error(m->req, 409, "the engine has no KEK (--kek-file or --kek-pkcs11-module)", "conflict");
    else
        send_error(m->req, 500, "KEK rewrap: " + m->err, "server_error");
    event_free(m->ev);
    delete m;
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb--;
    }
    s->cv.notify_all();
}

//------------------------------------------------------------
//Func : handle_kek_rewrap
//POST QML_API_KEK /rewrap (qml_api.h)
//  in: io; req; who; cmd
// out: none
//------------------------------------------------------------
void handle_kek_rewrap(io_t * io, evhttp_request * req, const qml_principal_t & who, evhttp_cmd_type cmd)
{
    qml_server * s = io->srv;
    if (cmd != EVHTTP_REQ_POST)
        return send_error(req, 405, "POST required", "invalid_request_error");
    if (who.role != QML_PRINCIPAL_ROOT)
        return send_error(req, 403, "KEK rewrap is for root", "permission_denied");
    qml_store_t * st = qml_engine_store(s->e);
    if (!st)
        return send_error(req, 409, "no store", "conflict");
    rjob_t * m = new rjob_t;
    m->io = io;
    m->req = req;
    m->ev = event_new(io->base, -1, 0, rjob_reply, m);
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->n_emb++;
    }
    std::thread([st, m]() {
        m->r = st->ops->key_rewrap(st, &m->done, &m->failed);
        if (m->r != QML_OK)
            m->err = qml_last_error_detail();
        qml_log(QML_LOG_INFO, "keys", "KEK rewrap: %llu rewrapped, %llu failed", QML_CAST(unsigned long long, m->done),
                QML_CAST(unsigned long long, m->failed));
        event_active(m->ev, EV_READ, 0);
    }).detach();
}
