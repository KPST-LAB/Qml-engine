// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_control.inc — control commands, session messages, import, tokenize, templates.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Type : cmd_name_t — control command names of the HTTP API
//------------------------------------------------------------
struct cmd_name_t
{
    const char * name;
    uint8_t      type;
};
const cmd_name_t k_cmds[] = { { "prewarm", QML_CMD_PREWARM },         { "purge_cache", QML_CMD_PURGE_CACHE },
                              { "backup_now", QML_CMD_BACKUP_NOW },   { "delete", QML_CMD_DELETE },
                              { "sweep_blobs", QML_CMD_SWEEP_BLOBS }, { "compact", QML_CMD_COMPACT },
                              { "copy_session", QML_CMD_COPY_SESSION }, { "migrate", QML_CMD_MIGRATE },
                              { "export_qsf", QML_CMD_EXPORT_QSF },   { "import_qsf", QML_CMD_IMPORT_QSF },
                              { "restore", QML_CMD_RESTORE } };

//------------------------------------------------------------
//Func : cmd_name
//  in: type — qml_cmd_type_t
// out: API name ("" unknown)
//------------------------------------------------------------
const char * cmd_name(uint8_t type)
{
    for (const auto & c : k_cmds)
        if (c.type == type)
            return c.name;
    return "";
}

//------------------------------------------------------------
//Func : handle_control_post
//POST /v1/qml/control {"command": name, "session_id": id}: the command is posted to the store for
//this engine process and runs on its control thread; 202 with the command id. A user may delete
//its own session; the other commands need a tenant administrator (its tenant), sweep_blobs a
//service / root principal.
//  in: s — server; req — request; who — principal
// out: none
//------------------------------------------------------------
void handle_control_post(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    const qml_json_t * cn = j.get("command");
    uint8_t type = 0;
    for (const auto & c : k_cmds)
        if (cn && cn->kind == qml_json_t::STR && cn->str == c.name)
            type = c.type;
    if (!type)
        return send_error(req, 400, "command: one of prewarm, purge_cache, backup_now, delete, sweep_blobs, compact, "
                                    "copy_session, migrate, export_qsf, import_qsf, restore", "invalid_request_error");
    qml_control_cmd_t c;
    memset(&c, 0, sizeof c);
    c.cmd_type = type;
    c.target_node = qml_engine_store(s->e)->params.node_id;
    c.target_pid = getpid();
    c.issuer = who;
    if (type == QML_CMD_SWEEP_BLOBS)
    {
        if (who.role != QML_PRINCIPAL_SERVICE && who.role != QML_PRINCIPAL_ROOT)
            return send_error(req, 403, "sweep_blobs needs a service or root principal", "permission_error");
    }
    else
    {
        const qml_json_t * sid = j.get("session_id");
        if (!sid || sid->kind != qml_json_t::STR || session_key(s, &who, sid->str, &c.target) != QML_OK)
            return send_error(req, 400, "session_id required", "invalid_request_error");
        if (qml_engine_authorize(&who, &c.target) != QML_OK ||
            (type != QML_CMD_DELETE && who.role == QML_PRINCIPAL_USER))
            return send_error(req, 403, "not allowed for this principal", "permission_error");
        // copy_session / import_qsf: "dest_session_id" (same principal rules)
        const qml_json_t * dsid = j.get("dest_session_id");
        if (dsid && dsid->kind == qml_json_t::STR)
        {
            if (session_key(s, &who, dsid->str, &c.dest) != QML_OK || qml_engine_authorize(&who, &c.dest) != QML_OK)
                return send_error(req, 403, "destination not allowed", "permission_error");
        }
        else if (type == QML_CMD_COPY_SESSION)
            return send_error(req, 400, "copy_session needs dest_session_id", "invalid_request_error");
    }
    int64_t id = 0;
    qml_status_t r = qml_control_submit(qml_engine_store(s->e), &c, &id);
    if (r != QML_OK)
        return send_status(req, r);
    send_json(req, 202, "{\"cmd_id\":" + std::to_string(id) + ",\"command\":\"" + cmd_name(type) + "\",\"status\":\"pending\"}");
}

//------------------------------------------------------------
//Func : handle_control_get
//GET /v1/qml/control/<id>: status of a command (the caller must be allowed on its session)
//  in: s — server; req — request; who — caller; key — id text
// out: none
//------------------------------------------------------------
void handle_control_get(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & key)
{
    char * end = nullptr;
    const long long id = strtoll(key.c_str(), &end, 10);
    if (key.empty() || !end || *end)
        return send_error(req, 400, "bad command id", "invalid_request_error");
    qml_control_cmd_t c;
    memset(&c, 0, sizeof c);
    qml_status_t r = qml_engine_store(s->e)->ops->control_get(qml_engine_store(s->e), id, &c);
    if (r != QML_OK)
        return send_status(req, r);
    // only who may act on the command's session sees it (service / root: all; commands without a
    // session, such as sweep_blobs, are theirs); others get the same answer as for no command
    const bool all = who.role == QML_PRINCIPAL_SERVICE || who.role == QML_PRINCIPAL_ROOT;
    if (!all && (!c.target.user_id[0] || qml_engine_authorize(&who, &c.target) != QML_OK))
        return send_error(req, 404, "no such command", "invalid_request_error");
    static const char * const st[] = { "pending", "claimed", "done", "failed" };
    std::string b = "{\"cmd_id\":" + std::to_string(id) + ",\"command\":\"" + cmd_name(c.cmd_type) + "\",\"status\":\"" +
                    (c.status < 4 ? st[c.status] : "?") + "\",\"result\":" + std::to_string(c.result);
    if (c.status == QML_CMD_FAILED)
    {
        const char * m = qml_status_str(QML_CAST(qml_status_t, c.result));
        b += ",\"error\":";
        qml_json_escape(b, m, strlen(m));
    }
    send_json(req, 200, b + "}");
}

//------------------------------------------------------------
//Func : turn_json
//qml_engine_export_turns callback: one turn appended to a JSON array
//  in: user — std::string; t — turn
// out: none
//------------------------------------------------------------
void turn_json(void * user, const qml_turn_text_t * t)
{
    static const char * const names[] = { "", "system", "user", "assistant", "tool", "user" };
    std::string & b = *QML_PTR_CAST(std::string *, user);
    if (b.back() != '[')
        b += ",";
    b += "{\"role\":\"" + std::string(t->role < 6 ? names[t->role] : "") + "\",\"text\":";
    qml_json_escape(b, t->text, strlen(t->text));
    if (t->archived)
        b += ",\"archived\":true";
    b += "}";
}

//------------------------------------------------------------
//Func : utf8_len
//  in: t
// out: characters (code points) of t
//------------------------------------------------------------
size_t utf8_len(const std::string & t)
{
    size_t n = 0;
    for (const char c_raw : t)
    {
        const unsigned char c = QML_CAST(unsigned char, c_raw);        // the bytes of the text, unsigned
        n += (c & 0xC0) != 0x80;
    }
    return n;
}

//------------------------------------------------------------
//Func : utf8_at
//  in: t; n — characters
// out: byte offset of character n of t (t.size() past the end)
//------------------------------------------------------------
size_t utf8_at(const std::string & t, size_t n)
{
    size_t i = 0;
    for (; i < t.size(); i++)
        if ((QML_CAST(unsigned char, t[i]) & 0xC0) != 0x80 && n-- == 0)
            return i;
    return t.size();
}

//------------------------------------------------------------
//Type : msg_page_t — the JSON of a messages page being built (message_json)
//------------------------------------------------------------
struct msg_page_t
{
    std::string b;
    size_t      max_chars;   // 0 = whole messages
    size_t      n;
    const qml_server * srv;  // the answers' parser (calls_of)
    qml_principal_t who;     // the caller: the names of the attachments of file parts (content_json)
    std::vector<std::string> open_calls;   // ids of the last assistant message's calls its tool results answer, in order
};

//------------------------------------------------------------
//Func : content_json
//a stored message's text as the content of an OpenAI chat message: a string, or, when the message holds images
//(the engine's marks "\x1e" attachment id "\x1f" at their places), an array of text parts and file parts
//{"type":"file","file":{"file_id","filename"}} (filename when the caller may read the attachment)
//  in: s; who; text — the stored text; plain (out) — the text without the marks
// out: JSON text of the content
//------------------------------------------------------------
std::string content_json(const qml_server * s, const qml_principal_t & who, const std::string & text, std::string * plain)
{
    plain->clear();
    if (text.find('\x1e') == std::string::npos)
    {
        *plain = text;
        std::string b;
        qml_json_escape(b, text.data(), text.size());
        return b;
    }
    std::string b = "[";
    auto add_text = [&](const std::string & seg) {
        size_t x = 0, y = seg.size();
        while (x < y && isspace(QML_CAST(unsigned char, seg[x])))
            x++;
        while (y > x && isspace(QML_CAST(unsigned char, seg[y - 1])))
            y--;
        if (y == x)
            return;
        *plain += (plain->empty() ? "" : "\n") + seg.substr(x, y - x);
        b += b.size() > 1 ? ",{\"type\":\"text\",\"text\":" : "{\"type\":\"text\",\"text\":";
        qml_json_escape(b, seg.data() + x, y - x);
        b += "}";
    };
    size_t at = 0;
    for (;;)
    {
        const size_t m = text.find('\x1e', at);
        const size_t e = m == std::string::npos ? std::string::npos : text.find('\x1f', m);
        if (e == std::string::npos)
        {
            add_text(text.substr(at));
            break;
        }
        add_text(text.substr(at, m - at));
        const std::string id = text.substr(m + 1, e - m - 1);
        b += b.size() > 1 ? ",{\"type\":\"file\",\"file\":{\"file_id\":" : "{\"type\":\"file\",\"file\":{\"file_id\":";
        qml_json_escape(b, id.data(), id.size());
        qml_attach_meta_t am;
        if (qml_attach_get(qml_engine_attachments(s->e), &who, id, &am, nullptr) == QML_OK && !am.name.empty())
        {
            b += ",\"filename\":";
            qml_json_escape(b, am.name.data(), am.name.size());
        }
        b += "}}";
        at = e + 1;
    }
    return b + "]";
}

//------------------------------------------------------------
//Func : calls_of
//a stored assistant message as its text and its tool calls, read by the parser of the answers (parse_answer): pages
//and single messages give the text without the model's call markup, as the chat response did
//  in: s; text — the stored message; content (out) — the text outside the calls (text itself when it holds no call)
// out: the calls (name, arguments as JSON object text)
//------------------------------------------------------------
std::vector<std::pair<std::string, std::string>> calls_of(const qml_server * s, const std::string & text, std::string * content)
{
    std::string c, reasoning;
    std::vector<std::pair<std::string, std::string>> calls;
    parse_answer(s->tkind, text, true, c, reasoning, calls, std::string(), s->r_open, s->r_close, s->syntax, nullptr, s->call_open, s->call_close);
    *content = calls.empty() ? text : c;
    return calls;
}

//------------------------------------------------------------
//Func : stored_calls_json
//  in: mid — id of the message that holds the calls; calls
// out: OpenAI tool_calls array text; the ids are "call_<mid>_<index>" (a stored call keeps no id of its request)
//------------------------------------------------------------
std::string stored_calls_json(const std::string & mid, const std::vector<std::pair<std::string, std::string>> & calls)
{
    std::string b = "[";
    for (size_t i = 0; i < calls.size(); i++)
    {
        b += i ? ",{\"id\":" : "{\"id\":";
        const std::string id = "call_" + mid + "_" + std::to_string(i);
        qml_json_escape(b, id.data(), id.size());
        b += ",\"type\":\"function\",\"function\":{\"name\":";
        qml_json_escape(b, calls[i].first.data(), calls[i].first.size());
        b += ",\"arguments\":";
        qml_json_escape(b, calls[i].second.data(), calls[i].second.size());
        b += "}}";
    }
    return b + "]";
}

//------------------------------------------------------------
//Func : stored_reasoning
//a stored answer's reasoning out of its text, the way a streamed answer is split (split_push): the model's reasoning
//markers (an empty "<think>\n\n</think>" of thinking off included) are not content; GET .../messages showed them as text and
//the app drew them into the answer when it opened the conversation again
//  in: s; text (in/out) — the answer's text, its content after; reasoning (out)
// out: none
//------------------------------------------------------------
void stored_reasoning(const qml_server * s, std::string & text, std::string & reasoning)
{
    reasoning.clear();
    if (!s || s->fam == FAM_NONE || text.empty())
        return;
    chat_t c;
    c.fam = s->fam, c.r_open = s->r_open, c.r_close = s->r_close;
    // a generation prompt ending with the open marker: the stored answer starts in the reasoning when it has only the close
    c.sstate = s->fam == FAM_THINK && s->gen_think && text.find(s->r_open) == std::string::npos && text.find(s->r_close) != std::string::npos
                   ? SS_THINK : SS_CONTENT;
    std::string content;
    split_push(&c, text.data(), text.size(), true, reasoning, content);
    text.swap(content);
    // the reasoning without the white space around it (thinking off: "\n\n" alone, then none)
    const size_t a = reasoning.find_first_not_of(" \t\r\n"), z = reasoning.find_last_not_of(" \t\r\n");
    reasoning = a == std::string::npos ? std::string() : reasoning.substr(a, z - a + 1);
}

//------------------------------------------------------------
//Func : json_quoted
//  in: t
// out: t as a JSON string (quoted, escaped)
//------------------------------------------------------------
std::string json_quoted(const std::string & t)
{
    std::string j;
    qml_json_escape(j, t.data(), t.size());
    return j;
}

//------------------------------------------------------------
//Func : message_json
//qml_engine_messages callback: one message appended, cut to max_chars characters
//  in: user — msg_page_t; m — message
// out: none
//------------------------------------------------------------
void message_json(void * user, const qml_message_t * m)
{
    static const char * const names[] = { "", "system", "user", "assistant", "tool", "user" };
    msg_page_t & p = *QML_PTR_CAST(msg_page_t *, user);
    std::string t = m->text;
    std::vector<std::pair<std::string, std::string>> calls;
    std::string reasoning;
    if (m->role == QML_TURN_ASSISTANT && p.srv)
    {
        calls = calls_of(p.srv, m->text, &t);
        stored_reasoning(p.srv, t, reasoning);
    }
    // the OpenAI form of the message beside the page's own members: content (a string, parts with the images' files, null
    // for an answer that only called tools), tool_call_id of a tool result (the calls of the assistant message before it)
    std::string content = "null", plain = t;
    if (p.srv && !(m->role == QML_TURN_ASSISTANT && t.empty() && !calls.empty()))
        content = content_json(p.srv, p.who, t, &plain);
    t = plain;
    std::string call_id;
    if (m->role == QML_TURN_ASSISTANT)
    {
        p.open_calls.clear();
        for (size_t i = 0; i < calls.size(); i++)
            p.open_calls.push_back("call_" + std::string(m->id) + "_" + std::to_string(i));
    }
    else if (m->role == QML_TURN_TOOL && !p.open_calls.empty())
    {
        call_id = p.open_calls.front();
        p.open_calls.erase(p.open_calls.begin());
    }
    else
        p.open_calls.clear();
    const size_t chars = utf8_len(t);
    const bool cut = p.max_chars && chars > p.max_chars;
    const std::string shown = cut ? t.substr(0, utf8_at(t, p.max_chars)) : t;
    p.b += p.n++ ? ",{\"id\":" : "{\"id\":";
    qml_json_escape(p.b, m->id, strlen(m->id));
    p.b += ",\"role\":\"" + std::string(m->role < 6 ? names[m->role] : "") + "\",\"text\":";
    qml_json_escape(p.b, shown.data(), shown.size());
    p.b += ",\"chars\":" + std::to_string(chars) + ",\"truncated\":" + (cut ? "true" : "false") +
           ",\"archived\":" + (m->archived ? "true" : "false") + ",\"turn\":" + std::to_string(m->turn) +
           (cut ? std::string() : ",\"content\":" + content) +    // a cut message: its whole content by GET .../messages/{mid}
           (reasoning.empty() ? std::string() : ",\"reasoning_content\":" + json_quoted(reasoning)) +
           (call_id.empty() ? std::string() : ",\"tool_call_id\":\"" + call_id + "\"") +
           (calls.empty() ? std::string() : ",\"tool_calls\":" + stored_calls_json(m->id, calls)) + "}";
}

//------------------------------------------------------------
//Type : msg_one_t — one message read (message_one)
//------------------------------------------------------------
struct msg_one_t
{
    std::string id, text;
    uint8_t     role;
};

//------------------------------------------------------------
//Func : message_one
//qml_engine_message_get callback
//  in: user — msg_one_t; m — message
// out: none
//------------------------------------------------------------
void message_one(void * user, const qml_message_t * m)
{
    msg_one_t & o = *QML_PTR_CAST(msg_one_t *, user);
    o.id = m->id;
    o.text = m->text;
    o.role = m->role;
}

//------------------------------------------------------------
//Func : handle_session_messages
//GET QML_API_SESSION{id}/messages?limit=&before=&after=&max_chars=: one page of the conversation, oldest first, with
//the cursors of the pages around it; GET QML_API_SESSION{id}/messages/{mid}?offset=&limit=: one message in parts
//(characters). Long conversations without export
//  in: s; req; who; id — the session (authorized by the caller's checks); mid — "" for a page
// out: none
//------------------------------------------------------------
void handle_session_messages(qml_server * s, evhttp_request * req, const qml_principal_t & who, const qml_identity_t & id,
                             const std::string & mid)
{
    if (!mid.empty())
    {
        msg_one_t o;
        o.role = 0;
        const qml_status_t r = qml_engine_message_get(s->e, &who, &id, mid.c_str(), message_one, &o);
        if (r != QML_OK)
            return send_status(req, r);
        static const char * const names[] = { "", "system", "user", "assistant", "tool", "user" };
        std::vector<std::pair<std::string, std::string>> calls;
        std::string reasoning;
        if (o.role == QML_TURN_ASSISTANT)
        {
            std::string content;
            calls = calls_of(s, o.text, &content);
            o.text = content;
            stored_reasoning(s, o.text, reasoning);
        }
        std::string plain;
        const std::string content = o.role == QML_TURN_ASSISTANT && o.text.empty() && !calls.empty() ? std::string("null")
                                                                                                     : content_json(s, who, o.text, &plain);
        if (content != "null")
            o.text = plain;
        const size_t chars = utf8_len(o.text);
        const size_t off = std::min<size_t>(query_u64(req, "offset", 0), chars);
        const size_t lim = QML_CAST(size_t, std::min<uint64_t>(std::max<uint64_t>(query_u64(req, "limit", 16000), 1), 1u << 20));
        const size_t a = utf8_at(o.text, off), b = utf8_at(o.text, off + lim);
        std::string j = "{\"id\":";
        qml_json_escape(j, o.id.data(), o.id.size());
        j += ",\"role\":\"" + std::string(o.role < 6 ? names[o.role] : "") + "\",\"text\":";
        qml_json_escape(j, o.text.data() + a, b - a);
        j += ",\"offset\":" + std::to_string(off) + ",\"next_offset\":" + (off + lim < chars ? std::to_string(off + lim) : "null") +
             ",\"chars\":" + std::to_string(chars) + (off == 0 && off + lim >= chars ? ",\"content\":" + content : std::string()) +
             (off == 0 && !reasoning.empty() ? ",\"reasoning_content\":" + json_quoted(reasoning) : std::string()) +
             (calls.empty() ? std::string() : ",\"tool_calls\":" + stored_calls_json(o.id, calls)) + "}";
        return send_json(req, 200, j);
    }
    const std::string before = query_text(req, "before"), after = query_text(req, "after");
    if (!before.empty() && !after.empty())
        return send_error(req, 400, "before or after, not both", "invalid_request_error");
    const uint64_t limit = query_u64(req, "limit", 50);
    if (limit < 1 || limit > 500)
        return send_error(req, 400, "limit: 1..500", "invalid_request_error");
    msg_page_t p;
    p.max_chars = query_u64(req, "max_chars", 4000);
    p.n = 0;
    p.srv = s;
    p.who = who;
    p.b = "{\"messages\":[";
    qml_message_page_t pg;
    const qml_status_t r = qml_engine_messages(s->e, &who, &id, before.c_str(), after.c_str(), QML_CAST(uint32_t, limit), message_json, &p, &pg);
    if (r != QML_OK)
        return send_status(req, r);
    p.b += "],\"older\":";
    if (pg.older[0])
        qml_json_escape(p.b, pg.older, strlen(pg.older));
    else
        p.b += "null";
    p.b += ",\"newer\":";
    if (pg.newer[0])
        qml_json_escape(p.b, pg.newer, strlen(pg.newer));
    else
        p.b += "null";
    send_json(req, 200, p.b + ",\"total\":{\"turns\":" + std::to_string(pg.last_turn) + "}}");
}

//------------------------------------------------------------
//Func : client_left
//an import or a fork that is done: when its client closed the connection meanwhile nobody learns the new session's id, and
//a second try makes another one, so the session is deleted (the control plane's delete) and the request ends
//  in: s; req; who — principal; id — the new session
// out: true = the client is gone and req is answered
//------------------------------------------------------------
bool client_left(qml_server * s, evhttp_request * req, const qml_principal_t & who, const qml_identity_t & id)
{
    bool left = false;
    const auto look = [&] {
        evhttp_connection * conn = evhttp_request_get_connection(req);
        if (!conn)
        {
            left = true;
            return;
        }
        // libevent does not read a connection whose request is being handled, so its end is not reported: look at the socket
        char b;
        const ssize_t k = recv(bufferevent_getfd(evhttp_connection_get_bufferevent(conn)), &b, 1, MSG_PEEK | MSG_DONTWAIT);
        left = k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
    };
    if (t_io)
        io_run(t_io, look);
    else
        look();
    if (!left)
        return false;
    qml_control_cmd_t c;
    memset(&c, 0, sizeof c);
    c.cmd_type = QML_CMD_DELETE;
    c.target_node = qml_engine_store(s->e)->params.node_id;
    c.target_pid = getpid();
    c.issuer = who;
    c.target = id;
    int64_t cmd = 0;
    const qml_status_t r = qml_control_submit(qml_engine_store(s->e), &c, &cmd);
    qml_log(r == QML_OK ? QML_LOG_INFO : QML_LOG_WARN, "server", "session %s: the client left before its import or fork ended; %s", id.session_id,
            r == QML_OK ? "its delete is submitted" : qml_last_error_detail());
    send_error(req, 499, "client closed request", "invalid_request_error");
    return true;
}

//------------------------------------------------------------
//Func : handle_import
//POST /v1/qml/import: a qml-turns-1 document (as GET /v1/qml/sessions/<id>/export gives) becomes a
//new session of the principal; 201 with its id
//  in: s — server; req — request; who — principal
// out: none
//------------------------------------------------------------
void handle_import(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    const qml_json_t * fmt = j.get("format");
    const qml_json_t * arr = j.get("turns");
    if (!fmt || fmt->kind != qml_json_t::STR || fmt->str != "qml-turns-1" || !arr || arr->kind != qml_json_t::ARR)
        return send_error(req, 400, "a qml-turns-1 document is required", "invalid_request_error");
    std::vector<qml_turn_text_t> turns;
    for (const qml_json_t & t : arr->arr)
    {
        const qml_json_t * ro = t.get("role");
        const qml_json_t * tx = t.get("text");
        const qml_json_t * ar = t.get("archived");
        uint8_t role = 0;
        if (ro && ro->kind == qml_json_t::STR)
            role = ro->str == "system" ? QML_TURN_SYSTEM : ro->str == "user" ? QML_TURN_USER
                 : ro->str == "assistant" ? QML_TURN_ASSISTANT : ro->str == "tool" ? QML_TURN_TOOL : 0;
        if (!role || !tx || tx->kind != qml_json_t::STR)
            return send_error(req, 400, "turns: role and text required", "invalid_request_error");
        turns.push_back({ role, QML_CAST(uint8_t, ar && ar->kind == qml_json_t::BOOL && ar->b), tx->str.c_str() });
    }
    qml_identity_t dest, out;
    memset(&dest, 0, sizeof dest);
    snprintf(dest.tenant_id, sizeof dest.tenant_id, "%s", who.tenant_id);
    snprintf(dest.user_id, sizeof dest.user_id, "%s", who.user_id);
    snprintf(dest.agent_id, sizeof dest.agent_id, "%s", who.agent_id);
    // the questions and answers join the conversation memory (RIG) as finished turns do: the archived ones are reached
    // only through it. "rig": false leaves them out (earlier that was the default)
    const qml_json_t * rg = j.get("rig");
    const bool rig = !(rg && rg->kind == qml_json_t::BOOL && !rg->b);
    size_t indexed = 0;
    qml_status_t r = qml_engine_import_turns_ex(s->e, &who, &dest, turns.data(), turns.size(), rig ? QML_IMPORT_RIG : 0, &out, &indexed);
    if (r != QML_OK)
        return send_status(req, r);
    if (client_left(s, req, who, out))
        return;
    evhttp_add_header(evhttp_request_get_output_headers(req), "X-QML-Session", out.session_id);
    std::string b = "{\"session_id\":";
    qml_json_escape(b, out.session_id, strlen(out.session_id));
    send_json(req, 201, b + ",\"turns\":" + std::to_string(turns.size()) + (rig ? ",\"indexed\":" + std::to_string(indexed) : "") + "}");
}

//------------------------------------------------------------
//Func : diag_turns
//messages of a tokenize / apply-template request as turns (text parts of a content array joined; tool calls left out)
//  in: j — body; texts (out) — owns the texts; turns (out)
// out: "" or the reason the messages are refused
//------------------------------------------------------------
std::string diag_turns(const qml_json_t & j, std::vector<std::string> & texts, std::vector<qml_turn_text_t> & turns)
{
    const qml_json_t * ms = j.get("messages");
    if (!ms || ms->kind != qml_json_t::ARR || ms->arr.empty())
        return "messages: a non-empty array";
    texts.resize(ms->arr.size());
    for (size_t i = 0; i < ms->arr.size(); i++)
    {
        const qml_json_t & m = ms->arr[i];
        const qml_json_t * ro = m.get("role");
        uint8_t role = 0;
        if (ro && ro->kind == qml_json_t::STR)
            role = ro->str == "system" || ro->str == "developer" ? QML_TURN_SYSTEM : ro->str == "user" ? QML_TURN_USER
                 : ro->str == "assistant" ? QML_TURN_ASSISTANT : ro->str == "tool" ? QML_TURN_TOOL : 0;
        if (!role || (role == QML_TURN_SYSTEM && i > 0))
            return "messages[" + std::to_string(i) + "]: role system (first only), user, assistant or tool";
        if (!content_text(m, texts[i], nullptr) && !(role == QML_TURN_ASSISTANT && m.get("tool_calls")))
            return "messages[" + std::to_string(i) + "]: content text";
        turns.push_back({ role, 0, nullptr });
    }
    for (size_t i = 0; i < turns.size(); i++)
        turns[i].text = texts[i].c_str();
    return "";
}

//------------------------------------------------------------
//Func : handle_tokenize
//POST /tokenize (llama.cpp, vLLM): {"content" | "prompt": text, "add_special", "with_pieces"} or {"messages", 
//"add_generation_prompt", "chat_template_kwargs"} -> {"tokens", "count", "max_model_len"}; with_pieces: tokens as
//{"id", "piece"}. Nothing is computed or stored
//  in: s; req; who
// out: none
//------------------------------------------------------------
void handle_tokenize(qml_server * s, evhttp_request * req, const qml_principal_t &)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    auto flag = [&](const char * k, bool def) {
        const qml_json_t * v = j.get(k);
        return v && v->kind == qml_json_t::BOOL ? v->b : def;
    };
    int32_t * ids = nullptr;
    size_t nt = 0;
    qml_status_t r;
    std::string tail;                                  // thinking off: the empty reasoning block after the prompt
    if (j.get("messages"))
    {
        std::vector<std::string> texts;
        std::vector<qml_turn_text_t> turns;
        const std::string why = diag_turns(j, texts, turns);
        if (!why.empty())
            return send_error(req, 400, why, "invalid_request_error");
        const bool gen = flag("add_generation_prompt", true);
        r = qml_engine_apply_template(s->e, turns.data(), turns.size(), gen ? 1 : 0, &ids, &nt);
        const qml_json_t * ctk = j.get("chat_template_kwargs");
        const qml_json_t * et = ctk && ctk->kind == qml_json_t::OBJ ? ctk->get("enable_thinking") : nullptr;
        if (r == QML_OK && gen && et && et->kind == qml_json_t::BOOL && !et->b && *qml_engine_think_off(s->e))
        {
            int32_t * extra = nullptr;
            size_t ne = 0;
            const char * t = qml_engine_think_off(s->e);
            if (qml_engine_tokenize(s->e, t, strlen(t), 0, &extra, &ne) == QML_OK)
            {
                int32_t * all = QML_PTR_CAST(int32_t *, realloc(ids, sizeof(int32_t) * (nt + ne + 1)));
                if (all)
                {
                    memcpy(all + nt, extra, sizeof(int32_t) * ne);
                    ids = all;
                    nt += ne;
                }
            }
            free(extra);
        }
    }
    else
    {
        const qml_json_t * t = j.get("content") ? j.get("content") : j.get("prompt");
        if (!t || t->kind != qml_json_t::STR)
            return send_error(req, 400, "content (llama.cpp) / prompt (vLLM): a string, or messages", "invalid_request_error");
        // llama.cpp's default: no BOS; vLLM's add_special_tokens: true
        const bool add = j.get("add_special") ? flag("add_special", false) : flag("add_special_tokens", j.get("prompt") != nullptr);
        r = qml_engine_tokenize(s->e, t->str.data(), t->str.size(), add ? 1 : 0, &ids, &nt);
    }
    if (r != QML_OK)
        return send_status(req, r);
    const bool pieces = flag("with_pieces", false);
    std::string b = "{\"tokens\":[";
    for (size_t i = 0; i < nt; i++)
    {
        b += i ? "," : "";
        if (!pieces)
        {
            b += std::to_string(ids[i]);
            continue;
        }
        char * t = nullptr;
        b += "{\"id\":" + std::to_string(ids[i]) + ",\"piece\":";
        if (qml_engine_token_text(s->e, &ids[i], 1, 1, &t) == QML_OK && t)
            qml_json_escape(b, t, strlen(t));
        else
            b += "\"\"";
        free(t);
        b += "}";
    }
    free(ids);
    send_json(req, 200, b + "],\"count\":" + std::to_string(nt) + ",\"max_model_len\":" + std::to_string(qml_engine_max_ctx(s->e)) + "}");
}

//------------------------------------------------------------
//Func : handle_detokenize
//POST /detokenize (llama.cpp, vLLM): {"tokens": [ids]} -> {"content", "prompt"} (control tokens as their text)
//  in: s; req; who
// out: none
//------------------------------------------------------------
void handle_detokenize(qml_server * s, evhttp_request * req, const qml_principal_t &)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    const qml_json_t * t = j.get("tokens");
    if (!t || t->kind != qml_json_t::ARR)
        return send_error(req, 400, "tokens: an array of token ids", "invalid_request_error");
    const int64_t nv = QML_CAST(int64_t, qml_engine_model(s->e)->vocab.n_vocab);
    std::vector<int32_t> ids;
    for (const auto & x : t->arr)
    {
        int64_t id = 0;
        if (!qml_json_int(&x, 0, nv - 1, &id))
            return send_error(req, 400, "tokens: ids 0.." + std::to_string(nv - 1), "invalid_request_error");
        ids.push_back(QML_CAST(int32_t, id));
    }
    char * text = nullptr;
    const qml_status_t r = qml_engine_token_text(s->e, ids.data(), ids.size(), 1, &text);
    if (r != QML_OK)
        return send_status(req, r);
    std::string b = "{\"content\":";
    qml_json_escape(b, text ? text : "", text ? strlen(text) : 0);
    b += ",\"prompt\":";
    qml_json_escape(b, text ? text : "", text ? strlen(text) : 0);
    free(text);
    send_json(req, 200, b + "}");
}

//------------------------------------------------------------
//Func : handle_apply_template
//POST /apply-template (llama.cpp) and QML_API_APPLY_TEMPLATE: {"messages", "add_generation_prompt", "chat_template_kwargs"} ->
//{"prompt", "tokens"}: the text the model gets for these messages (control tokens as their text), and how many tokens
//  in: s; req; who
// out: none
//------------------------------------------------------------
void handle_apply_template(qml_server * s, evhttp_request * req, const qml_principal_t & who)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    std::vector<std::string> texts;
    std::vector<qml_turn_text_t> turns;
    const std::string why = diag_turns(j, texts, turns);
    if (!why.empty())
        return send_error(req, 400, why, "invalid_request_error");
    const qml_json_t * gj = j.get("add_generation_prompt");
    const bool gen = !gj || gj->kind != qml_json_t::BOOL || gj->b;
    int32_t * ids = nullptr;
    size_t nt = 0;
    qml_status_t r = qml_engine_apply_template(s->e, turns.data(), turns.size(), gen ? 1 : 0, &ids, &nt);
    if (r != QML_OK)
        return send_status(req, r);
    char * text = nullptr;
    r = qml_engine_token_text(s->e, ids, nt, 1, &text);
    free(ids);
    if (r != QML_OK)
        return send_status(req, r);
    std::string prompt = text ? text : "";
    free(text);
    const qml_json_t * ctk = j.get("chat_template_kwargs");
    const qml_json_t * et = ctk && ctk->kind == qml_json_t::OBJ ? ctk->get("enable_thinking") : nullptr;
    if (gen && et && et->kind == qml_json_t::BOOL && !et->b)
        prompt += qml_engine_think_off(s->e);         // the empty reasoning block a request with thinking off gets
    (void) who;
    std::string b = "{\"prompt\":";
    qml_json_escape(b, prompt.data(), prompt.size());
    send_json(req, 200, b + ",\"tokens\":" + std::to_string(nt) + "}");
}
