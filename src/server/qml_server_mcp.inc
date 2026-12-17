// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_mcp.inc — remote MCP servers in OpenAI's form, included by qml_server.cpp.
// Two ways, one object: OpenAI's MCP tool {"type": "mcp", "server_label", "server_url", "server_description",
// "allowed_tools", "require_approval", "headers", "authorization"}.
//   - admin connections: a tenant administrator keeps such objects (plus "access") in the tenant's document "mcp"
//     (QML_API_MCP_CONNECTIONS); the bearer key sealed by the store's KEK; one MCP client per tenant, made again when
//     the document changes. Shown to the users of "access" when a request names no server_tools (as the policy's list)
//   - request MCP: the same object in a chat request's tools[]; a client for that request only, the key in memory only;
//     allowed by the tenant policy's "request_mcp": "allow" (one local user: always), https and public addresses only
//     unless the host is in "request_mcp_hosts" (one local user: any)

//------------------------------------------------------------
//Func : mcp_label_ok
//  in: l — server_label
// out: true for 1 .. 32 characters of [A-Za-z0-9_-] without "__" (the exposed name is label__tool)
//------------------------------------------------------------
bool mcp_label_ok(const std::string & l)
{
    return !l.empty() && l.size() <= 32 && l.find("__") == std::string::npos &&
           l.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos;
}

//------------------------------------------------------------
//Func : mcp_names_of
//  in: v — a string or an array of strings, or an object {"tool_names": [...]} (OpenAI); out (out)
// out: false when v has another form
//------------------------------------------------------------
bool mcp_names_of(const qml_json_t * v, std::vector<std::string> * out)
{
    out->clear();
    if (v && v->kind == qml_json_t::OBJ)
        v = v->get("tool_names");
    if (!v || v->kind != qml_json_t::ARR)
        return false;
    for (const auto & x : v->arr)
    {
        if (x.kind != qml_json_t::STR || x.str.empty())
            return false;
        out->push_back(x.str);
    }
    return true;
}

//------------------------------------------------------------
//Func : mcp_conn_parse
//one OpenAI MCP tool object (and "access" for an admin connection); members left out keep their value in c
//  in: o — object; admin — an admin connection (else a request's); c (in/out); err (out)
// out: false with err when a member is wrong
//------------------------------------------------------------
bool mcp_conn_parse(const qml_json_t & o, bool admin, mcp_conn_t * c, std::string * err)
{
    if (o.kind != qml_json_t::OBJ)
        return *err = "an MCP server: a JSON object", false;
    for (const auto & kv : o.obj)
    {
        const std::string & k = kv.first;
        const qml_json_t & v = kv.second;
        if (k == "type")
        {
            if (v.kind != qml_json_t::STR || v.str != "mcp")
                return *err = "type: \"mcp\"", false;
        }
        else if (k == "server_label")
        {
            if (v.kind != qml_json_t::STR || !mcp_label_ok(v.str))
                return *err = "server_label: 1 .. 32 characters of [A-Za-z0-9_-], no \"__\"", false;
            c->label = v.str;
        }
        else if (k == "server_url")
        {
            if (v.kind != qml_json_t::STR || (v.str.compare(0, 7, "http://") != 0 && v.str.compare(0, 8, "https://") != 0) ||
                v.str.find_first_of(" \r\n") != std::string::npos)
                return *err = "server_url: an http:// or https:// address", false;
            c->url = v.str;
        }
        else if (k == "server_description")
        {
            if (v.kind != qml_json_t::STR || v.str.size() > 1024)
                return *err = "server_description: text up to 1024 bytes", false;
            c->description = v.str;
        }
        else if (k == "allowed_tools")
        {
            if (v.kind == qml_json_t::NUL)
                c->allowed.clear();
            else if (!mcp_names_of(&v, &c->allowed))
                return *err = "allowed_tools: an array of tool names or {\"tool_names\": [...]}", false;
        }
        else if (k == "require_approval")
        {
            std::vector<std::string> nm;
            const bool str_ok = v.kind == qml_json_t::STR && (v.str == "always" || v.str == "never");
            const qml_json_t * nv = v.kind == qml_json_t::OBJ ? v.get("never") : nullptr;
            const qml_json_t * av = v.kind == qml_json_t::OBJ ? v.get("always") : nullptr;
            if (!str_ok && !(nv && mcp_names_of(nv, &nm)) && !(av && mcp_names_of(av, &nm)))
                return *err = "require_approval: \"always\", \"never\" or {\"never\" | \"always\": {\"tool_names\": [...]}}", false;
            c->approval = v;
        }
        else if (k == "headers")
        {
            if (v.kind != qml_json_t::OBJ)
                return *err = "headers: an object of strings", false;
            c->headers.clear();
            for (const auto & h : v.obj)
            {
                if (h.second.kind != qml_json_t::STR || h.first.empty() ||
                    h.first.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != std::string::npos ||
                    h.second.str.find_first_of("\r\n") != std::string::npos)
                    return *err = "headers: names of [A-Za-z0-9-_], values without line breaks", false;
                std::string lower = h.first;
                for (char & ch : lower)
                    ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
                if (lower == "authorization")
                    return *err = "headers: the key goes in \"authorization\"", false;
                c->headers.emplace_back(h.first, h.second.str);
            }
        }
        else if (k == "authorization")
        {
            if (v.kind == qml_json_t::NUL)
                c->auth.clear();
            else if (v.kind != qml_json_t::STR || v.str.empty() || v.str.size() > 4096 || v.str.find_first_of("\r\n") != std::string::npos)
                return *err = "authorization: the bearer token, one line", false;
            else
                c->auth = v.str;
            c->auth_given = true;
        }
        else if (k == "access" && admin)
        {
            c->access.clear();
            if (v.kind == qml_json_t::STR && v.str == "tenant")
                c->access_all = true;
            else if (mcp_names_of(&v, &c->access) && !c->access.empty())
                c->access_all = false;
            else
                return *err = "access: \"tenant\" or an array of user ids", false;
        }
        else if (k == "connector_id")
            return *err = "connector_id: no connectors here (server_url only)", false;
    }
    if (c->label.empty() || c->url.empty())
        return *err = "server_label and server_url are needed", false;
    return true;
}

//------------------------------------------------------------
//Func : mcp_conn_json
//  in: c — connection; sealed — for the store (the sealed key), else for callers (the key never: "authorization": "set")
// out: object text
//------------------------------------------------------------
std::string mcp_conn_json(const mcp_conn_t & c, bool sealed)
{
    std::string o = "{\"type\":\"mcp\",\"server_label\":";
    qml_json_escape(o, c.label.data(), c.label.size());
    o += ",\"server_url\":";
    qml_json_escape(o, c.url.data(), c.url.size());
    o += ",\"server_description\":";
    qml_json_escape(o, c.description.data(), c.description.size());
    o += ",\"allowed_tools\":";
    if (c.allowed.empty())
        o += "null";
    else
    {
        o += "[";
        for (size_t i = 0; i < c.allowed.size(); i++)
        {
            o += i ? "," : "";
            qml_json_escape(o, c.allowed[i].data(), c.allowed[i].size());
        }
        o += "]";
    }
    o += ",\"require_approval\":" + (c.approval.kind == qml_json_t::NUL ? std::string("\"never\"") : qml_json_dump(c.approval));
    o += ",\"headers\":{";
    for (size_t i = 0; i < c.headers.size(); i++)
    {
        o += i ? "," : "";
        qml_json_escape(o, c.headers[i].first.data(), c.headers[i].first.size());
        o += ":";
        qml_json_escape(o, c.headers[i].second.data(), c.headers[i].second.size());
    }
    o += "},\"authorization\":";
    if (sealed && !c.sealed.empty())
        qml_json_escape(o, c.sealed.data(), c.sealed.size());
    else
        o += c.sealed.empty() ? "null" : "\"set\"";
    o += ",\"access\":";
    if (c.access_all)
        o += "\"tenant\"";
    else
    {
        o += "[";
        for (size_t i = 0; i < c.access.size(); i++)
        {
            o += i ? "," : "";
            qml_json_escape(o, c.access[i].data(), c.access[i].size());
        }
        o += "]";
    }
    return o + "}";
}

//------------------------------------------------------------
//Func : mcp_needs_approval
//OpenAI's require_approval for one tool: "always" (OpenAI's default for a request), "never" (an admin connection's
//default), {"never": {"tool_names": [...]}} (those not, the others yes), {"always": {"tool_names": [...]}} (those yes)
//  in: c — connection; tool — the server's tool name; admin — an admin connection
// out: true when a person must approve its calls
//------------------------------------------------------------
bool mcp_needs_approval(const mcp_conn_t & c, const std::string & tool, bool admin)
{
    const qml_json_t & a = c.approval;
    if (a.kind == qml_json_t::NUL)
        return !admin;
    if (a.kind == qml_json_t::STR)
        return a.str == "always";
    std::vector<std::string> nm;
    if (mcp_names_of(a.get("never"), &nm))
        return std::find(nm.begin(), nm.end(), tool) == nm.end();
    if (mcp_names_of(a.get("always"), &nm))
        return std::find(nm.begin(), nm.end(), tool) != nm.end();
    return true;
}

//------------------------------------------------------------
//Func : mcp_cfg_of
//  in: c — connection; key — its bearer key in clear ("" = none)
// out: the MCP client's server entry (kind mcp-http)
//------------------------------------------------------------
qml_mcp_server_cfg_t mcp_cfg_of(const mcp_conn_t & c, const std::string & key)
{
    qml_mcp_server_cfg_t cfg;
    cfg.name = c.label;
    cfg.kind = "mcp-http";
    cfg.url = c.url;
    cfg.timeout_ms = 60000;
    cfg.headers = c.headers;
    if (!key.empty())
        cfg.headers.emplace_back("Authorization", "Bearer " + key);
    return cfg;
}

//------------------------------------------------------------
//Func : mcp_client_of
//  in: cfg — servers
// out: an MCP client that closes when its last user lets it go (a call in flight keeps an old one)
//------------------------------------------------------------
std::shared_ptr<qml_mcp_t> mcp_client_of(const std::vector<qml_mcp_server_cfg_t> & cfg)
{
    qml_mcp_t * m = nullptr;
    qml_mcp_open(cfg, &m);
    return std::shared_ptr<qml_mcp_t>(m, qml_mcp_close);
}

//------------------------------------------------------------
//Func : mcp_purpose
//  in: tenant, label
// out: the store seal's purpose for the connection's key
//------------------------------------------------------------
std::string mcp_purpose(const std::string & tenant, const std::string & label)
{
    return "mcp/" + tenant + "/" + label;
}

//------------------------------------------------------------
//Func : mcp_tenant_of
//a tenant's admin connections (document "mcp"), read again after k_policy_ttl_s; the MCP client made again only when
//the document's text changed
//  in: s — server; tenant
// out: the connections and their client (never NULL; empty when the tenant has none or the store keeps no documents)
//------------------------------------------------------------
std::shared_ptr<const mcp_tenant_t> mcp_tenant_of(qml_server * s, const std::string & tenant)
{
    const int64_t now = now_s();
    std::shared_ptr<const mcp_tenant_t> old;
    {
        std::lock_guard<std::mutex> g(s->mc_mu);
        auto it = s->mcp_tenants.find(tenant);
        if (it != s->mcp_tenants.end())
        {
            if (now - it->second->read_s < k_policy_ttl_s)
                return it->second;
            old = it->second;
        }
    }
    qml_store_t * st = qml_engine_store(s->e);
    char * doc = nullptr;
    std::string text;
    if (st->ops->tenant_doc_get && st->ops->tenant_doc_get(st, tenant.c_str(), "mcp", &doc) == QML_OK && doc)
        text = doc;
    free(doc);
    auto x = std::make_shared<mcp_tenant_t>();
    x->read_s = now;
    x->text = text;
    if (old && old->text == text)
    {
        x->conns = old->conns, x->client = old->client;     // unchanged: the same client
    }
    else if (!text.empty())
    {
        qml_json_t j;
        std::string err;
        const qml_json_t * cs = qml_json_parse(text.data(), text.size(), &j, &err) ? j.get("connections") : nullptr;
        std::vector<qml_mcp_server_cfg_t> cfg;
        for (size_t i = 0; cs && cs->kind == qml_json_t::ARR && i < cs->arr.size(); i++)
        {
            mcp_conn_t c;
            qml_json_t o = cs->arr[i];
            std::string sealed;
            for (auto & kv : o.obj)
                if (kv.first == "authorization" && kv.second.kind == qml_json_t::STR)
                    sealed = kv.second.str, kv.second = qml_json_t();
            if (!mcp_conn_parse(o, true, &c, &err))
            {
                qml_log(QML_LOG_WARN, "server", "mcp connection %zu of %s: %s (left out)", i, tenant.c_str(), err.c_str());
                continue;
            }
            c.sealed = sealed;
            std::string key;
            if (!sealed.empty())
            {
                char * plain = nullptr;
                if (!st->ops->unseal || st->ops->unseal(st, mcp_purpose(tenant, c.label).c_str(), sealed.c_str(), &plain) != QML_OK)
                {
                    qml_log(QML_LOG_WARN, "server", "mcp connection %s of %s: its key does not open (%s): left out", c.label.c_str(),
                            tenant.c_str(), qml_last_error_detail());
                    free(plain);
                    continue;
                }
                key = plain;
                OPENSSL_cleanse(plain, key.size());
                free(plain);
            }
            cfg.push_back(mcp_cfg_of(c, key));
            OPENSSL_cleanse(&key[0], key.size());
            x->conns.push_back(c);
        }
        if (!cfg.empty())
            x->client = mcp_client_of(cfg);
    }
    std::lock_guard<std::mutex> g(s->mc_mu);
    if (s->mcp_tenants.size() > 4096)
        s->mcp_tenants.clear();
    s->mcp_tenants[tenant] = x;
    return x;
}

//------------------------------------------------------------
//Func : mcp_may_use
//  in: c — admin connection; user — the caller's user id
// out: true when its "access" holds the user
//------------------------------------------------------------
bool mcp_may_use(const mcp_conn_t & c, const std::string & user)
{
    return c.access_all || std::find(c.access.begin(), c.access.end(), user) != c.access.end();
}

//------------------------------------------------------------
//Func : mcp_conn_of
//  in: t — a tenant's connections; provider — a tool's provider (server_label)
// out: the connection, NULL when none has it
//------------------------------------------------------------
const mcp_conn_t * mcp_conn_of(const mcp_tenant_t & t, const std::string & provider)
{
    for (const mcp_conn_t & c : t.conns)
        if (c.label == provider)
            return &c;
    return nullptr;
}

//------------------------------------------------------------
//Func : mcp_tool_kept
//  in: c — connection; tool — the server's tool name
// out: true when allowed_tools leaves it in (no list: every tool)
//------------------------------------------------------------
bool mcp_tool_kept(const mcp_conn_t & c, const std::string & tool)
{
    return c.allowed.empty() || std::find(c.allowed.begin(), c.allowed.end(), tool) != c.allowed.end();
}

//------------------------------------------------------------
//Func : mcp_label_taken
//  in: s — server; label
// out: true when a tool server of --mcp-config, an image tool of the server or the engine's own tools use the name
//------------------------------------------------------------
bool mcp_label_taken(qml_server * s, const std::string & label)
{
    if (label == "qml" || std::find(s->mcp_names.begin(), s->mcp_names.end(), label) != s->mcp_names.end())
        return true;
    for (const qml_mcp_tool_t & t : qml_mcp_catalog(s->mcp))
        if (t.provider == label)
            return true;
    return false;
}

//------------------------------------------------------------
//Func : mcp_host_public
//the request MCP's address rule: every address the host resolves to is public (not private,
//loopback, link-local, unique-local, multicast or unspecified)
//  in: url — server_url; err (out)
// out: true when public
//------------------------------------------------------------
bool mcp_host_public(const std::string & url, std::string * err)
{
    const size_t a = url.find("://") + 3;
    size_t b = url.find_first_of("/?#", a);
    std::string hp = url.substr(a, b == std::string::npos ? std::string::npos : b - a);
    if (hp.find('@') != std::string::npos)
        return *err = "server_url: no user part", false;
    std::string host = hp;
    if (!host.empty() && host[0] == '[')
        host = host.substr(1, host.find(']') == std::string::npos ? std::string::npos : host.find(']') - 1);
    else if (host.find(':') != std::string::npos)
        host = host.substr(0, host.find(':'));
    addrinfo hints{}, * res = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    if (host.empty() || getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res)
        return *err = "server_url: the host does not resolve", false;
    bool ok = true;
    for (addrinfo * p = res; p && ok; p = p->ai_next)
    {
        if (p->ai_family == AF_INET)
        {
            sockaddr_in a4;
            memcpy(&a4, p->ai_addr, sizeof a4);
            const uint32_t v = ntohl(a4.sin_addr.s_addr);
            const uint8_t o1 = QML_CAST(uint8_t, v >> 24), o2 = QML_CAST(uint8_t, v >> 16);
            ok = !(o1 == 0 || o1 == 10 || o1 == 127 || (o1 == 169 && o2 == 254) || (o1 == 172 && (o2 & 0xF0) == 16) ||
                   (o1 == 192 && o2 == 168) || (o1 == 100 && (o2 & 0xC0) == 64) || o1 >= 224);
        }
        else if (p->ai_family == AF_INET6)
        {
            sockaddr_in6 a6;
            memcpy(&a6, p->ai_addr, sizeof a6);
            const uint8_t * x = a6.sin6_addr.s6_addr;
            static const uint8_t k_zero[16] = {};
            const bool mapped = memcmp(x, k_zero, 10) == 0 && x[10] == 0xFF && x[11] == 0xFF;
            ok = !(memcmp(x, k_zero, 15) == 0 || (x[0] & 0xFE) == 0xFC || (x[0] == 0xFE && (x[1] & 0xC0) == 0x80) || x[0] == 0xFF || mapped);
        }
        else
            ok = false;
    }
    freeaddrinfo(res);
    return ok ? true : (*err = "server_url: the host resolves to a private or local address (request_mcp_hosts names such hosts)", false);
}

//------------------------------------------------------------
//Func : mcp_request_servers
//the MCP servers of a request's tools[] (OpenAI {"type": "mcp", ...}): taken out of tools[] (the template sees only
//functions), checked against the tenant's policy and the address rule, and listed by a client of this request
//  in: s — server; j (in/out) — request body; who — caller; gate — the tenant's policy (NULL = none); conns (out);
//      client (out) — NULL when the request brings none; err (out); code (out) — HTTP status of a refusal
// out: false with err / code when the request is refused
//------------------------------------------------------------
bool mcp_request_servers(qml_server * s, qml_json_t & j, const qml_principal_t & who, const std::shared_ptr<const qml_tool_policy_t> & gate,
                         std::vector<mcp_conn_t> * conns, std::shared_ptr<qml_mcp_t> * client, std::string * err, int * code)
{
    (void) who;
    conns->clear();
    client->reset();
    qml_json_t * tl = nullptr;
    for (auto & kv : j.obj)
        if (kv.first == "tools")
            tl = &kv.second;
    if (!tl || tl->kind != qml_json_t::ARR)
        return true;
    std::vector<qml_json_t> keep;
    for (const auto & t : tl->arr)
    {
        const qml_json_t * ty = t.get("type");
        if (!ty || ty->kind != qml_json_t::STR || ty->str != "mcp")
        {
            keep.push_back(t);
            continue;
        }
        mcp_conn_t c;
        if (!mcp_conn_parse(t, false, &c, err))
            return *code = 400, *err = "tools[] mcp: " + *err, false;
        for (const mcp_conn_t & o : *conns)
            if (o.label == c.label)
                return *code = 400, *err = "tools[] mcp: server_label " + c.label + " twice", false;
        if (mcp_label_taken(s, c.label))
            return *code = 400, *err = "tools[] mcp: server_label " + c.label + " is a tool server of this server", false;
        conns->push_back(c);
    }
    if (conns->empty())
        return true;
    const bool local = s->tools_local;                       // one local user: the host's own user
    if (!local && !(gate && gate->request_mcp))
        return *code = 403, *err = "tools[] mcp: the tenant's tool policy does not allow MCP servers in requests (request_mcp)", false;
    if (conns->size() > 4)
        return *code = 400, *err = "tools[] mcp: at most 4 servers in a request", false;
    std::vector<qml_mcp_server_cfg_t> cfg;
    for (mcp_conn_t & c : *conns)
    {
        std::string host = c.url.substr(c.url.find("://") + 3);
        host = host.substr(0, host.find_first_of("/?#"));
        if (!host.empty() && host[0] == '[')
            host = host.substr(1, host.find(']') - 1);
        else if (host.find(':') != std::string::npos)
            host = host.substr(0, host.find(':'));
        const bool named = gate && std::find(gate->request_mcp_hosts.begin(), gate->request_mcp_hosts.end(), host) != gate->request_mcp_hosts.end();
        if (!local && !named)
        {
            if (c.url.compare(0, 8, "https://") != 0)
                return *code = 400, *err = "tools[] mcp: server_url must be https:// (request_mcp_hosts names other hosts)", false;
            if (!mcp_host_public(c.url, err))
                return *code = 403, *err = "tools[] mcp: " + *err, false;
        }
        cfg.push_back(mcp_cfg_of(c, c.auth));
        OPENSSL_cleanse(&c.auth[0], c.auth.size());         // the key only in the client's entry, for this request
        c.auth.clear();
    }
    tl->arr = keep;
    *client = mcp_client_of(cfg);
    return true;
}

//------------------------------------------------------------
//Func : mcp_offer
//the tools of one MCP client a request may see (admin connections of its tenant, or the request's own servers): each
//as an OpenAI function in shown, its decision from the connection's require_approval (approve: shown only when the
//policy has "approval": "wait", the call then waits for a person), its calls going to that client
//  in: c — request; client; conns — the client's connections; admin — admin connections (access applies); want —
//      server_tools names ("*", label, exposed; NULL = every tool of conns); shown (in/out) — tools array; tj (in/out)
// out: none
//------------------------------------------------------------
void mcp_offer(chat_t * c, const std::shared_ptr<qml_mcp_t> & client, const std::vector<mcp_conn_t> & conns, bool admin,
               const std::vector<std::string> * want, const std::string & user, qml_json_t & shown, const qml_json_t *& tj)
{
    if (!client)
        return;
    for (const qml_mcp_tool_t & t : qml_mcp_catalog(client.get()))
    {
        const mcp_conn_t * cn = nullptr;
        for (const mcp_conn_t & x : conns)
            if (x.label == t.provider)
                cn = &x;
        if (!cn || !mcp_tool_kept(*cn, t.name) || (admin && !mcp_may_use(*cn, user)) || c->exposed.count(t.exposed))
            continue;
        if (want)
        {
            bool asked = false;
            for (const std::string & w : *want)
                asked = asked || w == "*" || w == t.provider || w == t.exposed;
            if (!asked)
                continue;
        }
        chat_t::exposed_t x;
        x.meta = c->gate ? qml_tool_meta_of(*c->gate, t.provider, t.name) : qml_tool_meta_t();
        x.meta.provider = t.provider;
        x.meta.name = t.name;
        x.decision = mcp_needs_approval(*cn, t.name, admin) ? QML_TOOL_APPROVE : QML_TOOL_ALLOW;
        x.server = true;
        x.via = client;
        if (x.decision == QML_TOOL_APPROVE && !(c->gate && c->gate->approval_wait))
        {
            c->gate_note += c->gate_note.empty() ? "" : ",";
            c->gate_note += "{\"name\":";
            qml_json_escape(c->gate_note, t.exposed.data(), t.exposed.size());
            c->gate_note += ",\"decision\":\"approve\",\"reason\":\"require_approval: its calls need a person's approval, and the tool "
                            "policy has no \\\"approval\\\": \\\"wait\\\"\"}";
            continue;
        }
        x.params = t.schema;
        std::string fj = "{\"type\":\"function\",\"function\":{\"name\":";
        qml_json_escape(fj, t.exposed.data(), t.exposed.size());
        fj += ",\"description\":";
        const std::string desc = cn->description.empty() ? t.description : t.description + " (" + cn->description + ")";
        qml_json_escape(fj, desc.data(), desc.size());
        fj += ",\"parameters\":" + (t.schema.kind == qml_json_t::OBJ ? qml_json_dump(t.schema) : std::string("{\"type\":\"object\"}")) + "}}";
        qml_json_t f;
        if (!qml_json_parse(fj.data(), fj.size(), &f, nullptr))
            continue;
        if (shown.kind != qml_json_t::ARR)
        {
            shown.kind = qml_json_t::ARR;
            if (tj && tj->kind == qml_json_t::ARR)
                shown.arr = tj->arr;
        }
        shown.arr.push_back(f);
        c->exposed[t.exposed] = x;
        tj = &shown;
    }
}

//------------------------------------------------------------
//Func : handle_mcp_connections
//GET / POST QML_API_MCP_CONNECTIONS, GET / PATCH / DELETE .../{server_label}, POST .../{server_label}/verify: the
//tenant's admin connections (tenant administrator, root; ?tenant= for root; one local user: the caller)
//  in: s — server; req; who; sub — path after QML_API_MCP_CONNECTIONS ("" or "/label" or "/label/verify"); cmd
// out: none
//------------------------------------------------------------
void handle_mcp_connections(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & sub, evhttp_cmd_type cmd)
{
    std::string tenant = query_text(req, "tenant");
    if (tenant.empty() || who.role != QML_PRINCIPAL_ROOT)
        tenant = who.tenant_id;
    if (!(who.role == QML_PRINCIPAL_ROOT || who.role == QML_PRINCIPAL_TENANT || s->tools_local))
        return send_error(req, 403, "MCP connections: the tenant's admin or root", "permission_error");
    if (tenant.empty() || tenant.size() >= QML_TENANT_ID_MAX)
        return send_error(req, 400, "bad tenant", "invalid_request_error");
    qml_store_t * st = qml_engine_store(s->e);
    if (!st->ops->tenant_doc_get || !st->ops->tenant_doc_put)
        return send_error(req, 501, "the store has no tenant documents", "server_error");
    std::string label = sub.empty() ? std::string() : sub.substr(1);
    bool verify = false;
    if (label.size() > 7 && label.compare(label.size() - 7, 7, "/verify") == 0)
        verify = true, label.resize(label.size() - 7);
    if (!label.empty() && !mcp_label_ok(label))
        return send_error(req, 404, "no such connection", "invalid_request_error");
    // the stored connections (sealed keys as stored)
    std::vector<mcp_conn_t> list;
    {
        char * doc = nullptr;
        const qml_status_t r = st->ops->tenant_doc_get(st, tenant.c_str(), "mcp", &doc);
        if (r != QML_OK && QML_STATUS_CODE(r) != QML_E_NOT_FOUND)
        {
            free(doc);
            return send_status(req, r);
        }
        qml_json_t j;
        const qml_json_t * cs = doc && qml_json_parse(doc, strlen(doc), &j, nullptr) ? j.get("connections") : nullptr;
        free(doc);
        for (size_t i = 0; cs && cs->kind == qml_json_t::ARR && i < cs->arr.size(); i++)
        {
            mcp_conn_t c;
            qml_json_t o = cs->arr[i];
            std::string sealed, err;
            for (auto & kv : o.obj)
                if (kv.first == "authorization" && kv.second.kind == qml_json_t::STR)
                    sealed = kv.second.str, kv.second = qml_json_t();
            if (mcp_conn_parse(o, true, &c, &err))
            {
                c.sealed = sealed;
                list.push_back(c);
            }
        }
    }
    auto find = [&](const std::string & l) -> mcp_conn_t * {
        for (mcp_conn_t & c : list)
            if (c.label == l)
                return &c;
        return nullptr;
    };
    auto save = [&](const std::string & what) {
        std::string doc = "{\"connections\":[";
        for (size_t i = 0; i < list.size(); i++)
            doc += (i ? "," : "") + mcp_conn_json(list[i], true);
        doc += "]}";
        const qml_status_t r = st->ops->tenant_doc_put(st, tenant.c_str(), "mcp", list.empty() ? nullptr : doc.c_str());
        {
            std::lock_guard<std::mutex> g(s->mc_mu);
            s->mcp_tenants.erase(tenant);                   // read again (and its client made again) by the next use
        }
        kn_audit(s, who, tenant + "/mcp/" + what, r == QML_OK, QML_AUDIT_TOOL_POLICY);
        return r;
    };
    // the key of a connection: sealed by the store's KEK (no KEK: a connection with a key is refused)
    auto seal = [&](mcp_conn_t & c, std::string * err) {
        if (!c.auth_given)
            return true;
        if (c.auth.empty())
        {
            c.sealed.clear();
            return true;
        }
        char * out = nullptr;
        const qml_status_t r = st->ops->seal ? st->ops->seal(st, mcp_purpose(tenant, c.label).c_str(), c.auth.c_str(), &out)
                                             : QML_ERR_MAKE(QML_MOD_SERVER, QML_E_UNSUPPORTED);
        OPENSSL_cleanse(&c.auth[0], c.auth.size());
        c.auth.clear();
        if (r != QML_OK)
        {
            free(out);
            *err = QML_STATUS_CODE(r) == QML_E_UNSUPPORTED ? "authorization: keys are kept sealed by the server's KEK (qml_serve --kek-file); "
                                                            "this server has none"
                                                          : std::string("authorization: ") + qml_last_error_detail();
            return false;
        }
        c.sealed = out;
        free(out);
        return true;
    };
    std::string body;
    qml_json_t j;
    if (cmd == EVHTTP_REQ_POST || cmd == EVHTTP_REQ_PATCH)
    {
        evbuffer * in = evhttp_request_get_input_buffer(req);
        body.resize(evbuffer_get_length(in));
        evbuffer_copyout(in, &body[0], body.size());
        if (!verify && (!qml_json_parse(body.data(), body.size(), &j, nullptr) || j.kind != qml_json_t::OBJ))
            return send_error(req, 400, "body: an MCP server object {type, server_label, server_url, ...}", "invalid_request_error");
    }
    if (label.empty())
    {
        if (cmd == EVHTTP_REQ_GET)
        {
            std::string b = "{\"object\":\"list\",\"data\":[";
            for (size_t i = 0; i < list.size(); i++)
                b += (i ? "," : "") + mcp_conn_json(list[i], false);
            return send_json(req, 200, b + "]}");
        }
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "GET or POST", "invalid_request_error");
        mcp_conn_t c;
        std::string err;
        if (!mcp_conn_parse(j, true, &c, &err))
            return send_error(req, 400, err, "invalid_request_error");
        if (find(c.label))
            return send_error(req, 409, "server_label " + c.label + " exists (PATCH it)", "conflict");
        if (mcp_label_taken(s, c.label))
            return send_error(req, 409, "server_label " + c.label + " is a tool server of this server (--mcp-config)", "conflict");
        if (list.size() >= 32)
            return send_error(req, 400, "at most 32 connections a tenant", "invalid_request_error");
        if (!seal(c, &err))
            return send_error(req, 400, err, "invalid_request_error");
        list.push_back(c);
        const qml_status_t r = save(c.label);
        return r == QML_OK ? send_json(req, 201, mcp_conn_json(c, false)) : send_status(req, r);
    }
    mcp_conn_t * c = find(label);
    if (!c)
        return send_error(req, 404, "no connection " + label, "invalid_request_error");
    if (verify)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST", "invalid_request_error");
        // a client of this connection alone: initialize and list its tools now
        std::string key;
        if (!c->sealed.empty())
        {
            char * plain = nullptr;
            if (!st->ops->unseal || st->ops->unseal(st, mcp_purpose(tenant, c->label).c_str(), c->sealed.c_str(), &plain) != QML_OK)
            {
                free(plain);
                return send_error(req, 500, std::string("its key does not open: ") + qml_last_error_detail(), "server_error");
            }
            key = plain;
            OPENSSL_cleanse(plain, key.size());
            free(plain);
        }
        qml_error_clear();
        auto cl = mcp_client_of({ mcp_cfg_of(*c, key) });
        OPENSSL_cleanse(&key[0], key.size());
        const std::vector<qml_mcp_tool_t> cat = qml_mcp_catalog(cl.get());
        std::string b = "{\"server_label\":";
        qml_json_escape(b, c->label.data(), c->label.size());
        b += std::string(",\"ok\":") + (cat.empty() ? "false" : "true") + ",\"tools\":[";
        bool first = true;
        for (const qml_mcp_tool_t & t : cat)
        {
            b += first ? "{\"name\":" : ",{\"name\":";
            first = false;
            qml_json_escape(b, t.name.data(), t.name.size());
            b += ",\"exposed\":";
            qml_json_escape(b, t.exposed.data(), t.exposed.size());
            b += ",\"description\":";
            qml_json_escape(b, t.description.data(), t.description.size());
            b += std::string(",\"allowed\":") + (mcp_tool_kept(*c, t.name) ? "true" : "false") + "}";
        }
        b += "]";
        if (cat.empty())
        {
            const std::string why = qml_last_error_detail();
            b += ",\"error\":";
            const std::string e = why.empty() ? std::string("the server listed no tools") : why;
            qml_json_escape(b, e.data(), e.size());
        }
        return send_json(req, 200, b + "}");
    }
    if (cmd == EVHTTP_REQ_GET)
        return send_json(req, 200, mcp_conn_json(*c, false));
    if (cmd == EVHTTP_REQ_DELETE)
    {
        list.erase(list.begin() + (c - list.data()));
        const qml_status_t r = save(label);
        return r == QML_OK ? send_json(req, 200, "{\"deleted\":true,\"server_label\":\"" + label + "\"}") : send_status(req, r);
    }
    if (cmd != EVHTTP_REQ_PATCH)
        return send_error(req, 405, "GET, PATCH or DELETE", "invalid_request_error");
    mcp_conn_t n = *c;
    n.auth_given = false;
    std::string err;
    if (const qml_json_t * l = j.get("server_label"); l && (l->kind != qml_json_t::STR || l->str != label))
        return send_error(req, 400, "server_label cannot change (DELETE and POST)", "invalid_request_error");
    if (!mcp_conn_parse(j.obj.empty() ? qml_json_t() : j, true, &n, &err) && !j.obj.empty())
        return send_error(req, 400, err, "invalid_request_error");
    if (!seal(n, &err))
        return send_error(req, 400, err, "invalid_request_error");
    *c = n;
    const qml_status_t r = save(label);
    return r == QML_OK ? send_json(req, 200, mcp_conn_json(n, false)) : send_status(req, r);
}
