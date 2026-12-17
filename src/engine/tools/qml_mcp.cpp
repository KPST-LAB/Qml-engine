// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/tools/qml_mcp.cpp — MCP client over stdio and Streamable HTTP (see qml_mcp.h)

#include <netdb.h>
#include <arpa/inet.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#include <fstream>
#include <sys/socket.h>
#include <sys/time.h>
#include "engine/tools/qml_mcp.h"
#include "engine/tools/qml_tool_gate.h"
#include "common/qml_common.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char ** environ;

namespace
{
const char * const k_protocol = "2025-06-18";
const int64_t      k_restart_gap_ms = 5000;         // a dead server is started again at most this often
const uint32_t     k_init_timeout_ms = 15000;
const uint32_t     k_ping_ms = 2000;                // a server that does not answer a ping this long after a cancelled call is stopped
const uint32_t     k_wait_slice_ms = 200;           // how often a waiting call looks at its caller's stop

//------------------------------------------------------------
//Func : now_ms
// out: monotonic milliseconds
//------------------------------------------------------------
int64_t now_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Type : reply_t — the answer to one request
//------------------------------------------------------------
struct reply_t
{
    bool        done = false;
    bool        ok = false;          // result (not error)
    bool        again = false;       // failed because the server was stopped for another call: the caller sends it again
    qml_json_t  value;               // result, or error object
};

//------------------------------------------------------------
//Type : server_t — one child process and its state
//------------------------------------------------------------
struct server_t
{
    qml_mcp_server_cfg_t       cfg;
    std::mutex                 mu;          // process, pending, tools
    std::condition_variable    cv;
    pid_t                      pid = -1;
    int                        in_fd = -1;  // child's stdin (we write)
    int                        out_fd = -1; // child's stdout (we read)
    std::thread                reader;
    bool                       alive = false;
    int                        probing = 0;      // calls that ended without a reply and now ask whether the server still answers
    uint64_t                   generation = 0;   // process starts
    int64_t                    started_ms = 0;
    int64_t                    next_id = 1;
    std::map<int64_t, std::shared_ptr<reply_t>> pending;
    bool                       relist = false;   // tools/list_changed seen
    std::vector<qml_mcp_tool_t> tools;           // current catalog of this server (pinned ones)
    std::map<std::string, std::string> pins;     // tool name -> definition hash at first listing
    std::mutex                 write_mu;
    std::string                session;          // kind mcp-http: Mcp-Session-Id of the current session ("" = none given)
    std::string                proto;            // kind mcp-http: the protocol version the server answered
};
} // namespace

//------------------------------------------------------------
//Type : qml_mcp — the configured servers
//------------------------------------------------------------
struct qml_mcp
{
    std::vector<std::unique_ptr<server_t>> servers;
    std::vector<std::pair<qml_mcp_tool_t, qml_mcp_local_fn>> locals;   // tools the process runs itself (qml_mcp_add_local)
};

namespace
{
//------------------------------------------------------------
//Func : send_line
//  in: s — server; msg — JSON text (one line)
// out: true when written
//------------------------------------------------------------
bool send_line(server_t * s, const std::string & msg)
{
    std::lock_guard<std::mutex> g(s->write_mu);
    const std::string line = msg + "\n";
    size_t off = 0;
    while (off < line.size())
    {
        const ssize_t w = write(s->in_fd, line.data() + off, line.size() - off);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            return false;
        off += QML_CAST(size_t, w);
    }
    return true;
}

//------------------------------------------------------------
//Func : reader_main
//reads the child's messages: replies to pending requests, change notifications; at EOF the
//server is marked dead and its pending requests fail
//  in: s — server; gen — process generation this reader belongs to; fd — its stdout
// out: none
//------------------------------------------------------------
void reader_main(server_t * s, uint64_t gen, int fd)
{
    std::string buf;
    char chunk[65536];
    while (true)
    {
        const ssize_t r = read(fd, chunk, sizeof chunk);
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            break;
        buf.append(chunk, QML_CAST(size_t, r));
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos)
        {
            const std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            qml_json_t j;
            if (line.empty() || !qml_json_parse(line.data(), line.size(), &j, nullptr) || j.kind != qml_json_t::OBJ)
                continue;
            const qml_json_t * id = j.get("id");
            const qml_json_t * method = j.get("method");
            std::lock_guard<std::mutex> g(s->mu);
            if (method && method->kind == qml_json_t::STR)
            {
                if (method->str == "notifications/tools/list_changed")
                    s->relist = true;
                continue;                                       // other notifications / server requests: ignored
            }
            int64_t idv = 0;
            if (!qml_json_int(id, INT64_MIN / 2, INT64_MAX / 2, &idv))
                continue;                                       // not one of our ids (a server's reply is not trusted)
            auto it = s->pending.find(idv);
            if (it == s->pending.end())
                continue;                                       // a late reply to a cancelled request
            if (const qml_json_t * res = j.get("result"))
            {
                it->second->ok = true;
                it->second->value = *res;
            }
            else if (const qml_json_t * er = j.get("error"))
                it->second->value = *er;
            it->second->done = true;
            s->pending.erase(it);
            s->cv.notify_all();
        }
        if (buf.size() > (64u << 20))
            break;                                             // a line without end: the server is broken
    }
    std::lock_guard<std::mutex> g(s->mu);
    if (s->generation == gen)
    {
        s->alive = false;
        for (auto & p : s->pending)
            p.second->done = true;                              // failed (ok false, no value)
        s->pending.clear();
        s->cv.notify_all();
    }
}

//------------------------------------------------------------
//Func : stop_locked
//ends the child (stdin closed, then SIGTERM, then SIGKILL) and joins its reader
//  in: s — server (mu held by the caller, released while joining)
//  in: lk — the caller's lock on s->mu
// out: none
//------------------------------------------------------------
void stop_locked(server_t * s, std::unique_lock<std::mutex> & lk)
{
    if (s->in_fd >= 0)
        close(s->in_fd);
    s->in_fd = -1;
    const pid_t pid = s->pid;
    s->pid = -1;
    s->alive = false;
    std::thread rd = std::move(s->reader);
    const int out_fd = s->out_fd;
    s->out_fd = -1;
    lk.unlock();
    if (pid > 0)
    {
        int st = 0;
        bool gone = false;
        for (int i = 0; i < 20 && !gone; i++)
        {
            gone = waitpid(pid, &st, WNOHANG) == pid;
            if (!gone)
                usleep(50000);
        }
        if (!gone)
        {
            kill(-pid, SIGTERM);                                // its group (start)
            for (int i = 0; i < 20 && !gone; i++)
            {
                gone = waitpid(pid, &st, WNOHANG) == pid;
                if (!gone)
                    usleep(50000);
            }
        }
        if (!gone)
        {
            kill(-pid, SIGKILL);
            waitpid(pid, &st, 0);
        }
    }
    if (rd.joinable())
        rd.join();
    if (out_fd >= 0)
        close(out_fd);
    lk.lock();
}

//------------------------------------------------------------
//Func : is_responsive
//a ping after a cancelled call: a server that reads its input answers it (a result, or an error for an unknown method)
//  in: s
// out: true when the server answered within k_ping_ms
//------------------------------------------------------------
bool is_responsive(server_t * s)
{
    auto rep = std::make_shared<reply_t>();
    int64_t id;
    {
        std::lock_guard<std::mutex> g(s->mu);
        if (!s->alive)
            return false;
        id = s->next_id++;
        s->pending[id] = rep;
    }
    const bool sent = send_line(s, "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) + ",\"method\":\"ping\"}");
    std::unique_lock<std::mutex> lk(s->mu);
    if (sent)
        s->cv.wait_for(lk, std::chrono::milliseconds(k_ping_ms), [&] { return rep->done; });
    s->pending.erase(id);
    return rep->done && (rep->ok || rep->value.kind == qml_json_t::OBJ);
}

//------------------------------------------------------------
//kind mcp-http — a remote MCP server over Streamable HTTP (qml_mcp.h): each message a POST over its own connection
//(Connection: close), TLS by OpenSSL for https://
//------------------------------------------------------------

//------------------------------------------------------------
//Type : net_url_t — a parsed http(s) URL
//------------------------------------------------------------
struct net_url_t
{
    bool        tls = false;
    std::string host, port, hostport, path;
};

//------------------------------------------------------------
//Func : net_parse_url
//  in: u — "http(s)://host[:port][/path]" (IPv6 hosts in brackets); out (out)
// out: true for a URL of that form
//------------------------------------------------------------
bool net_parse_url(const std::string & u, net_url_t * out)
{
    size_t p;
    if (u.compare(0, 7, "http://") == 0)
        out->tls = false, p = 7;
    else if (u.compare(0, 8, "https://") == 0)
        out->tls = true, p = 8;
    else
        return false;
    const size_t sl = u.find('/', p);
    out->hostport = u.substr(p, sl == std::string::npos ? std::string::npos : sl - p);
    out->path = sl == std::string::npos ? "/" : u.substr(sl);
    if (out->hostport.empty() || out->hostport.find_first_of(" \r\n@") != std::string::npos)
        return false;
    const std::string dflt = out->tls ? "443" : "80";
    if (out->hostport[0] == '[')
    {
        const size_t rb = out->hostport.find(']');
        if (rb == std::string::npos)
            return false;
        out->host = out->hostport.substr(1, rb - 1);
        out->port = rb + 1 < out->hostport.size() && out->hostport[rb + 1] == ':' ? out->hostport.substr(rb + 2) : dflt;
    }
    else
    {
        const size_t c = out->hostport.rfind(':');
        out->host = c == std::string::npos ? out->hostport : out->hostport.substr(0, c);
        out->port = c == std::string::npos ? dflt : out->hostport.substr(c + 1);
    }
    return !out->host.empty() && !out->port.empty() && out->port.find_first_not_of("0123456789") == std::string::npos;
}

//------------------------------------------------------------
//Func : tls_ctx
// out: the process's TLS client context (system certificates, peer verified, TLS 1.2 and up), NULL when OpenSSL fails
//------------------------------------------------------------
SSL_CTX * tls_ctx()
{
    static SSL_CTX * const c = [] {
        SSL_CTX * x = SSL_CTX_new(TLS_client_method());
        if (x)
        {
            SSL_CTX_set_default_verify_paths(x);
            SSL_CTX_set_verify(x, SSL_VERIFY_PEER, nullptr);
            SSL_CTX_set_min_proto_version(x, TLS1_2_VERSION);
        }
        return x;
    }();
    return c;
}

//------------------------------------------------------------
//Type : net_conn_t — one TCP connection, TLS when the URL is https
//------------------------------------------------------------
struct net_conn_t
{
    int   fd = -1;
    SSL * ssl = nullptr;
    ~net_conn_t()
    {
        if (ssl)
        {
            SSL_shutdown(ssl);
            SSL_free(ssl);
        }
        if (fd >= 0)
            close(fd);
    }
    //  in: s — bytes to send; out: true when all were sent
    bool write_all(const std::string & s)
    {
        for (size_t sent = 0; sent < s.size();)
        {
            const ssize_t w = ssl ? SSL_write(ssl, s.data() + sent, QML_CAST(int, std::min<size_t>(s.size() - sent, 1 << 20)))
                                  : send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
            if (w <= 0)
                return false;
            sent += QML_CAST(size_t, w);
        }
        return true;
    }
    //  in: b, n — buffer; wait_ms — how long to wait for bytes
    // out: bytes read, 0 at the end of the stream, -1 on an error, -2 when nothing came within wait_ms
    ssize_t read_some(char * b, size_t n, int wait_ms)
    {
        if (!ssl || SSL_pending(ssl) <= 0)
        {
            pollfd pf{ fd, POLLIN, 0 };
            const int pr = poll(&pf, 1, wait_ms);
            if (pr == 0 || (pr < 0 && errno == EINTR))
                return -2;
            if (pr < 0)
                return -1;
        }
        if (!ssl)
            return recv(fd, b, n, 0);
        const int r = SSL_read(ssl, b, QML_CAST(int, n));
        if (r > 0)
            return r;
        const int e = SSL_get_error(ssl, r);
        if (e == SSL_ERROR_ZERO_RETURN || (e == SSL_ERROR_SYSCALL && ERR_peek_error() == 0))
            return 0;
        return e == SSL_ERROR_WANT_READ ? -2 : -1;
    }
};

//------------------------------------------------------------
//Func : net_open
//  in: u; timeout_ms — connect and TLS handshake limit; c (out); err (out)
// out: true when connected (and the server's certificate verified for its host name or IP address)
//------------------------------------------------------------
bool net_open(const net_url_t & u, uint32_t timeout_ms, net_conn_t * c, std::string * err)
{
    addrinfo hints{}, * ai = nullptr;
    hints.ai_family = AF_UNSPEC, hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(u.host.c_str(), u.port.c_str(), &hints, &ai) != 0 || !ai)
    {
        *err = "address " + u.hostport;
        return false;
    }
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000, tv.tv_usec = QML_CAST(suseconds_t, (timeout_ms % 1000) * 1000);
    for (addrinfo * a = ai; a && c->fd < 0; a = a->ai_next)
    {
        c->fd = socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, a->ai_protocol);
        if (c->fd < 0)
            continue;
        setsockopt(c->fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);   // bounds connect too
        setsockopt(c->fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        if (connect(c->fd, a->ai_addr, a->ai_addrlen) != 0)
        {
            close(c->fd);
            c->fd = -1;
        }
    }
    freeaddrinfo(ai);
    if (c->fd < 0)
    {
        *err = "connect " + u.hostport;
        return false;
    }
    if (!u.tls)
        return true;
    SSL_CTX * ctx = tls_ctx();
    if (!ctx || !(c->ssl = SSL_new(ctx)))
    {
        *err = "TLS: no client context";
        return false;
    }
    SSL_set_fd(c->ssl, c->fd);
    in6_addr a6;
    in_addr a4;
    if (inet_pton(AF_INET, u.host.c_str(), &a4) == 1 || inet_pton(AF_INET6, u.host.c_str(), &a6) == 1)
        X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(c->ssl), u.host.c_str());
    else
    {
        SSL_set_tlsext_host_name(c->ssl, u.host.c_str());
        SSL_set1_host(c->ssl, u.host.c_str());
    }
    if (SSL_connect(c->ssl) != 1)
    {
        const long vr = SSL_get_verify_result(c->ssl);
        *err = "TLS " + u.hostport + ": " + (vr != X509_V_OK ? std::string(X509_verify_cert_error_string(vr)) : std::string("handshake failed"));
        return false;
    }
    return true;
}

//------------------------------------------------------------
//Type : net_reply_t — status and headers (names in lower case) of an HTTP answer
//------------------------------------------------------------
struct net_reply_t
{
    int                                status = 0;
    std::map<std::string, std::string> headers;
};

//------------------------------------------------------------
//Func : net_post
//one POST and its answer: the body is handed to on_body as it comes (chunked decoded), which returns true once it has
//what it waits for (the rest is not read). Ends at the deadline, or when stopped says the caller left
//  in: u; hdrs — extra header lines; body; timeout_ms; stopped (NULL = never); out (out); on_body; err (out);
//      cut (out) — true when the deadline or stopped ended it
// out: true when an answer's head came (its body may be partial when on_body said enough or the stream ended)
//------------------------------------------------------------
bool net_post(const net_url_t & u, const std::vector<std::pair<std::string, std::string>> & hdrs, const std::string & body, uint32_t timeout_ms,
              const std::function<bool()> * stopped, net_reply_t * out, const std::function<bool(const std::string &)> & on_body, std::string * err,
              bool * cut)
{
    *cut = false;
    const int64_t end = now_ms() + timeout_ms;
    net_conn_t c;
    if (!net_open(u, std::min<uint32_t>(timeout_ms, k_init_timeout_ms), &c, err))
        return false;
    std::string req = "POST " + u.path + " HTTP/1.1\r\nHost: " + u.hostport + "\r\nConnection: close\r\nUser-Agent: qml-serve\r\n";
    for (const auto & h : hdrs)
        req += h.first + ": " + h.second + "\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    if (!c.write_all(req))
    {
        *err = "send to " + u.hostport;
        return false;
    }
    std::string in, raw;                 // in: until the head ends; raw: undecoded body of a chunked answer
    bool head = false, chunked = false, done = false;
    long long left = -1;                 // Content-Length still to read (-1: none given)
    char b[65536];
    while (!done)
    {
        if (now_ms() >= end || (stopped && *stopped && (*stopped)()))
        {
            *cut = true;
            *err = now_ms() >= end ? "timeout after " + std::to_string(timeout_ms) + " ms" : "cancelled by the caller";
            return head;
        }
        const ssize_t r = c.read_some(b, sizeof b, QML_CAST(int, std::min<int64_t>(k_wait_slice_ms, std::max<int64_t>(1, end - now_ms()))));
        if (r == -2)
            continue;
        if (r < 0)
        {
            *err = "receive from " + u.hostport;
            return head;
        }
        if (r == 0)
            break;
        std::string piece(b, QML_CAST(size_t, r));
        if (!head)
        {
            in += piece;
            const size_t he = in.find("\r\n\r\n");
            if (he == std::string::npos)
                continue;
            if (in.compare(0, 5, "HTTP/") != 0)
            {
                *err = "not an HTTP answer";
                return false;
            }
            head = true;
            out->status = atoi(in.c_str() + in.find(' ') + 1);
            size_t p = in.find("\r\n") + 2;
            while (p < he)
            {
                const size_t le = in.find("\r\n", p);
                const std::string line = in.substr(p, le - p);
                const size_t col = line.find(':');
                if (col != std::string::npos)
                {
                    std::string k = line.substr(0, col), v = line.substr(col + 1);
                    for (char & ch : k)
                        ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
                    v.erase(0, v.find_first_not_of(" \t"));
                    out->headers[k] = v;
                }
                p = le + 2;
            }
            std::string te = out->headers.count("transfer-encoding") ? out->headers["transfer-encoding"] : "";
            for (char & ch : te)
                ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
            chunked = te.find("chunked") != std::string::npos;
            if (!chunked && out->headers.count("content-length"))
                left = atoll(out->headers["content-length"].c_str());
            piece = in.substr(he + 4);
            in.clear();
            if (left == 0)
                break;
        }
        if (chunked)
        {
            raw += piece;
            for (;;)
            {
                const size_t le = raw.find("\r\n");
                if (le == std::string::npos)
                    break;
                const size_t n = QML_CAST(size_t, strtoull(raw.substr(0, le).c_str(), nullptr, 16));
                if (n == 0)
                {
                    done = true;
                    break;
                }
                if (raw.size() < le + 2 + n + 2)
                    break;
                done = on_body(raw.substr(le + 2, n));
                raw.erase(0, le + 2 + n + 2);
                if (done)
                    break;
            }
        }
        else if (!piece.empty())
        {
            if (left >= 0)
            {
                if (QML_CAST(long long, piece.size()) > left)
                    piece.resize(QML_CAST(size_t, left));
                left -= QML_CAST(long long, piece.size());
            }
            done = on_body(piece) || left == 0;
        }
    }
    return head;
}

//------------------------------------------------------------
//Func : http_headers
//the request headers of a kind-mcp-http server: JSON in, JSON or an event stream out, the session and protocol version
//once the server gave them, the bearer key (key_file's first line), the configured extra headers
//  in: s; session, proto — the server's values ("" = none yet)
// out: header lines
//------------------------------------------------------------
std::vector<std::pair<std::string, std::string>> http_headers(const server_t * s, const std::string & session, const std::string & proto)
{
    std::vector<std::pair<std::string, std::string>> h = { { "Content-Type", "application/json" },
                                                           { "Accept", "application/json, text/event-stream" } };
    if (!session.empty())
        h.emplace_back("Mcp-Session-Id", session);
    if (!proto.empty())
        h.emplace_back("MCP-Protocol-Version", proto);
    if (!s->cfg.key_file.empty())
    {
        std::ifstream f(s->cfg.key_file);
        std::string key;
        std::getline(f, key);
        while (!key.empty() && (key.back() == '\r' || key.back() == ' '))
            key.pop_back();
        if (!key.empty())
            h.emplace_back("Authorization", "Bearer " + key);
    }
    for (const auto & kv : s->cfg.headers)
        h.push_back(kv);
    return h;
}

//------------------------------------------------------------
//Func : http_rpc
//one JSON-RPC message to a kind-mcp-http server: a request waits for the reply with its id (in a JSON body or among the
//events of an event stream; notifications there are handled: tools/list_changed marks the list to be read again), a
//notification for the server's 202. A reply never received (deadline, caller left) is cancelled on the server
//(notifications/cancelled). An expired session (HTTP 404 while one was held) is dropped: the server is marked stopped
//and the caller told to send again (again)
//  in: s; method; params — JSON text ("" = none); timeout_ms; out (out); err (out); stopped (NULL = never);
//      again (out, NULL = not wanted); notify — a notification (no id, no reply)
// out: QML_OK, QML_ERR_IO, QML_ERR_CANCELLED
//------------------------------------------------------------
qml_status_t http_rpc(server_t * s, const std::string & method, const std::string & params, uint32_t timeout_ms, qml_json_t * out,
                      std::string * err, const std::function<bool()> * stopped = nullptr, bool * again = nullptr, bool notify = false)
{
    if (again)
        *again = false;
    int64_t id = 0;
    std::string session, proto;
    {
        std::lock_guard<std::mutex> g(s->mu);
        if (!s->alive)
        {
            *err = "server not running";
            return QML_ERR_IO;
        }
        if (!notify)
            id = s->next_id++;
        session = s->session, proto = s->proto;
    }
    net_url_t u;
    if (!net_parse_url(s->cfg.url, &u))
    {
        *err = "url " + s->cfg.url;
        return QML_ERR_IO;
    }
    std::string m = "{\"jsonrpc\":\"2.0\"";
    if (!notify)
        m += ",\"id\":" + std::to_string(id);
    m += ",\"method\":";
    qml_json_escape(m, method.data(), method.size());
    if (!params.empty())
        m += ",\"params\":" + params;
    m += "}";
    net_reply_t rep;
    std::string body, ev;                  // body: a JSON answer; ev: event stream text not yet split into events
    bool sse = false, typed = false, found = false;
    qml_json_t got;
    // one message of the stream (or the JSON body): the reply to this request, or a notification
    auto take = [&](const qml_json_t & j) {
        const qml_json_t * jid = j.get("id");
        const qml_json_t * jm = j.get("method");
        if (jm && jm->kind == qml_json_t::STR && !jid)
        {
            if (jm->str == "notifications/tools/list_changed")
            {
                std::lock_guard<std::mutex> g(s->mu);
                s->relist = true;
            }
            return;
        }
        if (jid && jid->kind == qml_json_t::NUM && QML_CAST(int64_t, jid->num) == id && !jm)
            got = j, found = true;
    };
    const auto on_body = [&](const std::string & piece) -> bool {
        if (!typed)
        {
            typed = true;
            std::string ct = rep.headers.count("content-type") ? rep.headers["content-type"] : "";
            for (char & ch : ct)
                ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
            sse = ct.find("text/event-stream") != std::string::npos;
        }
        if (!sse)
        {
            body += piece;
            return false;
        }
        ev += piece;
        for (;;)
        {
            size_t e = ev.find("\n\n"), w = 2;
            const size_t e2 = ev.find("\r\n\r\n");
            if (e2 != std::string::npos && (e == std::string::npos || e2 < e))
                e = e2, w = 4;
            if (e == std::string::npos)
                break;
            const std::string event = ev.substr(0, e);
            ev.erase(0, e + w);
            std::string data;
            size_t p = 0;
            while (p <= event.size())
            {
                size_t le = event.find('\n', p);
                if (le == std::string::npos)
                    le = event.size();
                std::string line = event.substr(p, le - p);
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line.compare(0, 5, "data:") == 0)
                    data += (data.empty() ? "" : "\n") + line.substr(line.size() > 5 && line[5] == ' ' ? 6 : 5);
                p = le + 1;
            }
            qml_json_t j;
            if (!data.empty() && qml_json_parse(data.data(), data.size(), &j, nullptr) && j.kind == qml_json_t::OBJ)
                take(j);
            if (found)
                return true;
        }
        return false;
    };
    bool cut = false;
    const bool head = net_post(u, http_headers(s, session, proto), m, timeout_ms, stopped, &rep, on_body, err, &cut);
    if (!head && !cut)
        return QML_ERR_IO;
    if (rep.status == 404 && !session.empty())
    {
        std::lock_guard<std::mutex> g(s->mu);
        if (s->session == session)
        {
            qml_log(QML_LOG_INFO, "mcp", "%s: session expired (HTTP 404): initialized again by the next call", s->cfg.name.c_str());
            s->alive = false, s->session.clear(), s->started_ms = 0;
        }
        *err = "session expired";
        if (again)
            *again = true;
        return QML_ERR_IO;
    }
    if (head && (rep.status < 200 || rep.status > 299))
    {
        *err = "HTTP " + std::to_string(rep.status) + (rep.status == 401 || rep.status == 403 ? " (not authorized: key_file / headers)" : "");
        return QML_ERR_IO;
    }
    if (method == "initialize")
        if (auto it = rep.headers.find("mcp-session-id"); it != rep.headers.end())
        {
            std::lock_guard<std::mutex> g(s->mu);
            s->session = it->second;
        }
    if (notify)
        return QML_OK;
    if (!sse && !body.empty())
    {
        qml_json_t j;
        if (qml_json_parse(body.data(), body.size(), &j, nullptr))
        {
            if (j.kind == qml_json_t::OBJ)
                take(j);
            else if (j.kind == qml_json_t::ARR)
                for (const auto & x : j.arr)
                    if (x.kind == qml_json_t::OBJ)
                        take(x);
        }
    }
    if (!found)
    {
        if (cut)
        {
            std::string p2 = "{\"requestId\":" + std::to_string(id) + ",\"reason\":\"" + (stopped && *stopped && (*stopped)() ? "cancelled" : "timeout") + "\"}";
            std::string e2;
            http_rpc(s, "notifications/cancelled", p2, 5000, nullptr, &e2, nullptr, nullptr, true);
            return QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_CANCELLED);
        }
        *err = "no reply to " + method;
        return QML_ERR_IO;
    }
    if (const qml_json_t * er = got.get("error"))
    {
        const qml_json_t * msg = er->get("message");
        *err = msg && msg->kind == qml_json_t::STR ? msg->str : qml_json_dump(*er);
        return QML_ERR_IO;
    }
    if (const qml_json_t * res = got.get("result"))
        *out = *res;
    return QML_OK;
}

//------------------------------------------------------------
//Func : request
//one JSON-RPC request and its reply. A call that ends without its reply (timeout, or the caller stopped) is cancelled
//on the server (notifications/cancelled); a server that then does not answer a ping is still working on it (a server
//that handles one message at a time reads the notification only after the work): it is stopped, so the work really
//ends, and the calls that waited behind it are marked to be sent again (reply_t.again)
//  in: s; method; params — JSON text ("" = none); timeout_ms; out (out) — result; err (out);
//      stopped — the caller no longer wants the reply (NULL = never); again (out, NULL = not wanted) — this request
//      failed because the server was stopped for another call
// out: QML_OK, QML_ERR_IO (dead / error reply), QML_ERR_CANCELLED (timeout or stopped: the request is cancelled)
//------------------------------------------------------------
qml_status_t request(server_t * s, const std::string & method, const std::string & params, uint32_t timeout_ms, qml_json_t * out,
                     std::string * err, const std::function<bool()> * stopped = nullptr, bool * again = nullptr)
{
    if (s->cfg.kind == "mcp-http")
        return http_rpc(s, method, params, timeout_ms, out, err, stopped, again);
    auto rep = std::make_shared<reply_t>();
    int64_t id;
    if (again)
        *again = false;
    {
        std::lock_guard<std::mutex> g(s->mu);
        if (!s->alive)
        {
            *err = "server not running";
            return QML_ERR_IO;
        }
        id = s->next_id++;
        s->pending[id] = rep;
    }
    std::string m = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) + ",\"method\":";
    qml_json_escape(m, method.data(), method.size());
    if (!params.empty())
        m += ",\"params\":" + params;
    m += "}";
    if (!send_line(s, m))
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->pending.erase(id);
        *err = "cannot write to the server";
        return QML_ERR_IO;
    }
    std::unique_lock<std::mutex> lk(s->mu);
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    bool left = false;                                          // the caller stopped
    while (!rep->done && !left)
    {
        // the timeout is this call's own time: while an older call is with the server, or the server is asked whether
        // it still answers after one, this call has not been started (it runs again when the server is stopped)
        const auto now = std::chrono::steady_clock::now();
        if (s->probing || (!s->pending.empty() && s->pending.begin()->first < id))
            end = now + std::chrono::milliseconds(timeout_ms);
        if (now >= end)
            break;
        s->cv.wait_until(lk, std::min(end, now + std::chrono::milliseconds(k_wait_slice_ms)), [&] { return rep->done; });
        left = !rep->done && stopped && *stopped && (*stopped)();
    }
    if (!rep->done)
    {
        s->pending.erase(id);
        s->probing++;
        lk.unlock();
        send_line(s, "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":" + std::to_string(id) +
                         ",\"reason\":\"" + (left ? "cancelled" : "timeout") + "\"}}");
        *err = left ? "cancelled by the caller" : "timeout after " + std::to_string(timeout_ms) + " ms";
        const bool answers = is_responsive(s);
        lk.lock();
        s->probing--;
        if (!answers)
        {
            if (s->alive)
            {
                qml_log(QML_LOG_WARN, "mcp", "%s: no answer after a cancelled call (%s): the server is stopped, %zu waiting call(s) run again",
                        s->cfg.name.c_str(), err->c_str(), s->pending.size());
                for (auto & p : s->pending)
                    p.second->again = true;
                stop_locked(s, lk);
                s->started_ms = 0;                              // not a crash: the next call may start it at once
            }
        }
        s->cv.notify_all();
        lk.unlock();
        return QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_CANCELLED);
    }
    if (!rep->ok)
    {
        const qml_json_t * msg = rep->value.get("message");
        *err = msg && msg->kind == qml_json_t::STR ? msg->str : std::string("server stopped");
        if (again)
            *again = rep->again;
        return QML_ERR_IO;
    }
    *out = rep->value;
    return QML_OK;
}

//------------------------------------------------------------
//Func : list_tools
//tools/list (all pages) into the server's catalog; definitions are checked against their pins
//  in: s
// out: QML_OK or the request's status
//------------------------------------------------------------
qml_status_t list_tools(server_t * s)
{
    std::vector<qml_mcp_tool_t> got;
    std::string cursor, err;
    for (int page = 0; page < 64; page++)
    {
        std::string params;
        if (!cursor.empty())
        {
            params = "{\"cursor\":";
            qml_json_escape(params, cursor.data(), cursor.size());
            params += "}";
        }
        qml_json_t res;
        const qml_status_t r = request(s, "tools/list", params, k_init_timeout_ms, &res, &err);
        if (r != QML_OK)
        {
            qml_log(QML_LOG_WARN, "mcp", "%s: tools/list: %s", s->cfg.name.c_str(), err.c_str());
            return r;
        }
        if (const qml_json_t * ts = res.get("tools"))
            if (ts->kind == qml_json_t::ARR)
                for (const auto & t : ts->arr)
                {
                    const qml_json_t * nm = t.get("name");
                    if (!nm || nm->kind != qml_json_t::STR || nm->str.empty())
                        continue;
                    qml_mcp_tool_t x;
                    x.provider = s->cfg.name;
                    x.name = nm->str;
                    x.exposed = qml_tool_norm_name(s->cfg.name, nm->str);
                    if (const qml_json_t * d = t.get("description"))
                        x.description = d->kind == qml_json_t::STR ? d->str : "";
                    if (const qml_json_t * sc = t.get("inputSchema"))
                        x.schema = *sc;
                    if (const qml_json_t * an = t.get("annotations"))
                        x.annotations = *an;
                    x.def_hash = qml_tool_def_hash(t);
                    got.push_back(x);
                }
        const qml_json_t * nc = res.get("nextCursor");
        if (!nc || nc->kind != qml_json_t::STR || nc->str.empty())
            break;
        cursor = nc->str;
    }
    std::lock_guard<std::mutex> g(s->mu);
    s->tools.clear();
    for (const qml_mcp_tool_t & t : got)
    {
        auto pin = s->pins.find(t.name);
        if (pin == s->pins.end())
            s->pins[t.name] = t.def_hash;                       // first sight: pinned
        else if (pin->second != t.def_hash)
        {
            qml_log(QML_LOG_WARN, "mcp", "%s: tool %s changed its definition: hidden (pinned %.12s, now %.12s)", s->cfg.name.c_str(),
                    t.name.c_str(), pin->second.c_str(), t.def_hash.c_str());
            continue;
        }
        s->tools.push_back(t);
    }
    s->relist = false;
    return QML_OK;
}

//------------------------------------------------------------
//Func : start
//spawns the child, initializes the session and lists its tools
//  in: s (mu not held)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t start(server_t * s)
{
    if (s->cfg.kind == "mcp-http")
    {
        // no process: initialize (the server may give a session id), initialized, the tool list
        {
            std::lock_guard<std::mutex> g(s->mu);
            if (s->alive)
                return QML_OK;
            if (s->started_ms && now_ms() - s->started_ms < k_restart_gap_ms)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "mcp %s: connected too recently", s->cfg.name.c_str());
            s->started_ms = now_ms();
            s->session.clear(), s->proto.clear();
            s->alive = true;
            s->generation++;
        }
        qml_json_t res;
        std::string err;
        const std::string init = std::string("{\"protocolVersion\":\"") + k_protocol +
                                 "\",\"capabilities\":{},\"clientInfo\":{\"name\":\"qml_serve\",\"version\":\"1\"}}";
        qml_status_t r = http_rpc(s, "initialize", init, k_init_timeout_ms, &res, &err);
        if (r == QML_OK)
        {
            const qml_json_t * pv = res.get("protocolVersion");
            {
                std::lock_guard<std::mutex> g(s->mu);
                s->proto = pv && pv->kind == qml_json_t::STR ? pv->str : k_protocol;
            }
            std::string e2;
            if ((r = http_rpc(s, "notifications/initialized", "", k_init_timeout_ms, nullptr, &e2, nullptr, nullptr, true)) != QML_OK)
                err = e2;
        }
        if (r == QML_OK)
        {
            qml_log(QML_LOG_INFO, "mcp", "%s: connected to %s (protocol %s%s)", s->cfg.name.c_str(), s->cfg.url.c_str(), s->proto.c_str(),
                    s->session.empty() ? "" : ", session");
            r = list_tools(s);
        }
        else
            qml_log(QML_LOG_WARN, "mcp", "%s: initialize: %s", s->cfg.name.c_str(), err.c_str());
        if (r != QML_OK)
        {
            std::lock_guard<std::mutex> g(s->mu);
            s->alive = false;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "mcp %s: %s", s->cfg.name.c_str(), err.c_str());
        }
        return QML_OK;
    }
    {
        std::unique_lock<std::mutex> lk(s->mu);
        if (s->alive)
            return QML_OK;
        if (s->started_ms && now_ms() - s->started_ms < k_restart_gap_ms)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "mcp %s: restarted too recently", s->cfg.name.c_str());
        if (s->pid > 0 || s->reader.joinable())
            stop_locked(s, lk);
        s->started_ms = now_ms();
        int to_child[2], from_child[2];
        if (pipe2(to_child, O_CLOEXEC) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "mcp %s: pipe", s->cfg.name.c_str());
        if (pipe2(from_child, O_CLOEXEC) != 0)
        {
            close(to_child[0]);
            close(to_child[1]);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "mcp %s: pipe", s->cfg.name.c_str());
        }
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, to_child[0], 0);
        posix_spawn_file_actions_adddup2(&fa, from_child[1], 1);
        posix_spawn_file_actions_addclosefrom_np(&fa, 3);   // only stdin / stdout / stderr go to the tool
        std::vector<std::string> envs;
        for (const char * k : { "PATH", "HOME", "LANG", "LC_ALL", "TZ" })
            if (const char * v = getenv(k))
                envs.push_back(std::string(k) + "=" + v);
        envs.push_back("PYTHONIOENCODING=utf-8");
        envs.push_back("PYTHONUNBUFFERED=1");
        for (const auto & kv : s->cfg.env)
            envs.push_back(kv.first + "=" + kv.second);
        std::vector<char *> argv, envp;
        for (const auto & a : s->cfg.argv)
            argv.push_back(const_cast<char *>(a.c_str()));
        argv.push_back(nullptr);
        for (const auto & e : envs)
            envp.push_back(const_cast<char *>(e.c_str()));
        envp.push_back(nullptr);
        pid_t pid = -1;
        // a process group of its own: stopping the server ends the programs it started too (pdftoppm, tesseract, ...)
        posix_spawnattr_t at;
        posix_spawnattr_init(&at);
        posix_spawnattr_setflags(&at, POSIX_SPAWN_SETPGROUP);
        posix_spawnattr_setpgroup(&at, 0);
        const int rc = posix_spawnp(&pid, argv[0], &fa, &at, argv.data(), envp.data());
        posix_spawnattr_destroy(&at);
        posix_spawn_file_actions_destroy(&fa);
        close(to_child[0]);
        close(from_child[1]);
        if (rc != 0)
        {
            close(to_child[1]);
            close(from_child[0]);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "mcp %s: cannot start %s: %s", s->cfg.name.c_str(), argv[0],
                                 strerror(rc));
        }
        s->pid = pid;
        s->in_fd = to_child[1];
        s->out_fd = from_child[0];
        s->alive = true;
        s->generation++;
        s->reader = std::thread(reader_main, s, s->generation, s->out_fd);
    }
    qml_json_t res;
    std::string err;
    const std::string init = std::string("{\"protocolVersion\":\"") + k_protocol +
                             "\",\"capabilities\":{},\"clientInfo\":{\"name\":\"qml_serve\",\"version\":\"1\"}}";
    qml_status_t r = request(s, "initialize", init, k_init_timeout_ms, &res, &err);
    if (r == QML_OK)
    {
        send_line(s, "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}");
        const qml_json_t * pv = res.get("protocolVersion");
        qml_log(QML_LOG_INFO, "mcp", "%s: started (protocol %s)", s->cfg.name.c_str(), pv && pv->kind == qml_json_t::STR ? pv->str.c_str() : "?");
        r = list_tools(s);
    }
    else
        qml_log(QML_LOG_WARN, "mcp", "%s: initialize: %s", s->cfg.name.c_str(), err.c_str());
    if (r != QML_OK)
    {
        std::unique_lock<std::mutex> lk(s->mu);
        stop_locked(s, lk);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "mcp %s: %s", s->cfg.name.c_str(), err.c_str());
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : ensure
//a running server with a fresh catalog (started again after a crash; listed again after a change)
//  in: s
// out: QML_OK or start's status
//------------------------------------------------------------
qml_status_t ensure(server_t * s)
{
    bool alive, relist;
    {
        std::lock_guard<std::mutex> g(s->mu);
        alive = s->alive;
        relist = s->relist;
    }
    if (!alive)
        return start(s);
    return relist ? list_tools(s) : QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_tool_norm_name
//  in: provider, tool
// out: exposed name
//------------------------------------------------------------
std::string qml_tool_norm_name(const std::string & provider, const std::string & tool)
{
    const std::string full = provider + "__" + tool;
    std::string o;
    for (const char c_raw : full)
    {
        const unsigned char c = QML_CAST(unsigned char, c_raw);        // the bytes of the text, unsigned
        o.push_back((isalnum(c) || c == '_' || c == '-') ? QML_CAST(char, c) : '_');
    }
    if (o.size() > 64)
    {
        const std::string h = qml_tool_args_hash("\"" + full + "\"");
        o = o.substr(0, 55) + "_" + h.substr(0, 8);
    }
    return o;
}


//------------------------------------------------------------
// kind http — a REST tool the server process runs itself from its configuration (no child process): each call sends the request
// (multipart/form-data or JSON, the fields mapped from the arguments), follows the job by polling until its status is done or
// failed, reads the result as a file of the tool's result (its bytes as they are) and deletes the job (cleanup). Configuration:
//   {"name": "video", "kind": "http", "base_url": "http://127.0.0.1:18301", "key_file": "/path/api.key", "timeout_s": 960,
//    "tools": [{"name": "create", "description": "...", "input_schema": {...},
//               "request": {"method": "POST", "path": "/v1/videos", "body": "multipart", "map": {"prompt": ["a: {a}", "b: {b}"],
//                           "size": "{size}"}},
//               "poll": {"path": "/v1/videos/{id}", "status": "status", "done": ["completed"], "failed": ["failed"], "every_s": 3},
//               "result": {"path": "/v1/videos/{id}/content", "mime": "video/mp4", "save": "attachment"},
//               "cleanup": {"method": "DELETE", "path": "/v1/videos/{id}"}}]}
// A map value is a template ("{arg}" replaced by the argument; a field whose arguments are all missing is left out) or a list of
// templates joined by a blank line (a template whose arguments are missing is left out). {id} in a path is the "id" of the request's
// JSON answer. Plain HTTP only (a local address or a tunnel; TLS ends in front of it). The key file's first line is sent as
// "Authorization: Bearer".
//------------------------------------------------------------
namespace
{
//------------------------------------------------------------
//Type : http_reply_t — one HTTP answer
//------------------------------------------------------------
struct http_reply_t
{
    int         status = 0;
    std::string body;
};

//------------------------------------------------------------
//Func : http_do
//one request over a new connection (Connection: close), the answer read to its end (Content-Length or chunked or the close)
//  in: base — "http://host[:port]"; method; path; type — Content-Type ("" = none); body; key — bearer key ("" = none);
//      timeout_ms; out (out); err (out)
// out: true when an answer came
//------------------------------------------------------------
bool http_do(const std::string & base, const std::string & method, const std::string & path, const std::string & type, const std::string & body,
             const std::string & key, uint32_t timeout_ms, http_reply_t * out, std::string * err)
{
    if (base.compare(0, 7, "http://") != 0)
    {
        *err = "base_url: plain http:// only";
        return false;
    }
    std::string hp = base.substr(7);
    if (const size_t sl = hp.find('/'); sl != std::string::npos)
        hp.resize(sl);
    std::string host = hp, port = "80";
    if (const size_t c = hp.rfind(':'); c != std::string::npos)
        host = hp.substr(0, c), port = hp.substr(c + 1);
    addrinfo hints{}, * ai = nullptr;
    hints.ai_family = AF_UNSPEC, hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &ai) != 0 || !ai)
    {
        *err = "address " + hp;
        return false;
    }
    int fd = -1;
    for (addrinfo * a = ai; a && fd < 0; a = a->ai_next)
    {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd >= 0 && connect(fd, a->ai_addr, a->ai_addrlen) != 0)
        {
            close(fd);
            fd = -1;
        }
    }
    freeaddrinfo(ai);
    if (fd < 0)
    {
        *err = "connect " + hp;
        return false;
    }
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000, tv.tv_usec = QML_CAST(suseconds_t, (timeout_ms % 1000) * 1000);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + hp + "\r\nConnection: close\r\nUser-Agent: qml-serve\r\n";
    if (!key.empty())
        req += "Authorization: Bearer " + key + "\r\n";
    if (!type.empty())
        req += "Content-Type: " + type + "\r\n";
    if (!body.empty() || method == "POST" || method == "PUT")
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n";
    req += body;
    for (size_t sent = 0; sent < req.size();)
    {
        const ssize_t w = send(fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
        if (w <= 0)
        {
            close(fd);
            *err = "send";
            return false;
        }
        sent += QML_CAST(size_t, w);
    }
    std::string in;
    char b[65536];
    for (;;)
    {
        const ssize_t r = recv(fd, b, sizeof b, 0);
        if (r < 0)
        {
            close(fd);
            *err = "receive (timeout or reset)";
            return false;
        }
        if (r == 0)
            break;
        in.append(b, QML_CAST(size_t, r));
    }
    close(fd);
    const size_t he = in.find("\r\n\r\n");
    if (in.compare(0, 5, "HTTP/") != 0 || he == std::string::npos)
    {
        *err = "not an HTTP answer";
        return false;
    }
    out->status = atoi(in.c_str() + in.find(' ') + 1);
    std::string hd = in.substr(0, he);
    for (char & ch : hd)
        ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
    std::string rest = in.substr(he + 4);
    if (hd.find("transfer-encoding: chunked") != std::string::npos)
    {
        out->body.clear();
        size_t p = 0;
        for (;;)
        {
            const size_t le = rest.find("\r\n", p);
            if (le == std::string::npos)
                break;
            const size_t n = QML_CAST(size_t, strtoull(rest.substr(p, le - p).c_str(), nullptr, 16));
            if (!n || le + 2 + n > rest.size())
                break;
            out->body.append(rest, le + 2, n);
            p = le + 2 + n + 2;
        }
    }
    else
        out->body.swap(rest);
    return true;
}

//------------------------------------------------------------
//Func : http_arg
//  in: args — the call's arguments; name
// out: the argument as text (a string as it is, a number in its shortest form), or empty when missing / null
//------------------------------------------------------------
std::string http_arg(const qml_json_t & args, const std::string & name)
{
    const qml_json_t * v = args.get(name.c_str());
    if (!v || v->kind == qml_json_t::NUL)
        return "";
    if (v->kind == qml_json_t::STR)
        return v->str;
    if (v->kind == qml_json_t::NUM)
    {
        char b[64];
        snprintf(b, sizeof b, "%.15g", v->num);
        return b;
    }
    return qml_json_dump(*v);
}

//------------------------------------------------------------
//Func : http_fill
//a template with "{name}" replaced by the arguments ({id} by id)
//  in: t; args; id; ok (out) — false when an argument it names is missing
// out: the text
//------------------------------------------------------------
std::string http_fill(const std::string & t, const qml_json_t & args, const std::string & id, bool * ok)
{
    std::string o;
    *ok = true;
    for (size_t i = 0; i < t.size();)
    {
        const size_t a = t.find('{', i), b = a == std::string::npos ? std::string::npos : t.find('}', a);
        if (b == std::string::npos)
        {
            o += t.substr(i);
            break;
        }
        o += t.substr(i, a - i);
        const std::string n = t.substr(a + 1, b - a - 1);
        const std::string v = n == "id" ? id : http_arg(args, n);
        if (v.empty())
            *ok = false;
        o += v;
        i = b + 1;
    }
    return o;
}

//------------------------------------------------------------
//Func : http_str
//  in: o — an object; k; d — default
// out: its string member, or d
//------------------------------------------------------------
std::string http_str(const qml_json_t * o, const char * k, const std::string & d)
{
    const qml_json_t * v = o ? o->get(k) : nullptr;
    return v && v->kind == qml_json_t::STR ? v->str : d;
}

//------------------------------------------------------------
//Func : http_has
//  in: o — an array of strings (or NULL); s
// out: true when s is in it
//------------------------------------------------------------
bool http_has(const qml_json_t * o, const std::string & s)
{
    if (!o || o->kind != qml_json_t::ARR)
        return false;
    for (const auto & x : o->arr)
        if (x.kind == qml_json_t::STR && x.str == s)
            return true;
    return false;
}

//------------------------------------------------------------
//Func : http_call
//one call of a kind-http tool (the flow of the file's header comment)
//  in: srv — the server's configuration (base_url, key_file, timeout); tool — the tool's object; args; text, is_error, err, files (out)
// out: QML_OK (text / is_error set), QML_ERR_IO (err set)
//------------------------------------------------------------
qml_status_t http_call(const qml_mcp_server_cfg_t & srv, const qml_json_t & tool, const std::string & args_text, std::string * text, bool * is_error,
                       std::string * err, std::vector<qml_mcp_file_t> * files)
{
    const auto t0 = std::chrono::steady_clock::now();
    qml_json_t args;
    std::string pe;
    if (!qml_json_parse(args_text.empty() ? "{}" : args_text.data(), args_text.empty() ? 2 : args_text.size(), &args, &pe) || args.kind != qml_json_t::OBJ)
    {
        *is_error = true, *text = "arguments: a JSON object";
        return QML_OK;
    }
    const std::string base = http_str(&srv.http, "base_url", "");
    std::string key;
    if (const std::string kf = http_str(&srv.http, "key_file", ""); !kf.empty())
    {
        std::ifstream f(kf);
        std::getline(f, key);
        while (!key.empty() && (key.back() == '\r' || key.back() == ' '))
            key.pop_back();
    }
    const qml_json_t * rq = tool.get("request"), * pl = tool.get("poll"), * rs = tool.get("result"), * cu = tool.get("cleanup");
    // the request: the mapped fields
    std::vector<std::pair<std::string, std::string>> fields;
    if (const qml_json_t * mp = rq ? rq->get("map") : nullptr; mp && mp->kind == qml_json_t::OBJ)
        for (const auto & kv : mp->obj)
        {
            bool ok = true;
            std::string v;
            if (kv.second.kind == qml_json_t::STR)
                v = http_fill(kv.second.str, args, "", &ok);
            else if (kv.second.kind == qml_json_t::ARR)
            {
                bool any = false;
                for (const auto & t : kv.second.arr)
                {
                    bool o2 = true;
                    const std::string part = t.kind == qml_json_t::STR ? http_fill(t.str, args, "", &o2) : "";
                    if (o2 && !part.empty())
                        v += (any ? "\n\n" : "") + part, any = true;
                }
                ok = any;
            }
            if (ok && !v.empty())
                fields.emplace_back(kv.first, v);
        }
    std::string body, type;
    if (http_str(rq, "body", "json") == "multipart")
    {
        const std::string bd = "qml" + std::to_string(QML_CAST(long long, std::chrono::steady_clock::now().time_since_epoch().count()));
        for (const auto & f : fields)
            body += "--" + bd + "\r\nContent-Disposition: form-data; name=\"" + f.first + "\"\r\n\r\n" + f.second + "\r\n";
        body += "--" + bd + "--\r\n";
        type = "multipart/form-data; boundary=" + bd;
    }
    else
    {
        body = "{";
        for (size_t i = 0; i < fields.size(); i++)
        {
            body += i ? "," : "";
            qml_json_escape(body, fields[i].first.data(), fields[i].first.size());
            body += ":";
            qml_json_escape(body, fields[i].second.data(), fields[i].second.size());
        }
        body += "}";
        type = "application/json";
    }
    http_reply_t r;
    if (!http_do(base, http_str(rq, "method", "POST"), http_str(rq, "path", "/"), type, body, key, 60000, &r, err))
        return QML_ERR_IO;
    qml_json_t j;
    if (r.status / 100 != 2 || !qml_json_parse(r.body.data(), r.body.size(), &j, &pe))
    {
        *is_error = true, *text = "request: HTTP " + std::to_string(r.status) + " " + r.body.substr(0, 300);
        return QML_OK;
    }
    const std::string id = http_str(&j, "id", "");
    // the job followed until done or failed (the server's timeout)
    if (pl && pl->kind == qml_json_t::OBJ)
    {
        const std::string sf = http_str(pl, "status", "status");
        const qml_json_t * done = pl->get("done"), * failed = pl->get("failed"), * ev = pl->get("every_s");
        const uint32_t every = ev && ev->kind == qml_json_t::NUM && ev->num >= 0.2 ? QML_CAST(uint32_t, ev->num * 1000) : 3000;
        bool ok = true;
        const std::string pp = http_fill(http_str(pl, "path", "/"), args, id, &ok);
        for (;;)
        {
            const std::string st = http_str(&j, sf.c_str(), "");
            if (http_has(done, st))
                break;
            if (http_has(failed, st))
            {
                const qml_json_t * e = j.get("error");
                *is_error = true, *text = "failed: " + (e ? (e->kind == qml_json_t::OBJ ? http_str(e, "message", qml_json_dump(*e)) : qml_json_dump(*e)) : st);
                if (cu)
                {
                    http_reply_t x;
                    std::string xe;
                    http_do(base, http_str(cu, "method", "DELETE"), http_fill(http_str(cu, "path", "/"), args, id, &ok), "", "", key, 30000, &x, &xe);
                }
                return QML_OK;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(srv.timeout_ms))
            {
                *is_error = true, *text = "not done after " + std::to_string(srv.timeout_ms / 1000) + " s (job " + id + ")";
                return QML_OK;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(every));
            if (!http_do(base, "GET", pp, "", "", key, 60000, &r, err))
                return QML_ERR_IO;
            if (r.status / 100 != 2 || !qml_json_parse(r.body.data(), r.body.size(), &j, &pe))
            {
                *is_error = true, *text = "poll: HTTP " + std::to_string(r.status) + " " + r.body.substr(0, 300);
                return QML_OK;
            }
        }
    }
    // the result as a file, then the job deleted
    std::string made;
    if (rs && rs->kind == qml_json_t::OBJ)
    {
        bool ok = true;
        if (!http_do(base, "GET", http_fill(http_str(rs, "path", "/"), args, id, &ok), "", "", key, 300000, &r, err))
            return QML_ERR_IO;
        if (r.status / 100 != 2 || r.body.empty())
        {
            *is_error = true, *text = "result: HTTP " + std::to_string(r.status);
            return QML_OK;
        }
        qml_mcp_file_t f;
        f.mime = http_str(rs, "mime", "application/octet-stream");
        const size_t sl = f.mime.find('/');
        f.name = srv.name + "-" + (id.size() > 8 ? id.substr(id.size() - 8) : id) + "." + (sl == std::string::npos ? std::string("bin") : f.mime.substr(sl + 1));
        f.data.swap(r.body);
        made = f.name + " (" + f.mime + ", " + std::to_string(f.data.size()) + " bytes)";
        if (files)
            files->push_back(std::move(f));
    }
    if (cu && cu->kind == qml_json_t::OBJ)
    {
        bool ok = true;
        http_reply_t x;
        std::string xe;
        http_do(base, http_str(cu, "method", "DELETE"), http_fill(http_str(cu, "path", "/"), args, id, &ok), "", "", key, 30000, &x, &xe);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char b[64];
    snprintf(b, sizeof b, "%.0f", s);
    // the job's last state (size, seconds and the like) for the model, without its long text fields
    std::string st = "{";
    for (const auto & kv : j.obj)
        if ((kv.second.kind == qml_json_t::STR && kv.second.str.size() <= 64) || kv.second.kind == qml_json_t::NUM)
        {
            st += st.size() > 1 ? "," : "";
            qml_json_escape(st, kv.first.data(), kv.first.size());
            st += ":" + qml_json_dump(kv.second);
        }
    st += "}";
    *text = "done in " + std::string(b) + " s" + (made.empty() ? "" : ": made " + made) + "; " + st;
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_mcp_config_parse
//  in: json, n; out (out); err (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_mcp_config_parse(const char * json, size_t n, std::vector<qml_mcp_server_cfg_t> * out, std::string * err)
{
    out->clear();
    qml_json_t j;
    std::string pe;
    if (!qml_json_parse(json, n, &j, &pe) || j.kind != qml_json_t::OBJ)
    {
        *err = "mcp config: a JSON object required (" + pe + ")";
        return QML_ERR_INVALID_ARG;
    }
    const qml_json_t * ss = j.get("servers");
    if (!ss || ss->kind != qml_json_t::ARR)
    {
        *err = "mcp config: \"servers\" array required";
        return QML_ERR_INVALID_ARG;
    }
    for (const auto & s : ss->arr)
    {
        qml_mcp_server_cfg_t c;
        const qml_json_t * nm = s.get("name");
        const qml_json_t * cmd = s.get("command");
        if (!nm || nm->kind != qml_json_t::STR || nm->str.empty() || nm->str.size() > 32 ||
            nm->str.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-") != std::string::npos)
        {
            *err = "mcp config: each server needs a name of [A-Za-z0-9-], at most 32 characters";
            return QML_ERR_INVALID_ARG;
        }
        c.name = nm->str;
        if (const qml_json_t * kd = s.get("kind"); kd && kd->kind == qml_json_t::STR && kd->str == "http")
        {
            // a REST tool: base_url and tools, each with a name, an input_schema and a request
            const qml_json_t * tl = s.get("tools");
            if (http_str(&s, "base_url", "").compare(0, 7, "http://") != 0 || !tl || tl->kind != qml_json_t::ARR || tl->arr.empty())
            {
                *err = "mcp config: " + c.name + ": kind http needs base_url (http://) and a tools array";
                return QML_ERR_INVALID_ARG;
            }
            for (const auto & t : tl->arr)
                if (http_str(&t, "name", "").empty() || !t.get("input_schema") || !t.get("request"))
                {
                    *err = "mcp config: " + c.name + ": each tool needs name, input_schema and request";
                    return QML_ERR_INVALID_ARG;
                }
            c.kind = "http", c.http = s;
        }
        else if (kd && kd->kind == qml_json_t::STR && kd->str == "mcp-http")
        {
            // a remote MCP server: url, optional key_file and extra headers (names of token characters, values without line breaks)
            net_url_t u;
            c.kind = "mcp-http", c.url = http_str(&s, "url", ""), c.key_file = http_str(&s, "key_file", "");
            if (!net_parse_url(c.url, &u))
            {
                *err = "mcp config: " + c.name + ": kind mcp-http needs url (http:// or https://)";
                return QML_ERR_INVALID_ARG;
            }
            if (const qml_json_t * hs = s.get("headers"))
            {
                if (hs->kind != qml_json_t::OBJ)
                {
                    *err = "mcp config: " + c.name + ": headers must be an object of strings";
                    return QML_ERR_INVALID_ARG;
                }
                for (const auto & kv : hs->obj)
                {
                    if (kv.second.kind != qml_json_t::STR || kv.first.empty() ||
                        kv.first.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != std::string::npos ||
                        kv.second.str.find_first_of("\r\n") != std::string::npos)
                    {
                        *err = "mcp config: " + c.name + ": header " + kv.first + ": a name of [A-Za-z0-9-_] and a value without line breaks";
                        return QML_ERR_INVALID_ARG;
                    }
                    c.headers.emplace_back(kv.first, kv.second.str);
                }
            }
        }
        else if (!cmd || cmd->kind != qml_json_t::ARR || cmd->arr.empty())
        {
            *err = "mcp config: " + c.name + ": \"command\" array required";
            return QML_ERR_INVALID_ARG;
        }
        for (const auto & a : (c.kind.empty() ? cmd->arr : std::vector<qml_json_t>()))
        {
            if (a.kind != qml_json_t::STR)
            {
                *err = "mcp config: " + c.name + ": command items must be strings";
                return QML_ERR_INVALID_ARG;
            }
            c.argv.push_back(a.str);
        }
        if (const qml_json_t * ev = s.get("env"))
            if (ev->kind == qml_json_t::OBJ)
                for (const auto & kv : ev->obj)
                    if (kv.second.kind == qml_json_t::STR)
                        c.env.emplace_back(kv.first, kv.second.str);
        if (const qml_json_t * t = s.get("timeout_s"))
            if (t->kind == qml_json_t::NUM && t->num >= 1 && t->num <= 3600)
                c.timeout_ms = QML_CAST(uint32_t, t->num * 1000);
        if (const qml_json_t * m = s.get("max_result_bytes"))
            if (m->kind == qml_json_t::NUM && m->num >= 256 && m->num <= (1 << 24))
                c.max_result_bytes = QML_CAST(uint32_t, m->num);
        for (const auto & o : *out)
            if (o.name == c.name)
            {
                *err = "mcp config: duplicate server " + c.name;
                return QML_ERR_INVALID_ARG;
            }
        out->push_back(c);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_mcp_open
//  in: cfg; out (out)
// out: QML_OK
//------------------------------------------------------------
qml_status_t qml_mcp_open(const std::vector<qml_mcp_server_cfg_t> & cfg, qml_mcp_t ** out)
{
    // a child that dies while we write must not kill the server with SIGPIPE
    signal(SIGPIPE, SIG_IGN);
    qml_mcp * m = new qml_mcp;
    for (const auto & c : cfg)
    {
        if (c.kind == "http")
        {
            // its tools run in this process (qml_mcp_add_local), each call through http_call
            for (const auto & t : c.http.get("tools")->arr)
            {
                qml_mcp_tool_t tool;
                tool.provider = c.name, tool.name = http_str(&t, "name", ""), tool.exposed = qml_tool_norm_name(c.name, tool.name);
                tool.description = http_str(&t, "description", "");
                tool.schema = *t.get("input_schema");
                if (const qml_json_t * an = t.get("annotations"))
                    tool.annotations = *an;
                const qml_mcp_server_cfg_t sc = c;
                const qml_json_t tj = t;
                m->locals.emplace_back(tool, [sc, tj](const std::string & args, std::string * text, bool * is_error, std::string * err,
                                                      std::vector<qml_mcp_file_t> * files) { return http_call(sc, tj, args, text, is_error, err, files); });
            }
            qml_log(QML_LOG_INFO, "mcp", "%s: kind http, %zu tool(s) at %s", c.name.c_str(), c.http.get("tools")->arr.size(),
                    http_str(&c.http, "base_url", "").c_str());
            continue;
        }
        m->servers.push_back(std::make_unique<server_t>());
        m->servers.back()->cfg = c;
    }
    for (auto & s : m->servers)
        if (start(s.get()) != QML_OK)
            qml_log(QML_LOG_WARN, "mcp", "%s", qml_last_error_detail());
    *out = m;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_mcp_close
//  in: m
// out: none
//------------------------------------------------------------
void qml_mcp_close(qml_mcp_t * m)
{
    if (!m)
        return;
    for (auto & s : m->servers)
    {
        std::unique_lock<std::mutex> lk(s->mu);
        stop_locked(s.get(), lk);
    }
    delete m;
}

//------------------------------------------------------------
//Func : qml_mcp_catalog
//without waiting: the last listed tools of each server (a server that stopped is started again,
//and a changed list read again, by its next call)
//  in: m
// out: tools
//------------------------------------------------------------
std::vector<qml_mcp_tool_t> qml_mcp_catalog(qml_mcp_t * m)
{
    std::vector<qml_mcp_tool_t> v;
    if (!m)
        return v;
    for (const auto & l : m->locals)
        v.push_back(l.first);
    for (auto & s : m->servers)
    {
        std::lock_guard<std::mutex> g(s->mu);
        for (const qml_mcp_tool_t & t : s->tools)
        {
            bool local = false;                            // a local tool of the same name takes its place
            for (const auto & l : m->locals)
                local = local || l.first.exposed == t.exposed;
            if (!local)
                v.push_back(t);
        }
    }
    return v;
}

//------------------------------------------------------------
//Func : qml_mcp_add_local
//  in: m; tool; fn
// out: status
//------------------------------------------------------------
qml_status_t qml_mcp_add_local(qml_mcp_t * m, const qml_mcp_tool_t & tool, qml_mcp_local_fn fn)
{
    if (!m || tool.exposed.empty() || !fn)
        return QML_ERR_INVALID_ARG;
    m->locals.emplace_back(tool, std::move(fn));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_mcp_call
//  in: m; exposed; args; text (out); is_error (out); err (out); files (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_mcp_call(qml_mcp_t * m, const std::string & exposed, const std::string & args, std::string * text, bool * is_error,
                          std::string * err, std::vector<qml_mcp_file_t> * files, const std::function<bool()> & stopped)
{
    text->clear();
    if (files)
        files->clear();
    *is_error = false;
    server_t * srv = nullptr;
    std::string tool;
    if (!m)
    {
        *err = "no tool servers";
        return QML_ERR_NOT_FOUND;
    }
    for (const auto & l : m->locals)
        if (l.first.exposed == exposed)
            return l.second(args, text, is_error, err, files);
    for (auto & s : m->servers)
    {
        std::lock_guard<std::mutex> g(s->mu);
        for (const auto & t : s->tools)
            if (t.exposed == exposed)
            {
                srv = s.get();
                tool = t.name;
            }
    }
    if (!srv)
    {
        *err = "no such tool";
        return QML_ERR_NOT_FOUND;
    }
    qml_status_t r = ensure(srv);
    if (r != QML_OK)
    {
        *err = qml_last_error_detail();
        return QML_ERR_IO;
    }
    std::string params = "{\"name\":";
    qml_json_escape(params, tool.data(), tool.size());
    params += ",\"arguments\":" + (args.empty() ? std::string("{}") : args) + "}";
    qml_json_t res;
    bool again = false;
    r = request(srv, "tools/call", params, srv->cfg.timeout_ms, &res, err, &stopped, &again);
    if (r != QML_OK && again && ensure(srv) == QML_OK)         // it waited behind a call the server was stopped for
        r = request(srv, "tools/call", params, srv->cfg.timeout_ms, &res, err, &stopped);
    if (r != QML_OK)
        return r;
    if (const qml_json_t * ie = res.get("isError"))
        *is_error = ie->kind == qml_json_t::BOOL && ie->b;
    if (const qml_json_t * content = res.get("content"))
        if (content->kind == qml_json_t::ARR)
            for (const auto & part : content->arr)
            {
                const qml_json_t * ty = part.get("type");
                const qml_json_t * tx = part.get("text");
                const qml_json_t * rs = part.get("resource");
                const qml_json_t * data = ty && ty->kind == qml_json_t::STR && ty->str == "image" ? part.get("data")
                                          : rs && rs->kind == qml_json_t::OBJ ? rs->get("blob") : nullptr;
                const qml_json_t * mt = rs && rs->kind == qml_json_t::OBJ ? rs->get("mimeType") : part.get("mimeType");
                if (ty && ty->kind == qml_json_t::STR && ty->str == "text" && tx && tx->kind == qml_json_t::STR)
                    *text += (text->empty() ? "" : "\n") + tx->str;
                else if (files && data && data->kind == qml_json_t::STR && mt && mt->kind == qml_json_t::STR)
                {
                    // a file of the result (image, or a resource's blob): its name from the resource URI's last part
                    qml_mcp_file_t f;
                    f.mime = mt->str, f.b64 = data->str;
                    const qml_json_t * uri = rs && rs->kind == qml_json_t::OBJ ? rs->get("uri") : nullptr;
                    if (uri && uri->kind == qml_json_t::STR && uri->str.find_last_of('/') + 1 < uri->str.size())
                        f.name = uri->str.substr(uri->str.find_last_of('/') + 1);
                    else
                    {
                        const size_t sl = f.mime.find('/');
                        f.name = "image-" + std::to_string(files->size() + 1) + "." + (sl == std::string::npos ? std::string("bin") : f.mime.substr(sl + 1));
                    }
                    files->push_back(std::move(f));
                }
                else if (ty && ty->kind == qml_json_t::STR)
                    *text += (text->empty() ? "" : "\n") + std::string("[") + ty->str + " content omitted]";
            }
    if (text->empty())
        if (const qml_json_t * sc = res.get("structuredContent"))
            *text = qml_json_dump(*sc);
    if (text->size() > srv->cfg.max_result_bytes)
    {
        size_t cut = srv->cfg.max_result_bytes;
        while (cut > 0 && (QML_CAST(unsigned char, (*text)[cut]) & 0xC0) == 0x80)
            cut--;                                             // not inside a UTF-8 sequence
        text->resize(cut);
        *text += "\n[result cut at " + std::to_string(srv->cfg.max_result_bytes) + " bytes]";
    }
    return QML_OK;
}
