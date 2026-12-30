// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// cli/qml_cli_main.cpp — qml_cli: a chat with a model on the console, without the server
//
// The engine is made as qml_serve makes it (the same options, names and meanings, a subset of them) and one session holds the
// conversation: each line typed is a user turn, the answer streams as it is drawn. The session stays in --store like a
// server session. Sampling of every turn: the values given (--temp --top-p --top-k --min-p --repeat-penalty --seed, the
// names of llama-cli), else the model's recommended ones (GGUF general.sampling.*), else OpenAI's defaults, as
// qml_serve uses for a request that names none. Ctrl-C stops an answer (the turn is kept); Ctrl-D (end of input) ends.
// qml_cli --help lists the options. The engine logs warnings and errors only (QML_LOG_LEVEL 2) unless QML_LOG_LEVEL is set;
// notes that third-party code prints while the model loads (the chat template's) are left out. --log-file F: the engine's
// log (info and up) to F, the screen keeps qml_cli's own lines.
// --server URL: no model of its own; each turn goes to a running qml_serve (or another
// OpenAI-compatible server) as /v1/chat/completions with the whole conversation, streamed; --api-key-file F:
// the key sent as a bearer token, the first line of F.

#include "qml/qml.h"
#include "qml/qml_engine.h"
#include "qml/qml_model.h"
#include "qml/qml_platform.h"
#include "model/tokenizer/qml_chat_spec.h"
#include "common/qml_json.h"

#include <ctime>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <fcntl.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#include <sys/stat.h>
#include <vector>
#include <unistd.h>

namespace
{
std::atomic<bool> g_stop_answer { false };   // Ctrl-C while an answer streams
std::atomic<bool> g_in_answer { false };
FILE * g_screen = stderr;                    // the start screen, the answer statistics and errors (stderr, or the
                                             // terminal's own copy of it when --log-file takes stderr)

//------------------------------------------------------------
//Func : on_sigint
//  in: signal number
// out: an answer streaming stops; at the prompt the program ends
//------------------------------------------------------------
void on_sigint(int)
{
    if (g_in_answer.load())
        g_stop_answer.store(true);
    else
        _exit(0);
}

int on_token(void *, int32_t, const char * piece, size_t len);

//------------------------------------------------------------
//Type : out_t — one answer on its way to the terminal (on_token, out_finish): the reasoning is counted, not shown; control
//tokens' text (<|...|>) is left out; only whole UTF-8 characters and no control characters reach the terminal
//------------------------------------------------------------
struct out_t
{
    std::string buf;        // text not yet decided (a marker may begin at its end)
    std::string utf;        // bytes of a UTF-8 character not yet whole
    bool        reason = false;
    uint32_t    n_reason = 0;
    bool        shown = false;   // the reasoning status line is on the screen
};
out_t g_out;
// the reasoning markers of the model's chat format (qml_chat_reasoning_of, as qml_serve reads them); harmony's channels always
std::vector<std::string> g_open = { "<think>", "<|channel|>analysis" }, g_close = { "</think>", "<|channel|>final<|message|>" };

//------------------------------------------------------------
//Func : write_safe
//text to stdout: whole UTF-8 characters only (the tail of one cut by a token boundary waits for the next piece; a
//terminal shown a lone part of one draws other characters), invalid bytes as U+FFFD, control characters (C0 but newline and
//tab, DEL, C1) left out: a model's ESC or CSI must not drive the terminal
//  in: t — text; n — bytes
// out: none
//------------------------------------------------------------
void write_safe(const char * t, size_t n)
{
    std::string in = g_out.utf + std::string(t, n), o;
    g_out.utf.clear();
    for (size_t i = 0; i < in.size();)
    {
        const uint8_t c = QML_CAST(uint8_t, in[i]);
        if (c < 0x80)
        {
            if (c >= 0x20 || c == '\n' || c == '\t')
                if (c != 0x7F)
                    o += QML_CAST(char, c);
            i++;
            continue;
        }
        const size_t k = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (!k)
        {
            o += "\xef\xbf\xbd";
            i++;
            continue;
        }
        if (i + k > in.size())
        {
            g_out.utf = in.substr(i);                          // the rest of the character comes with the next piece
            break;
        }
        bool ok = true;
        for (size_t q = 1; q < k; q++)
            ok = ok && (QML_CAST(uint8_t, in[i + q]) & 0xC0) == 0x80;
        uint32_t cp = c & (k == 2 ? 0x1F : k == 3 ? 0x0F : 0x07);
        for (size_t q = 1; ok && q < k; q++)
            cp = (cp << 6) | (QML_CAST(uint8_t, in[i + q]) & 0x3F);
        if (!ok)
        {
            o += "\xef\xbf\xbd";
            i++;
            continue;
        }
        if (!(cp >= 0x80 && cp <= 0x9F))                       // C1 controls (CSI 0x9B ...)
            o.append(in, i, k);
        i += k;
    }
    if (!o.empty())
    {
        fwrite(o.data(), 1, o.size(), stdout);
        fflush(stdout);
    }
}

//------------------------------------------------------------
//Func : reason_status
//the one status line while the model reasons: rewritten in place, cleared when the answer starts
//  in: done — true: clear it
// out: none
//------------------------------------------------------------
void reason_status(bool done)
{
    if (done)
    {
        if (g_out.shown)
            fputs("\r\x1b[2K", stdout);
        g_out.shown = false;
    }
    else
    {
        fprintf(stdout, "\r\x1b[2K\x1b[2m(thinking: %u tokens)\x1b[0m", g_out.n_reason);
        g_out.shown = true;
    }
    fflush(stdout);
}

//------------------------------------------------------------
//Func : out_drain
//the decided part of the buffer: reasoning markers switch the state, control tokens' text is dropped, the answer is written
//  in: last — true: the answer ended, nothing waits for a marker
// out: none
//------------------------------------------------------------
void out_drain(bool last)
{
    const size_t hold = last ? 0 : 32;                         // the longest marker, less a byte
    for (;;)
    {
        std::string & b = g_out.buf;
        if (g_out.reason)
        {
            size_t at = std::string::npos, ml = 0;
            for (const std::string & m : g_close)
                if (size_t p = b.find(m); p != std::string::npos && p < at)
                    at = p, ml = m.size();
            if (at == std::string::npos)
            {
                if (b.size() > hold)
                    b.erase(0, b.size() - hold);
                return;
            }
            b.erase(0, at + ml);
            g_out.reason = false;
            reason_status(true);
            continue;
        }
        size_t at = std::string::npos, ml = 0;
        for (const std::string & m : g_open)
            if (size_t p = b.find(m); p != std::string::npos && p < at)
                at = p, ml = m.size();
        // control tokens' text (<|im_end|>, <|end|>, <|start|>assistant ...) up to there is not shown
        const size_t upto = at != std::string::npos ? at : b.size() > hold ? b.size() - hold : 0;
        std::string t = b.substr(0, upto);
        for (size_t p; (p = t.find("<|")) != std::string::npos;)
        {
            const size_t e = t.find("|>", p + 2);
            if (e == std::string::npos)
                break;
            t.erase(p, e + 2 - p);
        }
        write_safe(t.data(), t.size());
        b.erase(0, upto);
        if (at == std::string::npos)
            return;
        b.erase(0, ml);
        g_out.reason = true;
        reason_status(false);
    }
}

//------------------------------------------------------------
//Func : out_start / out_finish
//an answer begins (in the reasoning when the template opens it) / ends (what waited is written, the status cleared)
//------------------------------------------------------------
void out_start(int in_reasoning)
{
    g_out = out_t{};
    g_out.reason = in_reasoning != 0;
    if (g_out.reason)
        reason_status(false);
}
void out_finish()
{
    out_drain(true);
    write_safe("", 0);
    g_out.utf.clear();
    reason_status(true);
}

//------------------------------------------------------------
//Func : on_token
//  in: user (unused); token id; piece, len — the token's text
// out: 0 = continue, -1 = stop (Ctrl-C)
//------------------------------------------------------------
int on_token(void *, int32_t, const char * piece, size_t len)
{
    if (g_out.reason)
    {
        g_out.n_reason++;
        if (g_out.n_reason % 16 == 0)
            reason_status(false);
    }
    g_out.buf.append(piece, len);
    out_drain(false);
    return g_stop_answer.load() ? -1 : 0;
}

//------------------------------------------------------------
//Func : usage
//  in: prog — argv[0]
// out: 2
//------------------------------------------------------------
int usage(const char * prog)
{
    fprintf(stderr,
            "usage: %s --model M.gguf|HF_DIR --store DIR [options]\n"
            "       %s --server URL [--api-key-file F] [--system TEXT] [--n-predict N] [--think on|off] [sampling]\n"
            "a chat with a model on the console, without the server. Each line is a user turn of one conversation;\n"
            "Ctrl-C stops an answer (the turn is kept), Ctrl-D ends. The conversation is kept in --store.\n"
            "The engine logs warnings and errors on the screen (QML_LOG_LEVEL=1 for its info lines too), or all to --log-file.\n"
            "\n"
            "model and engine (as qml_serve's options of the same names):\n"
            "  --model M.gguf|HF_DIR       the model: a GGUF file or a Hugging Face folder (required)\n"
            "  --store DIR                 the session store, made when missing (required)\n"
            "  --ctx N                     context length of the session (the model's trained length)\n"
            "  --system TEXT               system text of the session (none)\n"
            "  --n-predict N               tokens per answer at most; 0 or -1 = until the end of the turn (0)\n"
            "  --gpus N                    GPUs the model's layers are split over (1)\n"
            "  --mtp-tokens N              tokens the model's own MTP layer proposes per step (0 = off; 1: Qwen4) (0)\n"
            "  --expert-host on|off|lend|hybrid  MoE experts in host memory, copied in per step: models larger than the GPU;\n"
            "                              hybrid: experts and n-gram tables placed within a host memory budget (off)\n"
            "  --ple-host on|off|file      per-layer embedding tables in host memory, or read from the model file (off)\n"
            "  --embed-model F|none        embedding model of RIG (bge-m3-f16.gguf next to the model); none = RIG off\n"
            "  --date-line on|off          today's date in the system text of models whose template has none (on)\n"
            "  --chat-template-file F      a Jinja chat template in place of the model's own\n"
            "  --log-file F                the engine's log (info and up) appended to F; the screen keeps qml_cli's lines\n"
            "  --block-char-china on|off   no Han ideographs or kana in the answers (Korean without Hanzi / Hanja) (on)\n"
            "  --block-char-other on|off   no letters of other scripts (Cyrillic, Arabic, Thai, ...) in the answers (on)\n"
            "\n"
            "  --think on|off              the model reasons before it answers (its template's enable_thinking); shown as a\n"
            "                              count, not as text (off)\n"
            "\n"
            "sampling of every answer (unset: the model's recommended value, else OpenAI's default):\n"
            "  --temp T                    temperature, 0 = greedy (the same answer every time) .. 2\n"
            "  --top-p P                   keep the most likely tokens up to probability P (0 < P <= 1; 1 = off)\n"
            "  --top-k K                   keep the K most likely tokens (0 = off .. 1000)\n"
            "  --min-p P                   drop tokens below P x the most likely one's probability (0 = off .. 1)\n"
            "  --repeat-penalty R          lower the tokens already in the conversation (1 = off .. 2)\n"
            "  --seed N                    random seed: the same seed and input give the same answer (from the clock)\n"
            "\n"
            "a running server instead of a model of its own (the model is not loaded again):\n"
            "  --server URL                http(s)://HOST:PORT of a running qml_serve or another OpenAI-compatible server;\n"
            "                              each turn is sent to /v1/chat/completions with the whole conversation (streamed).\n"
            "                              With it --model / --store and the engine options above are not used; --system,\n"
            "                              --n-predict, --think and the sampling options go into each request\n"
            "  --api-key-file F            the server's API key (the first line of F), sent as a bearer token\n"
            "\n"
            "example (a model larger than the GPU):\n"
            "  %s --model Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --store /tmp/chat --ctx 8192 --expert-host on --ple-host file\n"
            "example (a running server):\n"
            "  %s --server http://127.0.0.1:8080 --api-key-file key.txt\n",
            prog, prog, prog, prog);
    return 2;
}

//------------------------------------------------------------
//Func : model_meta
//  in: e — engine; key — metadata key; v (out)
// out: true when the model has the key as a number
//------------------------------------------------------------
bool model_meta(qml_engine_t * e, const char * key, double * v)
{
    const qml_model_base_t * m = qml_engine_model(e);
    char b[64];
    return m && m->ops->get_meta_str && m->ops->get_meta_str(QML_CONST_CAST(qml_model_base_t *, m), key, b, sizeof b) == QML_OK &&
           sscanf(b, "%lf", v) == 1;
}

//------------------------------------------------------------
//Func : number
//  in: o — option name; v — its value; lo, hi — range; out (out)
// out: true when v is a number in [lo, hi]; else a message and false
//------------------------------------------------------------
bool number(const std::string & o, const char * v, double lo, double hi, double * out)
{
    char * end = nullptr;
    errno = 0;
    const double d = strtod(v, &end);
    if (errno || end == v || *end || d < lo || d > hi)
    {
        fprintf(stderr, "qml_cli: %s: a number in %g..%g, not %s\n", o.c_str(), lo, hi, v);
        return false;
    }
    *out = d;
    return true;
}

// the web UI's mark (ui/web/index.html, the favicon SVG: white wings on a blue rounded square, the lower wings 60%
// white) on a 28 x 28 grid: ' ' outside, 'b' blue, 'w' white, 'l' light (made by rasterizing that SVG)
const char * const k_mark[28] = {
    "    bbbbbbbbbbbbbbbbbbbb    ", "   bbbbbbbbbbbbbbbbbbbbbb   ", "  bbbbbbbbbbbbbbbbbbbbbbbb  ", " bbbbbbbbbbbbbbbbbbbbbbbbbb ",
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbb", "bbbbbbbbbbbbbbbbbbbbbbbbbbbb", "bbbbbwwwwbbbbbbbbbbwwwwbbbbb", "bbbbbwwwwwbbbbbbbbwwwwwbbbbb",
    "bbbbbwwwwwwbbbbbbwwwwwwbbbbb", "bbbbbwwwwwwwbbbbwwwwwwwbbbbb", "bbbbbwwwwwwwbwwbwwwwwwwbbbbb", "bbbbbbwwwwwwwwwwwwwwwwbbbbbb",
    "bbbbbbbwwwwwwwwwwwwwwbbbbbbb", "bbbbbbbbbbbbbwwbbbbbbbbbbbbb", "bbbbbbbbbbbbbwwbbbbbbbbbbbbb", "bbbbbbbbbllllwwllllbbbbbbbbb",
    "bbbbbbbblllllwwlllllbbbbbbbb", "bbbbbbbllllllwwllllllbbbbbbb", "bbbbbbbllllllwwllllllbbbbbbb", "bbbbbbblllllbwwblllllbbbbbbb",
    "bbbbbbbblllbbbbbblllbbbbbbbb", "bbbbbbbbbbbbbbbbbbbbbbbbbbbb", "bbbbbbbbbbbbbbbbbbbbbbbbbbbb", "bbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    " bbbbbbbbbbbbbbbbbbbbbbbbbb ", "  bbbbbbbbbbbbbbbbbbbbbbbb  ", "   bbbbbbbbbbbbbbbbbbbbbb   ", "    bbbbbbbbbbbbbbbbbbbb    ",
};

//------------------------------------------------------------
//Func : mark_rgb
//  in: c — a k_mark cell
// out: its colour of the 256 (27 near the web UI's #2f5bea, 231 white, 147 white 60% over the blue)
//------------------------------------------------------------
const char * mark_rgb(char c)
{
    return c == 'w' ? "231" : c == 'l' ? "147" : "27";              // 256 colours (most consoles, Windows 10 conhost too)
}

//------------------------------------------------------------
//Func : mark_line
//  in: r — text row 0..13 (two grid rows each, the upper as the cell's ink, the lower as its ground)
// out: the row in half blocks with 256 colours
//------------------------------------------------------------
std::string mark_line(int r)
{
    std::string o;
    for (int i = 0; i < 28; i++)
    {
        const char t = k_mark[2 * r][i], b = k_mark[2 * r + 1][i];
        if (t == ' ' && b == ' ')
            o += "\x1b[0m ";
        else if (t == ' ')
            o += std::string("\x1b[0m\x1b[38;5;") + mark_rgb(b) + "m\xe2\x96\x84";    // lower half block
        else if (b == ' ')
            o += std::string("\x1b[0m\x1b[38;5;") + mark_rgb(t) + "m\xe2\x96\x80";    // upper half block
        else
            o += std::string("\x1b[38;5;") + mark_rgb(t) + ";48;5;" + mark_rgb(b) + "m\xe2\x96\x80";
    }
    return o + "\x1b[0m";
}

//------------------------------------------------------------
//Func : start_screen
//  in: lines — the text beside the mark; colour — 1: a terminal (the mark in colour), 0: the text alone
// out: the start screen on stderr
//------------------------------------------------------------
void start_screen(const std::vector<std::string> & lines, int colour)
{
    const size_t n = colour ? std::max<size_t>(14, lines.size()) : lines.size();
    for (size_t r = 0; r < n; r++)
    {
        const std::string t = r < lines.size() ? lines[r] : std::string();
        if (colour)
            fprintf(g_screen, "%s  %s\n", r < 14 ? mark_line(QML_CAST(int, r)).c_str() : std::string(28, ' ').c_str(), t.c_str());
        else
            fprintf(g_screen, "%s\n", t.c_str());
    }
}

//------------------------------------------------------------
//Type : conn_t — one HTTP connection of --server (plain TCP, or TLS for https)
//------------------------------------------------------------
struct conn_t
{
    int       fd = -1;
    SSL_CTX * ctx = nullptr;
    SSL *     ssl = nullptr;
};

//------------------------------------------------------------
//Func : conn_close
//  in: c
// out: none
//------------------------------------------------------------
void conn_close(conn_t & c)
{
    if (c.ssl)
        SSL_free(c.ssl);
    if (c.ctx)
        SSL_CTX_free(c.ctx);
    if (c.fd >= 0)
        close(c.fd);
    c = conn_t{};
}

//------------------------------------------------------------
//Type : url_t — --server's parts
//------------------------------------------------------------
struct url_t
{
    bool        tls = false;
    std::string host, port, base;   // base: the path before /v1 ("" for the root)
};

//------------------------------------------------------------
//Func : url_parse
//  in: u — http://HOST[:PORT][/PATH] or https://...; out (out)
// out: true when it is one
//------------------------------------------------------------
bool url_parse(const std::string & u, url_t * out)
{
    size_t p = 0;
    if (u.compare(0, 7, "http://") == 0)
        p = 7, out->tls = false;
    else if (u.compare(0, 8, "https://") == 0)
        p = 8, out->tls = true;
    else
        return false;
    const size_t slash = u.find('/', p);
    std::string hp = u.substr(p, slash == std::string::npos ? std::string::npos : slash - p);
    out->base = slash == std::string::npos ? "" : u.substr(slash);
    while (!out->base.empty() && out->base.back() == '/')
        out->base.pop_back();
    if (out->base.size() >= 3 && out->base.compare(out->base.size() - 3, 3, "/v1") == 0)
        out->base.resize(out->base.size() - 3);       // a base URL as OpenAI clients take it (.../v1)
    const size_t colon = hp.rfind(':');
    if (colon != std::string::npos && hp.find(']') == std::string::npos ? true : colon != std::string::npos && colon > hp.find(']'))
        out->host = hp.substr(0, colon), out->port = hp.substr(colon + 1);
    else
        out->host = hp, out->port = out->tls ? "443" : "80";
    if (out->host.size() > 2 && out->host.front() == '[' && out->host.back() == ']')
        out->host = out->host.substr(1, out->host.size() - 2);
    return !out->host.empty() && !out->port.empty();
}

//------------------------------------------------------------
//Func : conn_open
//  in: u; c (out); err (out)
// out: true when connected (TLS: the certificate checked against the system's trusted roots and the host name)
//------------------------------------------------------------
bool conn_open(const url_t & u, conn_t & c, std::string & err)
{
    addrinfo hints{}, * ai = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(u.host.c_str(), u.port.c_str(), &hints, &ai) != 0 || !ai)
    {
        err = "cannot resolve " + u.host;
        return false;
    }
    for (addrinfo * a = ai; a && c.fd < 0; a = a->ai_next)
    {
        c.fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (c.fd >= 0 && connect(c.fd, a->ai_addr, a->ai_addrlen) != 0)
            close(c.fd), c.fd = -1;
    }
    freeaddrinfo(ai);
    if (c.fd < 0)
    {
        err = std::string("cannot connect to ") + u.host + ":" + u.port + ": " + strerror(errno);
        return false;
    }
    if (!u.tls)
        return true;
    c.ctx = SSL_CTX_new(TLS_client_method());
    if (!c.ctx || SSL_CTX_set_default_verify_paths(c.ctx) != 1 || !(c.ssl = SSL_new(c.ctx)))
    {
        err = "TLS setup failed";
        return false;
    }
    SSL_set_verify(c.ssl, SSL_VERIFY_PEER, nullptr);
    SSL_set_fd(c.ssl, c.fd);
    in6_addr a6;
    in_addr a4;
    if (inet_pton(AF_INET, u.host.c_str(), &a4) == 1 || inet_pton(AF_INET6, u.host.c_str(), &a6) == 1)
        X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(c.ssl), u.host.c_str());   // an address: the certificate's IP entry
    else
    {
        // SNI (SSL_set_tlsext_host_name, whose macro casts in the old style) and the host name the certificate must name
        SSL_ctrl(c.ssl, SSL_CTRL_SET_TLSEXT_HOSTNAME, TLSEXT_NAMETYPE_host_name, QML_CONST_CAST(char *, u.host.c_str()));
        SSL_set1_host(c.ssl, u.host.c_str());
    }
    if (SSL_connect(c.ssl) != 1)
    {
        char b[256];
        ERR_error_string_n(ERR_get_error(), b, sizeof b);
        err = std::string("TLS: ") + b;
        return false;
    }
    return true;
}

//------------------------------------------------------------
//Func : conn_write / conn_read
//  in: c; data, n / b, cap
// out: true when all was sent / bytes read (0: closed, -1: error)
//------------------------------------------------------------
bool conn_write(conn_t & c, const std::string & data)
{
    for (size_t got = 0; got < data.size();)
    {
        const long r = c.ssl ? SSL_write(c.ssl, data.data() + got, QML_CAST(int, data.size() - got)) : write(c.fd, data.data() + got, data.size() - got);
        if (r <= 0)
            return false;
        got += QML_CAST(size_t, r);
    }
    return true;
}
long conn_read(conn_t & c, char * b, size_t cap)
{
    return c.ssl ? SSL_read(c.ssl, b, QML_CAST(int, cap)) : read(c.fd, b, cap);
}

//------------------------------------------------------------
//Func : json_str
//  in: s — UTF-8 text
// out: s as a JSON string with its quotes (qml_json_escape)
//------------------------------------------------------------
std::string json_str(const std::string & s)
{
    std::string o;
    qml_json_escape(o, s.data(), s.size());
    return o;
}

//------------------------------------------------------------
//Type : reply_t — one HTTP reply as it arrives: status, headers, body (de-chunked); stream: each SSE "data:" line handed on
//------------------------------------------------------------
struct reply_t
{
    int         status = 0;
    std::string body;
    bool        chunked = false;
};

//------------------------------------------------------------
//Func : http_call
//one request on a new connection, the reply read to its end (Connection: close); on_data — each body piece as it arrives
//(after de-chunking), or null; Ctrl-C (g_stop_answer) closes the connection
//  in: u; method; path; key; body; r (out); on_data; err (out)
// out: true when a reply came (any status)
//------------------------------------------------------------
template <class F>
bool http_call(const url_t & u, const char * method, const std::string & path, const std::string & key, const std::string & body, reply_t & r,
               F on_data, std::string & err)
{
    conn_t c;
    if (!conn_open(u, c, err))
    {
        conn_close(c);
        return false;
    }
    std::string req = std::string(method) + " " + u.base + path + " HTTP/1.1\r\nHost: " + u.host + ":" + u.port +
                      "\r\nUser-Agent: qml_cli\r\nAccept: */*\r\nConnection: close\r\n";
    if (!key.empty())
        req += "Authorization: Bearer " + key + "\r\n";
    if (!body.empty())
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n" + body;
    if (!conn_write(c, req))
    {
        err = "send failed";
        conn_close(c);
        return false;
    }
    std::string raw, chunk_buf;
    bool head = true;
    size_t chunk_left = 0;
    bool chunk_size_next = true;
    char b[16384];
    for (;;)
    {
        if (!c.ssl || SSL_pending(c.ssl) == 0)
        {
            pollfd p{ c.fd, POLLIN, 0 };
            const int pr = poll(&p, 1, 100);
            if (g_stop_answer.load())
                break;                                         // Ctrl-C: the connection closed, the server stops the answer
            if (pr == 0)
                continue;
        }
        const long n = conn_read(c, b, sizeof b);
        if (n <= 0)
            break;
        std::string in(b, QML_CAST(size_t, n));
        if (head)
        {
            raw += in;
            const size_t e = raw.find("\r\n\r\n");
            if (e == std::string::npos)
                continue;
            head = false;
            const std::string h = raw.substr(0, e);
            sscanf(h.c_str(), "HTTP/%*s %d", &r.status);
            std::string low;
            for (char ch : h)
                low += QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
            r.chunked = low.find("transfer-encoding: chunked") != std::string::npos;
            in = raw.substr(e + 4);
        }
        if (!r.chunked)
        {
            r.body += in;
            on_data(in);
            continue;
        }
        chunk_buf += in;                                       // chunked: size line, data, CRLF
        for (;;)
        {
            if (chunk_size_next)
            {
                const size_t e = chunk_buf.find("\r\n");
                if (e == std::string::npos)
                    break;
                chunk_left = strtoul(chunk_buf.substr(0, e).c_str(), nullptr, 16);
                chunk_buf.erase(0, e + 2);
                chunk_size_next = false;
                if (chunk_left == 0)
                    break;
            }
            if (chunk_buf.size() < chunk_left + 2)
                break;
            const std::string d = chunk_buf.substr(0, chunk_left);
            chunk_buf.erase(0, chunk_left + 2);
            chunk_size_next = true;
            r.body += d;
            on_data(d);
        }
    }
    conn_close(c);
    if (head && !g_stop_answer.load())
    {
        err = "no reply from the server";
        return false;
    }
    return true;
}

//------------------------------------------------------------
//Func : server_error
//  in: r — a reply that is not 200
// out: its message (the OpenAI error form's message, else the body's start)
//------------------------------------------------------------
std::string server_error(const reply_t & r)
{
    qml_json_t j;
    std::string e;
    if (qml_json_parse(r.body.data(), r.body.size(), &j, &e))
    {
        const qml_json_t * er = j.get("error");
        const qml_json_t * m = er ? er->get("message") : nullptr;
        if (m && m->kind == qml_json_t::STR)
            return "HTTP " + std::to_string(r.status) + ": " + m->str;
    }
    return "HTTP " + std::to_string(r.status) + ": " + r.body.substr(0, 200);
}

//------------------------------------------------------------
//Func : run_server
//--server: the chat loop against a running server: GET /v1/models once (the model's id, and a check of the address and
//key), then each line a user turn; the whole conversation (system text, earlier turns, the line) goes to
///v1/chat/completions with stream, the answer drawn as it arrives (reasoning counted, not shown), the statistics line from
//the usage chunk and the client's clock
//  in: url, key_file, system_text, n_predict, think, sampling values (-1: not given)
// out: 0, 1 (the server could not be reached or refused), 2 (options)
//------------------------------------------------------------
int run_server(const std::string & url, const std::string & key_file, const std::string & system_text, double n_predict, const std::string & think,
               double temp, double top_p, double top_k, double min_p, double repeat, double seed)
{
    url_t u;
    if (!url_parse(url, &u))
    {
        fprintf(stderr, "qml_cli: --server %s: http://HOST:PORT or https://HOST:PORT\n", url.c_str());
        return 2;
    }
    std::string key;
    if (!key_file.empty())
    {
        FILE * f = fopen(key_file.c_str(), "r");
        char b[1024] = { 0 };
        if (!f || !fgets(b, sizeof b, f))
        {
            fprintf(stderr, "qml_cli: --api-key-file %s: %s\n", key_file.c_str(), f ? "empty" : strerror(errno));
            if (f)
                fclose(f);
            return 2;
        }
        fclose(f);
        key = b;
        while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' '))
            key.pop_back();
    }
    signal(SIGPIPE, SIG_IGN);
    reply_t r;
    std::string err, model_id;
    if (!http_call(u, "GET", "/v1/models", key, "", r, [](const std::string &) {}, err) || r.status != 200)
    {
        fprintf(stderr, "qml_cli: --server %s: %s\n", url.c_str(), err.empty() ? server_error(r).c_str() : err.c_str());
        return 1;
    }
    {
        qml_json_t j;
        std::string e;
        const qml_json_t * d = qml_json_parse(r.body.data(), r.body.size(), &j, &e) ? j.get("data") : nullptr;
        if (d && d->kind == qml_json_t::ARR && !d->arr.empty())
            if (const qml_json_t * id = d->arr[0].get("id"))
                model_id = id->kind == qml_json_t::STR ? id->str : "";
    }
    std::vector<std::string> lines = { std::string("\x1b[1mQML-ENGINE ") + QML_VERSION + "\x1b[0m  qml_cli, a chat on the console",
                                       "--server " + url + (key.empty() ? "" : "   (API key from --api-key-file)"),
                                       "model   " + (model_id.empty() ? std::string("(the server's)") : model_id),
                                       "--system " + (system_text.empty() ? std::string("none") : std::string("given")) + "   --think " + think,
                                       "Ctrl-C stops an answer, Ctrl-D ends" };
    const char * term = getenv("TERM");
    const int colour = isatty(fileno(g_screen)) && !getenv("NO_COLOR") && !(term && !strcmp(term, "dumb"));
    if (!colour)
        lines[0] = std::string("QML-ENGINE ") + QML_VERSION + "  qml_cli, a chat on the console";
    start_screen(lines, colour);
    signal(SIGINT, on_sigint);

    std::string history;                                       // the messages so far, JSON objects joined by commas
    if (!system_text.empty())
        history = "{\"role\":\"system\",\"content\":" + json_str(system_text) + "}";
    std::string line;
    for (;;)
    {
        fputs("\n> ", stdout);
        fflush(stdout);
        if (!std::getline(std::cin, line))
            break;
        if (line.empty())
            continue;
        const std::string user = "{\"role\":\"user\",\"content\":" + json_str(line) + "}";
        std::string body = "{";
        if (!model_id.empty())
            body += "\"model\":" + json_str(model_id) + ",";
        body += "\"messages\":[" + history + (history.empty() ? "" : ",") + user + "],\"stream\":true,\"stream_options\":{\"include_usage\":true}";
        body += std::string(",\"chat_template_kwargs\":{\"enable_thinking\":") + (think == "on" ? "true" : "false") + "}";
        char b[64];
        auto num = [&](const char * k, double v, bool whole) {
            if (v < 0)
                return;
            if (whole)
                snprintf(b, sizeof b, ",\"%s\":%.0f", k, v);
            else
                snprintf(b, sizeof b, ",\"%s\":%g", k, v);
            body += b;
        };
        num("max_tokens", n_predict > 0 ? n_predict : -1, true);
        num("temperature", temp, false), num("top_p", top_p, false), num("top_k", top_k, true), num("min_p", min_p, false);
        num("repeat_penalty", repeat, false), num("seed", seed, true);
        body += "}";

        std::string answer, sse;
        uint32_t n_reason = 0;
        int64_t n_out = -1, n_prompt = -1;
        const auto t0 = std::chrono::steady_clock::now();
        auto t_first = t0;
        bool first = true;
        g_stop_answer.store(false);
        g_in_answer.store(true);
        reply_t a;
        auto on_data = [&](const std::string & d) {
            sse += d;
            for (size_t e; (e = sse.find('\n')) != std::string::npos;)
            {
                std::string ln = sse.substr(0, e);
                sse.erase(0, e + 1);
                if (!ln.empty() && ln.back() == '\r')
                    ln.pop_back();
                if (ln.compare(0, 5, "data:") != 0)
                    continue;
                ln.erase(0, ln[5] == ' ' ? 6 : 5);
                if (ln == "[DONE]")
                    continue;
                qml_json_t j;
                std::string pe;
                if (!qml_json_parse(ln.data(), ln.size(), &j, &pe))
                    continue;
                if (const qml_json_t * us = j.get("usage"))
                {
                    if (const qml_json_t * v = us->get("completion_tokens"); v && v->kind == qml_json_t::NUM)
                        n_out = QML_CAST(int64_t, v->num);
                    if (const qml_json_t * v = us->get("prompt_tokens"); v && v->kind == qml_json_t::NUM)
                        n_prompt = QML_CAST(int64_t, v->num);
                }
                const qml_json_t * ch = j.get("choices");
                const qml_json_t * dl = ch && ch->kind == qml_json_t::ARR && !ch->arr.empty() ? ch->arr[0].get("delta") : nullptr;
                if (!dl)
                    continue;
                const qml_json_t * rc = dl->get("reasoning_content");
                const qml_json_t * ct = dl->get("content");
                if (rc && rc->kind == qml_json_t::STR && !rc->str.empty())
                    n_reason++;
                if (ct && ct->kind == qml_json_t::STR && !ct->str.empty())
                {
                    if (first)
                        t_first = std::chrono::steady_clock::now(), first = false;
                    answer += ct->str;
                    write_safe(ct->str.data(), ct->str.size());
                }
            }
        };
        const bool got = http_call(u, "POST", "/v1/chat/completions", key, body, a, on_data, err);
        g_in_answer.store(false);
        write_safe("", 0);
        fputs("\n", stdout);
        fflush(stdout);
        if (!got || (a.status != 200 && !g_stop_answer.load()))
        {
            fprintf(g_screen, "qml_cli: %s\n", !got ? err.c_str() : server_error(a).c_str());
            continue;                                          // the turn is not kept: the next line starts from before it
        }
        history += (history.empty() ? "" : ",") + user + ",{\"role\":\"assistant\",\"content\":" + json_str(answer) + "}";
        const auto t1 = std::chrono::steady_clock::now();
        const double ttft = std::chrono::duration<double>(t_first - t0).count(), dec = std::chrono::duration<double>(t1 - t_first).count();
        if (g_stop_answer.load())
            fprintf(g_screen, "[stopped; the answer so far is kept]\n");
        else if (n_out >= 0)
            fprintf(g_screen, "[%lld tokens, %.1f tokens/s after the first, first token %.0f ms, prompt %lld tokens%s]\n", QML_CAST(long long, n_out),
                    dec > 0 && n_out > 1 ? QML_CAST(double, n_out - 1) / dec : 0.0, ttft * 1e3, QML_CAST(long long, n_prompt),
                    n_reason ? (", " + std::to_string(n_reason) + " reasoning pieces not shown").c_str() : "");
    }
    return 0;
}
} // namespace

//------------------------------------------------------------
//Func : main
//  in: argc, argv — options (see usage)
// out: 0, 1 (the engine refused to start), 2 (options)
//------------------------------------------------------------
int main(int argc, char ** argv)
{
    std::string server, api_key_file;                         // --server URL, --api-key-file F: a running server
    std::string model, store, system_text, embed_model, date_line = "on", chat_template_file, expert_host = "off", ple_host = "off", log_file, block_china = "on", block_other = "on", think = "off";   // block on by default
    double ctx = 0, n_predict = 0, gpus = 1, mtp = 0;
    double temp = -1, top_p = -1, top_k = -1, min_p = -1, repeat = -1, seed = -1;   // -1: not given
    for (int i = 1; i < argc; i++)
    {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help")
            return usage(argv[0]), 0;
        if (i + 1 >= argc)
        {
            fprintf(stderr, "qml_cli: %s: a value is missing (qml_cli --help)\n", a.c_str());
            return 2;
        }
        const char * v = argv[++i];
        bool ok = true;
        if (a == "--server") server = v;
        else if (a == "--api-key-file") api_key_file = v;
        else if (a == "--model") model = v;
        else if (a == "--store") store = v;
        else if (a == "--ctx") ok = number(a, v, 0, 16777216, &ctx);
        else if (a == "--system") system_text = v;
        else if (a == "--n-predict") ok = number(a, v, -1, 2147483647, &n_predict);
        else if (a == "--gpus") ok = number(a, v, 1, 16, &gpus);
        else if (a == "--mtp-tokens") ok = number(a, v, 0, 1, &mtp);
        else if (a == "--temp") ok = number(a, v, 0, 2, &temp);
        else if (a == "--top-p") ok = number(a, v, 1e-6, 1, &top_p);
        else if (a == "--top-k") ok = number(a, v, 0, 1000, &top_k);
        else if (a == "--min-p") ok = number(a, v, 0, 1, &min_p);
        else if (a == "--repeat-penalty") ok = number(a, v, 1, 2, &repeat);
        else if (a == "--seed") ok = number(a, v, 0, 9007199254740992.0, &seed);
        else if (a == "--embed-model") embed_model = v;
        else if (a == "--date-line") date_line = v;
        else if (a == "--chat-template-file") chat_template_file = v;
        else if (a == "--expert-host") expert_host = v;
        else if (a == "--ple-host") ple_host = v;
        else if (a == "--log-file") log_file = v;
        else if (a == "--block-char-china") block_china = v;
        else if (a == "--think") think = v;
        else if (a == "--block-char-other") block_other = v;
        else
        {
            fprintf(stderr, "qml_cli: unknown option %s (qml_cli --help)\n", a.c_str());
            return 2;
        }
        if (!ok)
            return 2;
    }
    if (!server.empty())
    {
        if (think != "on" && think != "off")
        {
            fprintf(stderr, "qml_cli: --think: on or off (qml_cli --help)\n");
            return 2;
        }
        if (!model.empty() || !store.empty())
            fprintf(stderr, "qml_cli: --server: --model and --store are not used (the server has its own)\n");
        return run_server(server, api_key_file, system_text, n_predict, think, temp, top_p, top_k, min_p, repeat, seed);
    }
    if (!api_key_file.empty())
    {
        fprintf(stderr, "qml_cli: --api-key-file goes with --server (qml_cli --help)\n");
        return 2;
    }
    const char * bad = model.empty() ? "--model is required" : store.empty() ? "--store is required"
                       : date_line != "on" && date_line != "off" ? "--date-line: on or off"
                       : expert_host != "on" && expert_host != "off" && expert_host != "lend" && expert_host != "hybrid" ? "--expert-host: on, off, lend or hybrid"
                       : expert_host == "hybrid" && ple_host != "off" ? "--expert-host hybrid: no --ple-host with it"
                       : ple_host != "on" && ple_host != "off" && ple_host != "file" ? "--ple-host: on, off or file"
                       : block_china != "on" && block_china != "off" ? "--block-char-china: on or off (auto: qml_serve only for now)"
                       : block_other != "on" && block_other != "off" ? "--block-char-other: on or off (auto: qml_serve only for now)"
                       : think != "on" && think != "off" ? "--think: on or off" : nullptr;
    if (bad)
    {
        fprintf(stderr, "qml_cli: %s (qml_cli --help)\n", bad);
        return 2;
    }

    if (mkdir(store.c_str(), 0700) != 0 && errno != EEXIST)       // a new store folder for a first chat
    {
        fprintf(stderr, "qml_cli: --store %s: %s\n", store.c_str(), strerror(errno));
        return 1;
    }
    qml_engine_params_t ep;
    qml_engine_params_default(&ep, model.c_str(), store.c_str());
    ep.n_slots = 1;
    ep.max_ctx = QML_CAST(uint32_t, ctx);
    ep.n_predict_default = QML_CAST(uint32_t, n_predict > 0 ? n_predict : 0);
    ep.n_gpus = QML_CAST(uint32_t, gpus);
    ep.mtp_tokens = QML_CAST(uint32_t, mtp);                // the model's own MTP layer proposes this many tokens a step
    ep.date_line = date_line == "off" ? 0 : 1;
    // the dates the model reads (system text, recalled and searched turns) are those of the host's time zone (TZ or /etc/localtime)
    const time_t tz_now = time(nullptr);
    struct tm tz_lt;
    if (localtime_r(&tz_now, &tz_lt))
        ep.tz_offset_min = QML_CAST(int16_t, tz_lt.tm_gmtoff / 60);
    ep.expert_host = QML_CAST(uint8_t, expert_host == "on" ? 1 : expert_host == "lend" ? 2 : expert_host == "hybrid" ? 3 : 0);
    ep.ple_host = QML_CAST(uint8_t, ple_host == "on" ? 1 : ple_host == "file" ? 2 : 0);
    ep.chat_template_path = chat_template_file.empty() ? nullptr : chat_template_file.c_str();
    // RIG: bge-m3 next to the model unless named or turned off ("none"), as qml_serve
    if (embed_model.empty())
    {
        const size_t slash = model.rfind('/');
        const std::string guess = (slash == std::string::npos ? std::string(".") : model.substr(0, slash)) + "/bge-m3-f16.gguf";
        if (access(guess.c_str(), R_OK) == 0)
            embed_model = guess;
    }
    if (!embed_model.empty() && embed_model != "none")
        snprintf(ep.embed_model, sizeof ep.embed_model, "%s", embed_model.c_str());
    if (system_text.size() >= sizeof ep.system_prompt)
    {
        fprintf(stderr, "qml_cli: --system: up to %zu bytes\n", sizeof ep.system_prompt - 1);
        return 2;
    }
    snprintf(ep.system_prompt, sizeof ep.system_prompt, "%s", system_text.c_str());

    // --log-file: the engine's log (stderr, info and up unless QML_LOG_LEVEL says otherwise) goes to the file; the screen
    // keeps the start screen, the statistics and errors through its own copy of the terminal
    if (!log_file.empty())
    {
        const int fd = open(log_file.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
        const int tty = fd >= 0 ? dup(STDERR_FILENO) : -1;
        FILE * scr = tty >= 0 ? fdopen(tty, "w") : nullptr;
        if (!scr)
        {
            fprintf(stderr, "qml_cli: --log-file %s: %s\n", log_file.c_str(), strerror(errno));
            return 1;
        }
        setvbuf(scr, nullptr, _IONBF, 0);
        g_screen = scr;
        fflush(stderr);
        dup2(fd, STDERR_FILENO);
        close(fd);
        setenv("QML_LOG_LEVEL", "1", 0);
    }
    // without a log file the console shows warnings and errors only unless the caller sets the level (QML_LOG_LEVEL)
    setenv("QML_LOG_LEVEL", "2", 0);
    // while the model loads (no log file), stderr goes to a temporary file: the engine's own lines ("[qml]...") come back,
    // the notes of third-party code (minja's chat template checks) do not
    fflush(stderr);
    FILE * cap = log_file.empty() ? tmpfile() : nullptr;
    const int saved = cap ? dup(STDERR_FILENO) : -1;
    if (saved >= 0)
        dup2(fileno(cap), STDERR_FILENO);
    qml_engine_t * e = nullptr;
    const qml_status_t r = qml_engine_create(&ep, &e);
    if (saved >= 0)
    {
        fflush(stderr);
        dup2(saved, STDERR_FILENO);
        close(saved);
        rewind(cap);
        char ln[4096];
        while (fgets(ln, sizeof ln, cap))
            if (!strncmp(ln, "[qml]", 5))
                fputs(ln, stderr);
    }
    if (cap)
        fclose(cap);
    if (r != QML_OK)
    {
        fprintf(g_screen, "engine: %s (%s)\n", qml_status_str(r), qml_last_error_detail());
        return 1;
    }
    // sampling of every turn: the model's recommended values, else OpenAI's defaults (qml_serve's rule)
    qml_sampling_params_t sp;
    memset(&sp, 0, sizeof sp);
    sp.temperature = 1.0f, sp.top_p = 1.0f, sp.repeat_penalty = 1.0f;
    const char * src_temp = "default", * src_top_p = "default", * src_top_k = "default", * src_min_p = "default";
    double v;
    if (model_meta(e, "general.sampling.temp", &v) && v >= 0 && v <= 2)
        sp.temperature = QML_CAST(float, v), src_temp = "model";
    if (model_meta(e, "general.sampling.top_p", &v) && v > 0 && v <= 1)
        sp.top_p = QML_CAST(float, v), src_top_p = "model";
    if (model_meta(e, "general.sampling.min_p", &v) && v >= 0 && v <= 1)
        sp.min_p = QML_CAST(float, v), src_min_p = "model";
    if (model_meta(e, "general.sampling.top_k", &v) && v >= 0 && v <= 1000)
        sp.top_k = QML_CAST(int32_t, v), src_top_k = "model";
    sp.seed = QML_CAST(uint64_t, std::chrono::steady_clock::now().time_since_epoch().count());
    // the values given on the command line replace them
    if (temp >= 0)
        sp.temperature = QML_CAST(float, temp), src_temp = "given";
    if (top_p >= 0)
        sp.top_p = QML_CAST(float, top_p), src_top_p = "given";
    if (top_k >= 0)
        sp.top_k = QML_CAST(int32_t, top_k), src_top_k = "given";
    if (min_p >= 0)
        sp.min_p = QML_CAST(float, min_p), src_min_p = "given";
    if (repeat >= 0)
        sp.repeat_penalty = QML_CAST(float, repeat);
    if (seed >= 0)
        sp.seed = QML_CAST(uint64_t, seed);
    // scripts kept out of the answers (qml_serve's --block-char-china / --block-char-other on: every turn)
    sp.block_char_china = block_china == "on" ? 1 : 0;
    sp.block_char_other = block_other == "on" ? 1 : 0;

    // thinking (qml_serve's rule for chat_template_kwargs enable_thinking): a template that reads enable_thinking gets the
    // setting; one that reasons without reading it gets the empty block as prefill when off (qml_engine_think_off)
    const qml_model_base_t * mb = qml_engine_model(e);
    const char * tmpl = mb && mb->ops->chat_template ? mb->ops->chat_template(QML_CONST_CAST(qml_model_base_t *, mb)) : nullptr;
    const qml_chat_reasoning_t * rr = qml_chat_reasoning_of(qml_engine_chat(e), tmpl);
    if (rr && rr->style != "harmony" && !rr->open.empty() && !rr->close.empty() && rr->open != "<think>")
        g_open.push_back(rr->open), g_close.push_back(rr->close);
    // a model that reasons: its format's rule says so, or (no rule: no Jinja template, Qwen4's encoding script) its template
    // text or its tokenizer has </think> as one special token
    bool think_tok = false;
    {
        int32_t * ids = nullptr;
        size_t n = 0;
        if (qml_engine_tokenize(e, "</think>", 8, 0, &ids, &n) == QML_OK)
            think_tok = n == 1;
        free(ids);
    }
    const bool think_vars = qml_engine_think_vars(e) != 0,
               reasons = rr ? rr->style != "harmony" && rr->style != "channel" : (tmpl && strstr(tmpl, "</think>")) || think_tok;
    const bool on = think == "on";
    uint8_t think_q = 0;                                        // qml_request_t.think
    const char * prefill = nullptr;
    int opens = qml_engine_gen_think(e);                        // the answer starts inside the reasoning
    if (think_vars)
        think_q = QML_CAST(uint8_t, on ? 2 : 1), opens = qml_engine_think_open(e, on ? 1 : 0);
    else if (!on && reasons && *qml_engine_think_off(e))
        prefill = qml_engine_think_off(e), opens = 0;
    const char * think_how = think_vars ? "the template's enable_thinking" : prefill ? "an empty reasoning block" :
                             reasons ? "the template has no setting: it reasons" : "the model does not reason";
    // start screen: the web UI's mark, the version, the GPUs and every option as used (given, the model's or the default)
    std::vector<std::string> lines;
    char b[1024];
    lines.push_back(std::string("\x1b[1mQML-ENGINE ") + QML_VERSION + "\x1b[0m  qml_cli, a chat on the console");
    for (int g = 0; g < static_cast<int>(gpus); g++)
    {
        cudaDeviceProp dp;
        if (cudaGetDeviceProperties(&dp, g) == cudaSuccess)
        {
            snprintf(b, sizeof b, "GPU %d    %s, %.0f GiB, sm_%d%d", g, dp.name, QML_CAST(double, dp.totalGlobalMem) / 1073741824.0, dp.major, dp.minor);
            lines.push_back(b);
        }
    }
    lines.push_back("--model  " + model);
    lines.push_back("--store  " + store);
    snprintf(b, sizeof b, "--ctx %u (%s)   --n-predict %d (%s)   --gpus %d   --mtp-tokens %d", qml_engine_max_ctx(e), ctx > 0 ? "given" : "the model's length",
             QML_CAST(int, n_predict), n_predict > 0 ? "given" : "until the end of the turn", QML_CAST(int, gpus), QML_CAST(int, mtp));
    lines.push_back(b);
    lines.push_back("--expert-host " + expert_host + "   --ple-host " + ple_host + "   --date-line " + date_line);
    lines.push_back("--think " + think + " (" + think_how + (think == "on" ? "; reasoning counted, not shown)" : ")"));
    lines.push_back("--block-char-china " + block_china + "   --block-char-other " + block_other);
    lines.push_back("--log-file " + (log_file.empty() ? std::string("none (warnings and errors on the screen)") : log_file));
    lines.push_back(std::string("--embed-model ") + (ep.embed_model[0] ? std::string(ep.embed_model) + " (RIG on)" : std::string("none (RIG off)")));
    lines.push_back("--chat-template-file " + (chat_template_file.empty() ? std::string("the model's") : chat_template_file) +
                    "   --system " + (system_text.empty() ? std::string("none") : "\"" + system_text.substr(0, 40) + (system_text.size() > 40 ? "...\"" : "\"")));
    snprintf(b, sizeof b, "--temp %.2f (%s)   --top-p %.2f (%s)   --top-k %d (%s)", QML_CAST(double, sp.temperature), src_temp,
             QML_CAST(double, sp.top_p), src_top_p, sp.top_k, src_top_k);
    lines.push_back(b);
    snprintf(b, sizeof b, "--min-p %.2f (%s)   --repeat-penalty %.2f (%s)   --seed %llu (%s)", QML_CAST(double, sp.min_p), src_min_p,
             QML_CAST(double, sp.repeat_penalty), repeat >= 0 ? "given" : "default", QML_CAST(unsigned long long, sp.seed),
             seed >= 0 ? "given" : "the clock");
    lines.push_back(b);
    lines.push_back("Ctrl-C stops an answer, Ctrl-D ends");
    const char * term = getenv("TERM");
    const int colour = isatty(fileno(g_screen)) && !getenv("NO_COLOR") && !(term && !strcmp(term, "dumb"));
    if (!colour)
        lines[0] = std::string("QML-ENGINE ") + QML_VERSION + "  qml_cli, a chat on the console";
    start_screen(lines, colour);
    signal(SIGINT, on_sigint);

    qml_identity_t session;
    memset(&session, 0, sizeof session);
    snprintf(session.tenant_id, sizeof session.tenant_id, "%s", ep.default_tenant);
    snprintf(session.user_id, sizeof session.user_id, "local");
    std::string line;
    for (;;)
    {
        fputs("\n> ", stdout);
        fflush(stdout);
        if (!std::getline(std::cin, line))
            break;
        if (line.empty())
            continue;
        qml_request_t q;
        memset(&q, 0, sizeof q);
        q.who.role = QML_PRINCIPAL_USER;
        snprintf(q.who.tenant_id, sizeof q.who.tenant_id, "%s", session.tenant_id);
        snprintf(q.who.user_id, sizeof q.who.user_id, "%s", session.user_id);
        q.id = session;                                       // session_id "" on the first turn: a new session
        q.user_text = line.c_str();
        q.sampling = sp;
        q.on_token = on_token;
        q.think = think_q, q.prefill = prefill;               // thinking off by default
        q.render_control = 1;                                 // reasoning markers (<think> ... </think>) shown as text
        qml_result_t res;
        memset(&res, 0, sizeof res);
        g_stop_answer.store(false);
        g_in_answer.store(true);
        out_start(opens);
        const qml_status_t st = qml_engine_submit(e, &q, &res);
        out_finish();
        g_in_answer.store(false);
        fputs("\n", stdout);
        fflush(stdout);
        if (st != QML_OK || res.status != QML_OK)
        {
            fprintf(g_screen, "qml_cli: %s (%s)\n", qml_status_str(st != QML_OK ? st : res.status), qml_last_error_detail());
            continue;
        }
        session = res.id;                                     // the session the engine allocated
        const double dec_s = QML_CAST(double, res.t_decode_us) / 1e6;
        fprintf(g_screen, "[%u tokens, %.1f tokens/s, first token %.0f ms, context %u]\n", res.n_generated,
                dec_s > 0 ? res.n_generated / dec_s : 0.0, QML_CAST(double, res.t_ttft_us) / 1e3, res.n_context);
    }
    qml_engine_destroy(e);
    return 0;
}
