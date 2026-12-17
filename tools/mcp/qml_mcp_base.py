# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/qml_mcp_base.py — a minimal MCP server over stdio (JSON-RPC 2.0, one message per line),
# Python standard library only. Implements what qml_serve's MCP client uses: initialize, ping,
# tools/list, tools/call; notifications are accepted and ignored. Each module (weather.py, web.py,
# news.py, papers.py) declares its tools and calls serve().
#
# Network helpers shared by the modules:
#   http_get   GET with a timeout and a size cap; https only unless allow_http; the host must not
#              resolve to a private, loopback or link-local address (no requests into the server's
#              own network: SSRF), redirects are followed only to hosts that pass the same check
#   html_text  readable text of an HTML page (script / style / navigation dropped)

import html.parser
import ipaddress
import json
import os
import socket
import sys
import urllib.parse
import urllib.request

PROTOCOL = "2025-06-18"

# the protocol owns stdout: libraries that print (OCR, ML frameworks) write to stderr instead
_proto = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr
UA = "qml-mcp/1.0 (+https://kpst.co.kr)"


class ToolError(Exception):
    """A tool's failure returned to the model as an error result (isError), not a protocol error."""


def host_ok(host):
    """
    in:  host — name or literal
    out: True when every address it resolves to is a public one
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            return False
    return bool(infos)


class _Redirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to a URL that passes url_ok."""

    def __init__(self, allow_http):
        super().__init__()
        self.allow_http = allow_http

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not url_ok(newurl, self.allow_http):
            raise ToolError("redirect to a URL that is not allowed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def url_ok(url, allow_http=False):
    """
    in:  url; allow_http — plain http allowed
    out: True for an http(s) URL without user info whose host resolves to public addresses only
    """
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" and not (allow_http and u.scheme == "http"):
        return False
    if not u.hostname or u.username or u.password:
        return False
    return host_ok(u.hostname)


def http_get(url, timeout=10, cap=600_000, allow_http=False, headers=None):
    """
    in:  url; timeout — seconds; cap — bytes read at most; allow_http; headers — extra request headers
    out: (bytes, content type, final URL)
    """
    if not url_ok(url, allow_http):
        raise ToolError("URL not allowed (https to a public host only)")
    opener = urllib.request.build_opener(_Redirect(allow_http))
    h = {"User-Agent": UA, "Accept-Language": "ko, en"}
    h.update(headers or {})
    with opener.open(urllib.request.Request(url, headers=h), timeout=timeout) as r:
        return r.read(cap), r.headers.get("Content-Type") or "", r.geturl()


class _Text(html.parser.HTMLParser):
    """Collects text outside script / style / navigation elements."""

    SKIP = {"script", "style", "noscript", "header", "footer", "nav", "aside", "form", "iframe", "button", "svg"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.out = []
        self.title = ""
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        if tag == "title":
            self.in_title = True
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        if tag == "title":
            self.in_title = False
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.depth:
            self.out.append(data)


def html_text(raw, charset="utf-8"):
    """
    in:  raw — page bytes; charset
    out: (title, text): lines of at least 4 characters
    """
    p = _Text()
    p.feed(raw.decode(charset or "utf-8", "replace"))
    lines = [" ".join(ln.split()) for ln in "".join(p.out).split("\n")]
    return " ".join(p.title.split()), "\n".join(ln for ln in lines if len(ln) >= 4)


def _send(msg):
    _proto.write(json.dumps(msg, ensure_ascii=False) + "\n")
    _proto.flush()


def serve(name, version, tools):
    """
    Runs the server until stdin closes.
    in:  name, version — serverInfo; tools — list of (definition dict, function(arguments dict) -> text, or a list of
         MCP content parts: text, image {data, mimeType}, resource {uri, mimeType, blob} for files the tool made)
    out: none
    """
    by_name = {t[0]["name"]: t for t in tools}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        if "id" not in req:
            continue                                   # notification (initialized, cancelled, ...)
        rid, method, params = req["id"], req.get("method"), req.get("params") or {}
        if method == "initialize":
            _send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": PROTOCOL, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": name, "version": version}}})
        elif method == "ping":
            _send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [t[0] for t in tools]}})
        elif method == "tools/call":
            t = by_name.get(params.get("name"))
            if not t:
                _send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "unknown tool"}})
                continue
            try:
                out = t[1](params.get("arguments") or {})
                content = out if isinstance(out, list) else [{"type": "text", "text": out}]
                _send({"jsonrpc": "2.0", "id": rid, "result": {"content": content, "isError": False}})
            except ToolError as e:
                _send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": str(e)}], "isError": True}})
            except Exception as e:                     # network errors and the like: the model sees a short reason
                _send({"jsonrpc": "2.0", "id": rid, "result": {
                    "content": [{"type": "text", "text": f"{type(e).__name__}: {str(e)[:200]}"}], "isError": True}})
        else:
            _send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}})
