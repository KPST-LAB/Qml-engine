# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/web.py — MCP server "web": search (DuckDuckGo result pages, no API key) and fetch (the
# readable text of one page). From qml-router's qml_websearch.py / qml_article.py.
# Requests go only to https hosts on public addresses (qml_mcp_base.http_get); a tenant's tool
# policy can narrow fetch further with a URL host allowlist (args url, kind url).
# Search uses the ddgs package when the Python running this module has it (as qml-router did:
# several search backends, pip install ddgs); without it, DuckDuckGo's html / lite pages are read,
# which DuckDuckGo answers with a challenge page at times (search then reports that).

import html.parser
import json
import os
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, html_text, http_get, serve  # noqa: E402

PAGE_CAP = 1800      # characters of text per fetched result page (search)
FETCH_CAP = 11000    # characters of one fetched page (fetch)


class _Results(html.parser.HTMLParser):
    """Result links and snippets of a DuckDuckGo html / lite page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items = []
        self.cur = None
        self.field = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            href = a.get("href") or ""
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
            url = q.get("uddg", [href])[0]
            self.cur = {"url": url, "title": "", "snippet": ""}
            self.items.append(self.cur)
            self.field = "title"
        elif self.cur is not None and ("result__snippet" in cls or "result-snippet" in cls):
            self.field = "snippet"

    def handle_endtag(self, tag):
        if tag in ("a", "td") and self.field:
            self.field = None

    def handle_data(self, data):
        if self.cur is not None and self.field:
            self.cur[self.field] += data


def _plain(s):
    """
    in:  s — a search API's title or snippet (may hold <b> tags and entities)
    out: the text without tags, entities decoded
    """
    import html as _html
    import re
    return _html.unescape(re.sub(r"<[^>]+>", "", s or ""))


def _key_of(env):
    """
    in:  env — the environment variable naming a key file (owner-only file of the search API's key)
    out: the file's words, or [] when the variable or the file is missing
    """
    path = os.environ.get(env, "")
    try:
        with open(path) as f:
            return f.read().split()
    except OSError:
        return []


def api_results(backend, query, n):
    """
    a search API with its key (optional connectors: used only when the key file is set): naver (Naver Search API, web
    documents; key file "CLIENT_ID CLIENT_SECRET", QML_WEB_NAVER_KEY_FILE), brave (Brave Search API; key file with the
    subscription token, QML_WEB_BRAVE_KEY_FILE)
    in:  backend — naver / brave; query; n — results wanted
    out: list of {url, title, snippet}, or None when the backend has no key
    """
    q = urllib.parse.quote(query)
    if backend == "naver":
        k = _key_of("QML_WEB_NAVER_KEY_FILE")
        if len(k) < 2:
            return None
        body, _, _ = http_get("https://openapi.naver.com/v1/search/webkr.json?display=%d&query=%s" % (n, q), timeout=10,
                              headers={"X-Naver-Client-Id": k[0], "X-Naver-Client-Secret": k[1]})
        items = json.loads(body).get("items") or []
        return [{"url": x.get("link") or "", "title": _plain(x.get("title")), "snippet": _plain(x.get("description"))}
                for x in items]
    if backend == "brave":
        k = _key_of("QML_WEB_BRAVE_KEY_FILE")
        if not k:
            return None
        body, _, _ = http_get("https://api.search.brave.com/res/v1/web/search?count=%d&q=%s" % (n, q), timeout=10,
                              headers={"X-Subscription-Token": k[0], "Accept": "application/json"})
        items = (json.loads(body).get("web") or {}).get("results") or []
        return [{"url": x.get("url") or "", "title": _plain(x.get("title")), "snippet": _plain(x.get("description"))}
                for x in items]
    return None


def results(query, n):
    """
    in:  query; n — results wanted
    out: list of {url, title, snippet}
    """
    # search APIs first when their keys are set (QML_WEB_BACKENDS order); a failing or empty one goes on to the next
    order = [b.strip() for b in os.environ.get("QML_WEB_BACKENDS", "naver,brave,yahoo,auto").split(",") if b.strip()]
    for b in [b for b in order if b in ("naver", "brave")]:
        try:
            items = api_results(b, query, n)
        except Exception:
            items = None
        items = [x for x in items or [] if x["url"].startswith("http")][:n]
        if items:
            return items
    try:
        from ddgs import DDGS
    except ImportError:
        DDGS = None
    if DDGS is not None:
        # backends in order, each tried twice, the next one when a backend fails or finds nothing:
        # DuckDuckGo's html endpoint (and "auto", which goes through it) timed out on most searches from
        # the H200 host on 2026-10-07; yahoo answered in about 1 s but now and then with no results for a
        # query it answered a second later
        last = None
        backends = [b for b in order if b not in ("naver", "brave")]
        for attempt, backend in ((a, b) for b in backends for a in range(2)):
            if attempt:
                time.sleep(1.0)
            try:
                items = [{"url": r.get("href") or "", "title": r.get("title") or "", "snippet": r.get("body") or ""}
                         for r in DDGS(timeout=8).text(query, max_results=n, backend=backend)]
            except Exception as e:                                  # ddgs: DDGSException, TimeoutException
                last = e
                continue
            items = [x for x in items if x["url"].startswith("http")][:n]
            if items:
                return items
        if last is not None:
            raise ToolError(f"web search failed ({type(last).__name__}: {str(last)[:120]})")
        return []
    blocked = False
    for base in ("https://html.duckduckgo.com/html/?q=", "https://lite.duckduckgo.com/lite/?q="):
        body, _, _ = http_get(base + urllib.parse.quote(query), timeout=10,
                              headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"})
        page = body.decode("utf-8", "replace")
        if "anomaly" in page and "result" not in page:
            blocked = True
            continue
        p = _Results()
        p.feed(page)
        items = [x for x in p.items if x["url"].startswith("http")]
        if items:
            return items[:n]
    if blocked:
        raise ToolError("the search engine refused automated requests just now (challenge page); try again later")
    return []


def search(args):
    """
    in:  args — {"query", "count"?, "fetch"?: pages whose text is read (default 2)}
    out: numbered results with their text (or snippet)
    """
    query = str(args.get("query") or "").strip()[:200]
    if not query:
        raise ToolError("query required")
    n = max(1, min(int(args.get("count") or 5), 8))
    n_fetch = max(0, min(int(args.get("fetch", 2)), 3))
    out = []
    for i, r in enumerate(results(query, n), 1):
        text = ""
        if i <= n_fetch:
            try:
                body, ctype, _ = http_get(r["url"], timeout=8)
                if "html" in ctype or not ctype:
                    text = html_text(body)[1][:PAGE_CAP]
            except Exception:
                text = ""
        title = " ".join(r["title"].split())
        out.append(f"[{i}] {title}\n{r['url']}\n" + (text or " ".join(r["snippet"].split())))
    return "\n\n".join(out) if out else "no results"


def fetch(args):
    """
    in:  args — {"url"}
    out: the page's title and readable text
    """
    url = str(args.get("url") or "").strip()
    body, ctype, final = http_get(url, timeout=20, cap=3_000_000)
    if ctype and "html" not in ctype and "text" not in ctype:
        raise ToolError(f"not a text page ({ctype})")
    charset = "utf-8"
    if "charset=" in ctype:
        charset = ctype.split("charset=")[-1].split(";")[0].strip() or "utf-8"
    title, text = html_text(body, charset) if "html" in ctype or not ctype else ("", body.decode(charset, "replace"))
    return (title + "\n" + final + "\n\n" + text).strip()[:FETCH_CAP]


TOOLS = [({"name": "search",
           "description": "Search the web; returns numbered results with the text of the first pages.",
           "inputSchema": {"type": "object", "properties": {
               "query": {"type": "string", "description": "search words"},
               "count": {"type": "integer", "minimum": 1, "description": "results (default 5, at most 8; a larger count gives 8)"}},
               "required": ["query"], "additionalProperties": False},
           "annotations": {"readOnlyHint": True, "openWorldHint": True, "idempotentHint": True}}, search),
         ({"name": "fetch",
           "description": "Read one web page (https) and return its title and main text.",
           "inputSchema": {"type": "object", "properties": {"url": {"type": "string", "description": "https URL"}},
                           "required": ["url"], "additionalProperties": False},
           "annotations": {"readOnlyHint": True, "openWorldHint": True, "idempotentHint": True}}, fetch)]

if __name__ == "__main__":
    serve("qml-web", "1.0", TOOLS)
