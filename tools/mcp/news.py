# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/news.py — MCP server "news": headlines from public RSS feeds (no API key), by category,
# filtered by keywords; a topic no feed covers falls back to Google News' keyword RSS. From the qml-router
# project's qml_newsfeed.py. Feeds: FEEDS below, or a JSON file {"category": [urls]} named by the
# QML_NEWS_FEEDS environment variable.

import html
import json
import os
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, http_get, serve  # noqa: E402

FEEDS = {
    "종합": ["https://www.yna.co.kr/rss/news.xml", "https://rss.donga.com/total.xml"],
    "it": ["https://rss.etnews.com/Section901.xml", "https://feeds.feedburner.com/zdkorea"],
    "경제": ["https://www.yna.co.kr/rss/economy.xml", "https://www.khan.co.kr/rss/rssdata/economy_news.xml"],
    "정치": ["https://www.yna.co.kr/rss/politics.xml"],
    "사회": ["https://www.yna.co.kr/rss/society.xml"],
    "국제": ["https://www.yna.co.kr/rss/international.xml"],
    "스포츠": ["https://www.yna.co.kr/rss/sports.xml"],
    "문화": ["https://www.yna.co.kr/rss/culture.xml"],
    "연예": ["https://www.yna.co.kr/rss/entertainment.xml", "https://rss.donga.com/entertainment.xml"],
    "해외": ["https://www.theguardian.com/world/rss", "https://feeds.bbci.co.uk/news/rss.xml"],
    "해외it": ["https://techcrunch.com/feed/", "https://feeds.arstechnica.com/arstechnica/index"],
}
if os.environ.get("QML_NEWS_FEEDS"):
    with open(os.environ["QML_NEWS_FEEDS"], encoding="utf-8") as f:
        FEEDS = json.load(f)
N_OUT = 8
ATOM = "{http://www.w3.org/2005/Atom}"


def strip_html(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def feed(url):
    """
    in:  url — RSS 2.0 or Atom feed
    out: list of (title, link, date, summary); [] on any failure
    """
    try:
        body, _, _ = http_get(url, timeout=8, cap=2_000_000, allow_http=True)
        root = ET.fromstring(body)
    except Exception:
        return []
    out = [(strip_html(it.findtext("title")), (it.findtext("link") or "").strip(), strip_html(it.findtext("pubDate"))[:22],
            strip_html(it.findtext("description"))[:200]) for it in root.iter("item")]
    if not out:
        for it in root.iter(ATOM + "entry"):
            link = next((x.get("href") for x in it.findall(ATOM + "link") if x.get("rel") in (None, "alternate")), "")
            out.append((strip_html(it.findtext(ATOM + "title")), (link or "").strip(),
                        strip_html(it.findtext(ATOM + "updated") or it.findtext(ATOM + "published"))[:22],
                        strip_html(it.findtext(ATOM + "summary") or it.findtext(ATOM + "content"))[:200]))
    return out


def headlines(args):
    """
    in:  args — {"category"?, "keywords"?: words that must all appear, "count"?: 1 .. N_OUT headlines}
    out: numbered headlines
    """
    category = str(args.get("category") or "종합").strip().lower()
    if category not in FEEDS:
        raise ToolError("unknown category; one of: " + ", ".join(FEEDS))
    keywords = [k for k in str(args.get("keywords") or "").split() if k][:5]
    count = args.get("count", N_OUT)
    count = max(1, min(N_OUT, count)) if isinstance(count, int) and not isinstance(count, bool) else N_OUT
    items, seen = [], set()
    for url in FEEDS[category]:
        for t in feed(url):
            if t[0] and t[0] not in seen:
                seen.add(t[0])
                items.append(t)
    if keywords:
        items = [t for t in items if all(k in t[0] + " " + t[3] for k in keywords)]
        if not items:
            items = [t for t in feed("https://news.google.com/rss/search?q=" + urllib.parse.quote(" ".join(keywords))
                                     + "&hl=ko&gl=KR&ceid=KR:ko") if t[0]]
    if not items:
        return f"no headlines (category {category}, keywords {' '.join(keywords) or 'none'})"
    return "\n".join(f"[{i}] {title} | {date} | {link}\n{summary}" for i, (title, link, date, summary) in enumerate(items[:count], 1))


TOOLS = [({"name": "headlines",
           "description": "Latest news headlines from public feeds, by category, optionally filtered by keywords.",
           "inputSchema": {"type": "object", "properties": {
               "category": {"type": "string", "enum": list(FEEDS), "description": "feed category (default 종합)"},
               "keywords": {"type": "string", "description": "space-separated words that must appear"},
               "count": {"type": "integer", "minimum": 1, "description": f"headlines to return (default and at most {N_OUT}; a larger count gives {N_OUT})"}},
               "additionalProperties": False},
           "annotations": {"readOnlyHint": True, "openWorldHint": True, "idempotentHint": True}}, headlines)]

if __name__ == "__main__":
    serve("qml-news", "1.0", TOOLS)
