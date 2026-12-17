# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/papers.py — MCP server "papers": arXiv search (no API key). From qml-router's
# qml_papers.py: Korean technical terms are mapped to English, and an empty AND search is widened
# step by step (all terms, hyphen parts, the two longest terms, any term).

import os
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, http_get, serve  # noqa: E402

KO2EN = {"강화학습": "reinforcement learning", "대형언어모델": "large language model", "언어모델": "language model", "캐시": "cache",
         "추론": "inference", "양자화": "quantization", "증류": "distillation", "미세조정": "fine-tuning",
         "검색증강": "retrieval augmented generation", "임베딩": "embedding", "자율주행": "autonomous driving",
         "음성인식": "speech recognition", "영상인식": "image recognition", "생성형": "generative", "연합학습": "federated learning",
         "경량화": "model compression", "커널": "kernel", "보안": "security", "취약점": "vulnerability", "네트워크": "network",
         "운영체제": "operating system", "데이터베이스": "database", "클라우드": "cloud", "가상화": "virtualization",
         "반도체": "semiconductor", "메모리": "memory", "알고리즘": "algorithm", "암호화": "encryption", "신경망": "neural network",
         "학습": "learning", "탐지": "detection", "에이전트": "agent", "멀티에이전트": "multi-agent"}
STOP = {"the", "of", "and", "for", "in", "on", "a", "an"}
ATOM = "{http://www.w3.org/2005/Atom}"


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


def query_arxiv(sq, n):
    """
    in:  sq — arXiv search_query; n — results
    out: list of (title, link, date, summary)
    """
    body, _, _ = http_get("https://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(sq)
                          + "&sortBy=submittedDate&sortOrder=descending&max_results=" + str(n), timeout=20, cap=3_000_000)
    rows = []
    for e in ET.fromstring(body).iter(ATOM + "entry"):
        link = next((x.get("href") for x in e.findall(ATOM + "link") if x.get("type") == "text/html"), e.findtext(ATOM + "id") or "")
        rows.append((clean(e.findtext(ATOM + "title")), clean(link), clean(e.findtext(ATOM + "published"))[:10],
                     clean(e.findtext(ATOM + "summary"))[:400]))
    return rows


def search(args):
    """
    in:  args — {"query", "count"?}
    out: numbered papers, newest first
    """
    q = str(args.get("query") or "").strip()[:200]
    n = max(1, min(int(args.get("count") or 5), 10))
    for ko, en in KO2EN.items():
        q = q.replace(ko, " " + en + " ")
    terms = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9.+-]{1,}", q) if t.lower() not in STOP]
    if not terms:
        raise ToolError("no English or known technical term in the query (e.g. 'LMCache', 'KV cache')")
    flat = []
    for t in terms:
        flat.extend(p for p in t.split("-") if len(p) >= 2) if "-" in t else flat.append(t)
    ladders = [" AND ".join(f"all:{t}" for t in terms[:5])]
    if flat != terms:
        ladders.append(" AND ".join(f"all:{t}" for t in flat[:5]))
    if len(flat) > 2:
        ladders.append(" AND ".join(f"all:{t}" for t in sorted(flat, key=len, reverse=True)[:2]))
    ladders.append(" OR ".join(f"all:{t}" for t in flat[:5]))
    rows = []
    for sq in ladders:
        rows = query_arxiv(sq, n)
        if rows:
            break
    if not rows:
        return f"no arXiv results for '{' '.join(terms)}'"
    return "\n".join(f"[{i}] {title} | {date} | {link}\n{summary}" for i, (title, link, date, summary) in enumerate(rows, 1))


TOOLS = [({"name": "search",
           "description": "Search arXiv for research papers, newest first (Korean technical terms are translated).",
           "inputSchema": {"type": "object", "properties": {
               "query": {"type": "string", "description": "technical terms, e.g. 'KV cache persistence'"},
               "count": {"type": "integer", "minimum": 1, "description": "papers (default 5, at most 10; a larger count gives 10)"}},
               "required": ["query"], "additionalProperties": False},
           "annotations": {"readOnlyHint": True, "openWorldHint": True, "idempotentHint": True}}, search)]

if __name__ == "__main__":
    serve("qml-papers", "1.0", TOOLS)
