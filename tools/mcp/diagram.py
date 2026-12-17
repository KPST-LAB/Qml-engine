# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/diagram.py — MCP server "diagram": an architecture, flow or comparison diagram drawn by Graphviz from the
# model's DOT text, with exact labels (an image model cannot write text in a picture reliably). The PNG or SVG goes
# back as a resource blob named by the title; qml_serve keeps it as the caller's attachment of the chat and the answer's
# qml.outputs lists it (docs/manual/api.md). Needs Graphviz (apt graphviz). Korean labels use the system's Nanum fonts. No
# file of the server goes into a diagram: DOT attributes that name files (image, imagepath, shapefile, fontpath) are
# refused, and dot runs in an empty temporary folder.

import base64
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

MAX_SOURCE = 100_000        # characters of DOT text
MAX_FILE = 10 << 20         # bytes of the drawing
FONT = "NanumSquare"
FILE_ATTRS = re.compile(r"\b(image|imagepath|shapefile|fontpath|fontnames)\s*=", re.I)
MIME = {"png": "image/png", "svg": "image/svg+xml"}


def _name_of(title, fmt):
    """
    in:  title — the diagram's title (may be empty); fmt — png / svg
    out: a file name: the title's letters, digits, spaces, '-' and '_' (spaces as '_'), at most 60 characters
    """
    base = re.sub(r"[^\w\- ]", "", title or "", flags=re.UNICODE).strip().replace(" ", "_")[:60] or "diagram"
    return base + "." + fmt


def tool_create(a):
    """
    in:  a — {source: DOT text, format: png | svg (default png), title}
    out: MCP content: a short text and the drawing as a resource blob
    """
    src = a.get("source")
    fmt = a.get("format") or "png"
    title = (a.get("title") or "").strip()[:200]
    if not isinstance(src, str) or not src.strip():
        raise ToolError("source required: Graphviz DOT text, e.g. digraph G { a -> b }")
    if len(src) > MAX_SOURCE:
        raise ToolError("source over %d characters" % MAX_SOURCE)
    if fmt not in MIME:
        raise ToolError("format: png or svg")
    if FILE_ATTRS.search(src):
        raise ToolError("attributes that name files (image, imagepath, shapefile, fontpath) are not allowed")
    args = ["dot", "-T" + fmt, "-Gfontname=" + FONT, "-Nfontname=" + FONT, "-Efontname=" + FONT, "-Gcharset=UTF-8"]
    if fmt == "png":
        args.append("-Gdpi=144")
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(args, input=src.encode(), capture_output=True, timeout=60, cwd=d)
    if r.returncode != 0 or not r.stdout:
        raise ToolError("dot: " + r.stderr.decode(errors="replace")[:400])
    if len(r.stdout) > MAX_FILE:
        raise ToolError("the drawing is over %d MB" % (MAX_FILE >> 20))
    name = _name_of(title, fmt)
    data = base64.b64encode(r.stdout).decode()
    return [{"type": "text", "text": "drew %s (%d KB)" % (name, max(1, len(r.stdout) // 1024))},
            {"type": "resource", "resource": {"uri": "file:///" + name, "mimeType": MIME[fmt], "blob": data}}]


SCHEMA = {
    "type": "object",
    "properties": {
        "source": {"type": "string", "description": "the diagram in Graphviz DOT, e.g. digraph G { rankdir=LR; node [shape=box]; "
                                                    "\"클라이언트\" -> \"서버\" [label=\"요청\"]; } — clusters (subgraph cluster_x) for groups"},
        "format": {"enum": ["png", "svg"], "description": "png (default) or svg"},
        "title": {"type": "string", "description": "the diagram's title, also its file name"},
    },
    "required": ["source"],
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Draw an architecture, flow, structure or comparison diagram with exact text labels (Graphviz DOT). "
                          "Use this, not an image generator, for diagrams with words, boxes and arrows; for a slide-quality or "
                          "IR-style figure use slide__create. The server keeps the drawing and gives the user its link.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": True}}, tool_create)]

if __name__ == "__main__":
    serve("qml-diagram", "1.0", TOOLS)
