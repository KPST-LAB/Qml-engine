# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/document.py — MCP server "document": a PDF or Word (docx) file made from the model's markdown. The file goes
# back as an MCP resource blob; qml_serve keeps it as the caller's attachment of the chat and the answer's qml.outputs
# lists it (docs/manual/api.md). Needs pandoc (markdown -> html -> docx) and, for PDF, the weasyprint Python package
# (html -> pdf; apt pandoc weasyprint). No file of the server and nothing on the network goes into a document: the
# markdown is read by pandoc with --sandbox, the docx pass gets that HTML without local references, and weasyprint's URL
# fetcher refuses every URL. Korean text uses the system's Nanum fonts.

import base64
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

MAX_MARKDOWN = 400_000      # characters of markdown
MAX_FILE = 20 << 20         # bytes of the made file
MIME = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
CSS = """
@page { size: A4; margin: 20mm 18mm; }
body { font-family: "NanumSquare", "NanumGothic", "Nanum Gothic", sans-serif; font-size: 10.5pt; line-height: 1.6; }
h1 { font-size: 18pt; } h2 { font-size: 14pt; } h3 { font-size: 12pt; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; }
th, td { border: 1px solid #999; padding: 4pt 6pt; vertical-align: top; }
th { background: #eee; }
pre, code { font-family: "D2Coding", "NanumGothicCoding", monospace; font-size: 9pt; }
pre { background: #f5f5f5; padding: 6pt; white-space: pre-wrap; }
img { max-width: 100%; height: auto; } figure { margin: 8pt 0; text-align: center; } figcaption { font-size: 9pt; color: #555; }
"""


def _name_of(title, fmt):
    """
    in:  title — the document's title (may be empty); fmt — pdf / docx
    out: a file name: the title's letters, digits, spaces, '-' and '_' (spaces as '_'), at most 60 characters
    """
    base = re.sub(r"[^\w\- ]", "", title or "", flags=re.UNICODE).strip().replace(" ", "_")[:60] or "document"
    return base + "." + fmt


# a picture given inline as a data: URL (the engine puts the caller's own picture files in this way); the only
# resource a page may name
_DATA_IMAGE = re.compile(r"data:image/(?:png|jpeg|webp|gif);base64,", re.I)
MAX_IMAGES = 24 << 20      # characters of data: pictures in one call (not counted in the text limits)


def _text_len(s):
    """
    in:  s — markdown or HTML that may hold data: pictures
    out: (its length without the pictures' data, the pictures' data length); raises ToolError when the pictures are
         over MAX_IMAGES
    """
    pics = sum(len(m.group(0)) for m in re.finditer(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\s]*", s))
    if pics > MAX_IMAGES:
        raise ToolError("pictures over %d MB" % (MAX_IMAGES >> 20))
    return len(s) - pics, pics


def _refuse(url, *args, **kwargs):
    """
    in:  url — a resource the HTML names
    out: none (raises: the PDF is made from the given text only)
    """
    raise ValueError("no network: " + url[:80])


try:
    from weasyprint.urls import URLFetcher as _URLFetcher   # weasyprint 66 and later: the fetcher is an object

    class _NoFetch(_URLFetcher):
        """weasyprint's fetcher that fetches nothing: every url(), @import and web font of a page is skipped"""

        def fetch(self, url, headers=None):
            """
            in:  url — a resource the HTML names; headers — unused
            out: a data: picture (the engine put the user's own picture file in as one); anything else raises
            """
            if _DATA_IMAGE.match(url):
                return super().fetch(url, headers)
            _refuse(url)

    _no_fetch = _NoFetch()
except ImportError:                                         # older weasyprint: a plain function
    def _no_fetch(url, *args, **kwargs):
        """
        in:  url — a resource the HTML names
        out: a data: picture as weasyprint's default fetcher reads it; anything else raises
        """
        if _DATA_IMAGE.match(url):
            from weasyprint.urls import default_url_fetcher
            return default_url_fetcher(url, *args, **kwargs)
        _refuse(url)


def _pandoc(args, src, sandbox=True):
    """
    in:  args — pandoc arguments (with -f); src — input text; sandbox — pandoc --sandbox (reads no file it was not given)
    out: none (raises ToolError when pandoc fails)
    """
    r = subprocess.run(["pandoc"] + (["--sandbox"] if sandbox else []) + args, input=src.encode(), capture_output=True, timeout=120)
    if r.returncode != 0:
        raise ToolError("pandoc: " + r.stderr.decode(errors="replace")[:300])


def _local_refs_cut(html):
    """
    in:  html — pandoc's HTML of the markdown (made in its sandbox)
    out: the HTML without images and links to anything but data: and http(s) URLs, so the docx pass (pandoc's docx
         writer needs its data files, which --sandbox hides in distribution builds) reads no file of the server
    """
    html = re.sub(r"<img\b[^>]*\bsrc=\"(?!data:)[^\"]*\"[^>]*>", "", html, flags=re.I)
    return re.sub(r"<(link|script|iframe|object|embed)\b[^>]*>", "", html, flags=re.I)


def tool_create(a):
    """
    in:  a — {markdown, format: pdf | docx (default pdf), title}
    out: MCP content: a short text and the file as a resource blob
    """
    md = a.get("markdown")
    fmt = a.get("format") or "pdf"
    title = (a.get("title") or "").strip()[:200]
    if not isinstance(md, str) or not md.strip():
        raise ToolError("markdown required")
    if _text_len(md)[0] > MAX_MARKDOWN:
        raise ToolError("markdown over %d characters" % MAX_MARKDOWN)
    if fmt not in MIME:
        raise ToolError("format: pdf or docx")
    meta = ["--metadata", "title=" + title] if title else []
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out." + fmt)
        if fmt == "docx":
            html = os.path.join(d, "doc.html")
            _pandoc(["-f", "markdown", "-t", "html5", "-s", "-o", html] + meta, md)
            with open(html, encoding="utf-8") as f:
                body = _local_refs_cut(f.read())
            _pandoc(["-f", "html", "-t", "docx", "-o", out], body, sandbox=False)
        else:
            html = os.path.join(d, "doc.html")
            css = os.path.join(d, "doc.css")
            with open(css, "w") as f:
                f.write(CSS)
            _pandoc(["-f", "markdown", "-t", "html5", "-s", "--css", css, "--embed-resources", "-o", html] + meta, md)
            try:
                import weasyprint
            except ImportError:
                raise ToolError("PDF needs the weasyprint package on the server")
            # pandoc --sandbox reads no file, so the --css link stays a link (its fetch is refused): the style goes to
            # weasyprint as text
            weasyprint.HTML(filename=html, url_fetcher=_no_fetch).write_pdf(out, stylesheets=[weasyprint.CSS(string=CSS)])
        size = os.path.getsize(out)
        if size > MAX_FILE:
            raise ToolError("the file is over %d MB" % (MAX_FILE >> 20))
        with open(out, "rb") as f:
            blob = base64.b64encode(f.read()).decode()
    name = _name_of(title, fmt)
    return [{"type": "text", "text": "made %s (%d KB)" % (name, max(1, size // 1024))},
            {"type": "resource", "resource": {"uri": "file:///" + name, "mimeType": MIME[fmt], "blob": blob}}]


SCHEMA = {
    "type": "object",
    "properties": {
        "markdown": {"type": "string", "description": "the whole document in markdown (headings, lists, tables, code). A picture "
                     "goes in as ![caption](/v1/qml/attachments/ID/content) where ID is the label of an attached picture (FILE-n) or the id in the link image__create gave: the server puts the picture itself in. No other image links"},
        "format": {"enum": ["pdf", "docx"], "description": "pdf (default) or docx (Word)"},
        "title": {"type": "string", "description": "the document's title, also its file name"},
    },
    "required": ["markdown"],
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Make a PDF or Word (docx) file from markdown the user can download. Write the full document "
                          "content in markdown; the server keeps the file and gives the user its link.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": True}}, tool_create)]

if __name__ == "__main__":
    serve("qml-document", "1.0", TOOLS)
