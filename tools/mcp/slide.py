# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/slide.py — MCP server "slide": a deck from markdown the model writes (argument markdown: slides apart by ---
# or # / ## titles, cards, steps, tables, bar charts, KPI numbers, columns, speaker notes) turned into HTML of fixed
# classes (TEMPLATE_DOC) and styled by a template the model designs (argument template: a <style>; DEFAULT_CSS without
# one); rem gets smaller until a slide fits; one PDF, or an editable PPTX by pandoc; or one 16:9 slide from a whole HTML document the model writes
# (argument html: a page that runs past 1600 x 900 is refused with the reason so the model writes it again), or (not
# shown to the model) from content given as JSON: a header (label, title with an accented part, subtitle), columns of panels with
# cards and bars, labeled arrows between columns, a flow band of steps, footnotes; layouts zones / flow / compare and color
# themes purple / blue / green / mono. The design is fixed here (Nanum
# fonts, cards and colored zones), so the quality does not depend on the model's drawing. HTML -> PDF by weasyprint,
# PDF -> PNG (3200 x 1800) by pdftoppm (apt weasyprint, poppler-utils). The file goes back as a resource blob;
# qml_serve keeps it as the caller's attachment of the chat and the answer's qml.outputs lists it (docs/manual/api.md). No file
# and nothing on the network goes in: every text is escaped and weasyprint's URL fetcher refuses every URL.

import base64
import html
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

MAX_SPEC = 60_000           # characters of the JSON spec
MAX_HTML = 80_000           # characters of a slide written as HTML
PAGE_CSS = "<style>@page { size: 1600px 900px; margin: 0; }</style>"
# LaTeX symbols of the short formulas the models write in plain text ($\\rightarrow$, $4.0^\\circ\\text{C}$, $30\\%$): drawn as
# text, since a slide has no math layout (the same rule as the web UI's chat text)
TEX = {"rightarrow": "\u2192", "to": "\u2192", "leftarrow": "\u2190", "gets": "\u2190", "Rightarrow": "\u21d2",
       "Leftarrow": "\u21d0", "leftrightarrow": "\u2194", "Leftrightarrow": "\u21d4", "uparrow": "\u2191",
       "downarrow": "\u2193", "times": "\u00d7", "div": "\u00f7", "cdot": "\u00b7", "le": "\u2264", "leq": "\u2264",
       "ge": "\u2265", "geq": "\u2265", "ne": "\u2260", "neq": "\u2260", "approx": "\u2248", "pm": "\u00b1",
       "infty": "\u221e", "sim": "\u223c", "circ": "\u00b0", "degree": "\u00b0", "mu": "\u03bc", "alpha": "\u03b1",
       "beta": "\u03b2", "Delta": "\u0394", "delta": "\u03b4", "sigma": "\u03c3", "lambda": "\u03bb", "pi": "\u03c0",
       "checkmark": "\u2713", "bullet": "\u2022", "ldots": "\u2026", "cdots": "\u22ef", "quad": " ", ",": " "}
COLORS = {                  # card / zone colors: background, border, title
    "purple": ("#F3F0FF", "#DCD5FB", "#6A4BF2"),
    "green": ("#EAF7F0", "#BFE6CF", "#1F7A4D"),
    "blue": ("#EAF2FD", "#C3D8F5", "#1F5FB4"),
    "orange": ("#FFF4E8", "#F6D7B4", "#B5651D"),
    "gray": ("#F4F4F6", "#DEDDE3", "#3D3A4A"),
    "white": ("#FFFFFF", "#DCD5FB", "#1F1B2E"),
}
# color themes: the purple design's colors and what each theme puts in their place (accent, dark banner, light fill, line,
# banner title, light step text)
THEMES = {
    "purple": ("#6A4BF2", "#2B1A63", "#F3F0FF", "#DCD5FB", "#C9BCFF", "#E9E4FF"),
    "blue": ("#1F5FD6", "#0F2A5C", "#EEF4FF", "#CFDDF7", "#A9C4F5", "#DCE8FD"),
    "green": ("#1E8A5A", "#0F3D2A", "#ECF8F1", "#C8E8D6", "#A6DDBF", "#D8F1E3"),
    "mono": ("#2E2E38", "#1A1A22", "#F3F3F5", "#D9D9DE", "#BDBDC6", "#E6E6EA"),
}
LAYOUTS = ("zones", "flow", "compare")
CSS = """
@page { size: 1600px 900px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; width: 1600px; height: 900px; position: relative; font-family: "NanumSquare", "NanumGothic", sans-serif;
       color: #1F1B2E; background: #FFFFFF; overflow: hidden; }
.top { position: absolute; left: 44px; right: 44px; top: 26px; height: 18px; font-size: 13px; font-weight: 700; letter-spacing: 0.3px; }
.sq { display: inline-block; width: 12px; height: 12px; background: #6A4BF2; border-radius: 2px; margin-right: 10px; vertical-align: -1px; }
.nav { position: absolute; right: 0; top: 0; font-weight: 400; color: #5E5A70; }
.nav span { margin-left: 22px; } .nav .on { color: #6A4BF2; font-weight: 700; }
.head { position: absolute; left: 44px; right: 44px; top: 52px; }
h1 { font-size: 40px; font-weight: 800; margin: 0 0 8px; white-space: nowrap; } h1 .acc { color: #6A4BF2; }
.sub { font-size: 16px; color: #5E5A70; margin: 0; }
.main { position: absolute; left: 44px; right: 44px; }
table { border-collapse: separate; border-spacing: 0; table-layout: fixed; width: 100%; }
td { vertical-align: top; padding: 0; }
.col { border: 1.5px solid #DCD5FB; border-radius: 12px; padding: 14px 14px 12px; height: 100%; overflow: hidden; }
.col.accent { border: 2.5px solid #6A4BF2; }
.ch { font-size: 15px; font-weight: 800; margin-bottom: 10px; white-space: nowrap; overflow: hidden; }
.ch .bar { display: inline-block; width: 4px; height: 15px; background: #6A4BF2; margin-right: 8px; border-radius: 1px; vertical-align: -2px; }
.ch .note { font-size: 11px; font-weight: 400; color: #8A8699; margin-left: 10px; }
.banner { background: #2B1A63; color: #FFFFFF; border-radius: 9px; padding: 10px 16px; margin-bottom: 10px; }
.banner b { color: #C9BCFF; font-size: 17px; margin-right: 14px; } .banner span { font-size: 12.5px; }
.cards { border-spacing: 8px; margin: -8px; width: calc(100% + 16px); }
.card { border-radius: 8px; padding: 9px 11px; border: 1.2px solid; position: relative; }
.card .t { font-size: 14px; font-weight: 800; padding-right: 54px; } .card .s { font-size: 11.5px; color: #5E5A70; margin: 2px 0 4px; font-weight: 700; }
.card .nb { padding-right: 0; }
.card ul { margin: 2px 0 0; padding: 0; list-style: none; } .card li { font-size: 11px; color: #3D3A4A; line-height: 1.45; }
.card li:before { content: "·  "; color: #8A8699; }
.badge { position: absolute; top: 8px; right: 9px; font-size: 10px; border: 1px solid #3D3A4A; border-radius: 9px; padding: 1px 7px; background: #FFFFFF; }
.barline { background: #F3F0FF; border-radius: 8px; padding: 7px 14px; margin-top: 8px; font-size: 12px; color: #3D3A4A; }
.barline b { color: #6A4BF2; font-size: 13.5px; margin-right: 14px; }
.link { text-align: center; vertical-align: middle; font-size: 10.5px; color: #B5651D; font-weight: 700; }
.link div { margin: 8px 0; } .flowcol { vertical-align: middle; } .flowlink { font-size: 13px; } .flowlink .arrow { font-size: 30px; } .link .arrow { font-size: 16px; line-height: 1; margin: 0; }
.flow { position: absolute; left: 44px; right: 44px; border: 1.5px solid #DCD5FB; border-radius: 12px; padding: 12px 18px 14px; }
.step { background: #F3F0FF; border-radius: 9px; padding: 9px 10px; text-align: center; }
.step .t { font-size: 14px; font-weight: 800; } .step .s { font-size: 11px; color: #5E5A70; margin-top: 3px; }
.step.on { background: #6A4BF2; color: #FFFFFF; } .step.on .s { color: #E9E4FF; }
.sarrow { text-align: center; vertical-align: middle; color: #6A4BF2; font-size: 18px; font-weight: 800; }
.fnote { border: 1.5px dashed #6A4BF2; border-radius: 9px; padding: 8px 12px; }
.fnote .t { font-size: 13.5px; font-weight: 800; color: #6A4BF2; } .fnote .s { font-size: 11px; color: #3D3A4A; margin-top: 3px; }
.cmp { width: 100%; border-collapse: separate; border-spacing: 0; table-layout: fixed; border: 1.5px solid #DCD5FB; border-radius: 12px; overflow: hidden; }
.cmp th { background: #6A4BF2; color: #FFFFFF; font-size: 19px; font-weight: 800; padding: 15px 18px; text-align: left; }
.cmp td { font-size: 16.5px; padding: 15px 18px; line-height: 1.4; border-top: 1px solid #DCD5FB; color: #3D3A4A; vertical-align: middle; }
.cmp tr:nth-child(even) td { background: #FAFAFC; }
.cmp td.k { font-weight: 800; color: #1F1B2E; } .cmp td.hl { background: #F3F0FF; color: #6A4BF2; font-weight: 800; }
.cmp th.hl { background: #2B1A63; }
.bigstep { background: #F3F0FF; border-radius: 12px; padding: 22px 16px; text-align: center; }
.bigstep .t { font-size: 20px; font-weight: 800; } .bigstep .s { font-size: 14px; color: #5E5A70; margin-top: 8px; line-height: 1.45; }
.bigstep.on { background: #6A4BF2; color: #FFFFFF; } .bigstep.on .s { color: #E9E4FF; }
.bigarrow { text-align: center; vertical-align: middle; color: #6A4BF2; font-size: 30px; font-weight: 800; }
.foot { position: absolute; left: 44px; right: 44px; bottom: 30px; font-size: 10px; color: #8A8699; white-space: nowrap; overflow: hidden; }
.footer { position: absolute; left: 44px; right: 44px; bottom: 12px; font-size: 10.5px; color: #8A8699; letter-spacing: 0.4px; }
.footer .pg { position: absolute; right: 0; top: 0; }
"""


def _e(v):
    """
    in:  v — any value of the spec
    out: its text, HTML-escaped (the spec is never read as HTML)
    """
    return html.escape("" if v is None else str(v))


def _texts(v, name, cap=12):
    """
    in:  v — a list of strings (or None); name — for the message; cap — most items kept
    out: the list (raises ToolError for another type)
    """
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, (str, int, float)) for x in v):
        raise ToolError("%s: a list of strings" % name)
    return [str(x) for x in v[:cap]]


def _card(c, k=1.0, min_h=0):
    """
    in:  c — {title, subtitle, items, badge, color}; k — type scale (1 = the design's sizes; larger when the column has room);
         min_h — the card's least height in px (0 = as tall as its content)
    out: the card's HTML
    """
    if not isinstance(c, dict):
        raise ToolError("cards: objects {title, subtitle, items, badge, color}")
    bg, line, ink = COLORS.get(c.get("color") or "white", COLORS["white"])
    out = '<div class="card" style="background:%s;border-color:%s;padding:%.1fpx %.1fpx%s">' % (
        bg, line, 9 * k, 11 * k, ";min-height:%dpx" % min_h if min_h else "")
    if c.get("badge"):
        out += '<span class="badge">%s</span>' % _e(c["badge"])
    out += '<div class="t%s" style="color:%s;font-size:%.1fpx">%s</div>' % ("" if c.get("badge") else " nb", ink, 14 * k, _e(c.get("title")))
    if c.get("subtitle"):
        out += '<div class="s" style="font-size:%.1fpx">%s</div>' % (11.5 * k, _e(c["subtitle"]))
    items = _texts(c.get("items"), "items", 8)
    if items:
        out += "<ul>" + "".join('<li style="font-size:%.1fpx">%s</li>' % (11 * k, _e(x)) for x in items) + "</ul>"
    return out + "</div>"


def _text_w(t, size):
    """
    in:  t — text; size — type size in px
    out: its estimated width in px (a Korean / CJK glyph about 1 em, other characters about 0.56 em)
    """
    return sum(size if ord(ch) >= 0x1100 else size * 0.56 for ch in str(t or ""))


def _cards_h(rows, card_w, k):
    """
    in:  rows — cards per row; card_w — a card's width in px; k — type scale
    out: the estimated height in px of the card rows at that scale (wrapped lines of title, subtitle and items, padding,
         the gap between rows), rounded up so the type stays inside the column
    """
    total = 0.0
    for r in rows:
        tallest = 0.0
        for c in r:
            if not isinstance(c, dict):
                continue
            inner = max(40.0, card_w - 22 * k - 4)
            h = 18 * k + 3
            h += max(1, -(-int(_text_w(c.get("title"), 14 * k) + (54 if c.get("badge") else 0)) // int(inner))) * 14 * k * 1.3
            if c.get("subtitle"):
                h += max(1, -(-int(_text_w(c["subtitle"], 11.5 * k)) // int(inner))) * 11.5 * k * 1.3 + 6 * k
            for x in (c.get("items") or [])[:8] if isinstance(c.get("items"), list) else []:
                h += max(1, -(-int(_text_w("·  " + str(x), 11 * k)) // int(inner))) * 11 * k * 1.45
            tallest = max(tallest, h)
        total += tallest + 8
    return total * 1.08


def _column(col, height, width_px, fit=False):
    """
    in:  col — {title, note, width, accent, banner {title, text}, grid, cards, bars [{title, text}]}; height, width_px — its
         pixels (more cards than one per row fits in the height go into more columns, as far as the width allows); fit —
         the box as tall as its content (layout flow), not the whole height
    out: the column's HTML
    """
    if not isinstance(col, dict):
        raise ToolError("columns: objects {title, note, width, accent, banner, grid, cards, bars}")
    width = col.get("width") or 1
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not 0.3 <= width <= 4:
        raise ToolError("column width: a number from 0.3 to 4 (relative)")
    grid = col.get("grid") or 1
    if isinstance(grid, bool) or not isinstance(grid, int) or not 1 <= grid <= 4:
        raise ToolError("column grid: cards per row, 1 to 4")
    n_cards = len(col.get("cards") or []) if isinstance(col.get("cards"), list) else 0
    room = height - 40 - (46 if isinstance(col.get("banner"), dict) else 0) - 40 * len(col.get("bars") or [])
    rows_fit = max(1, room // 92)                               # a card of 2-3 lines with its gap
    while grid < 4 and (n_cards + grid - 1) // grid > rows_fit and width_px / (grid + 1) >= 170:
        grid += 1
    out = '<div class="col%s" style="%s">' % (" accent" if col.get("accent") else "", "max-height:%dpx" % height if fit else "height:%dpx" % height)
    out += '<div class="ch"><span class="bar"></span>%s%s</div>' % (
        _e(col.get("title")), '<span class="note">%s</span>' % _e(col["note"]) if col.get("note") else "")
    b = col.get("banner")
    if isinstance(b, dict) and (b.get("title") or b.get("text")):
        out += '<div class="banner"><b>%s</b><span>%s</span></div>' % (_e(b.get("title")), _e(b.get("text")))
    cards = col.get("cards") or []
    if not isinstance(cards, list):
        raise ToolError("cards: a list")
    cards = cards[:12]
    if cards:
        rows = [cards[k:k + grid] for k in range(0, len(cards), grid)]
        # few cards in a tall column: the type grows (up to 2.2 times) as far as the cards still fit its height and the
        # cards share the column's height, so the column is not left mostly empty; flow keeps the design's sizes (its
        # boxes are as tall as their content)
        scale, min_h = 1.0, 0
        if not fit:
            card_w = (width_px - 28 - 8 * (grid - 1)) / grid
            for k in (2.2, 2.0, 1.8, 1.65, 1.5, 1.4, 1.3, 1.2, 1.1):
                if _cards_h(rows, card_w, k) <= room - 26:
                    scale = k
                    break
            min_h = max(0, int((room - 30 - 8 * len(rows)) / len(rows)) - 4)
        out += '<table class="cards">' + "".join(
            "<tr>" + "".join("<td>%s</td>" % _card(c, scale, min_h) for c in r) + "<td></td>" * (grid - len(r)) + "</tr>" for r in rows) + "</table>"
    bars = col.get("bars") or []
    if bars:
        out += "".join('<div class="barline"><b>%s</b>%s</div>' % (_e(x.get("title")), _e(x.get("text"))) for x in bars[:4] if isinstance(x, dict))
    return out + "</div>"


def _links(links, k, cls="link"):
    """
    in:  links — [{from, to, label}]; k — the gap after column k
    out: the HTML of the labeled arrows between columns k and k + 1 (empty space when none)
    """
    rows = []
    for x in links:
        if isinstance(x, dict) and {x.get("from"), x.get("to")} == {k, k + 1}:
            rows.append('<div><div class="arrow">%s</div>%s</div>' % ("→" if x.get("from") == k else "←", _e(x.get("label"))))
    return '<td class="%s" style="width:46px">%s</td>' % (cls, "".join(rows[:4]))


def _table(t, avail_h):
    """
    in:  t — {headers: [..], rows: [[..]], highlight: the column to stress (0-based)}; avail_h — pixels of the body
    out: the comparison table's HTML (layout compare), its type as large as fits in avail_h
    """
    if not isinstance(t, dict):
        raise ToolError("layout compare needs table {headers, rows, highlight}")
    heads = _texts(t.get("headers"), "table headers", 6)
    rows = t.get("rows") or []
    if len(heads) < 2 or not isinstance(rows, list) or not rows:
        raise ToolError("table: 2 to 6 headers and at least one row")
    # the largest type whose estimated height fits: per row its longest cell's wrapped lines (a glyph about 0.8 em,
    # columns of equal width, 32 px of padding), plus the padding and the header row
    col_w = 1512 / len(heads) - 32
    body = [[str(c) for c in r] for r in rows[:12] if isinstance(r, list)]
    size = 10.5
    for sz in (19, 17.5, 16.5, 15, 14, 13, 12, 11):
        pad = 16 if sz >= 15 else 11
        est = sz * 1.45 + 2 * pad + 8
        for r in body:
            lines = max([-(-int(len(c) * sz * 0.8) // int(col_w)) or 1 for c in r] or [1])
            est += lines * sz * 1.45 + 2 * pad
        if est <= avail_h:
            size = sz
            break
    hl = t.get("highlight")
    hl = hl if isinstance(hl, int) and not isinstance(hl, bool) and 0 < hl < len(heads) else -1
    out = '<table class="cmp" style="font-size:%spx"><tr>' % size + "".join('<th%s>%s</th>' % (' class="hl"' if i == hl else "", _e(h)) for i, h in enumerate(heads)) + "</tr>"
    for r in rows[:12]:
        cells = _texts(r, "table row", len(heads))
        cells += [""] * (len(heads) - len(cells))
        out += "<tr>" + "".join('<td class="%s" style="font-size:%spx;padding:%dpx 16px">%s</td>' % (
            "k" if i == 0 else "hl" if i == hl else "", size, 16 if size >= 15 else 11, _e(c)) for i, c in enumerate(cells)) + "</tr>"
    return out + "</table>"


def _html(spec, layout):
    """
    in:  spec — the slide's content (see SCHEMA); layout — zones (columns of cards), flow (columns as numbered steps,
         arrows between all of them unless links say otherwise), compare (spec.table as a comparison table)
    out: the page's HTML
    """
    cols = spec.get("columns") or []
    fl0 = spec.get("flow") if isinstance(spec.get("flow"), dict) else {}
    steps_only = layout == "flow" and not cols and bool(fl0.get("steps"))   # a process given only as flow steps
    if layout == "compare" or steps_only:
        cols = []
    elif not isinstance(cols, list) or not 1 <= len(cols) <= 4:
        raise ToolError("columns: 1 to 4 columns (or, for layout flow, flow.steps; for layout compare, table)")
    links = spec.get("links") or []
    if not isinstance(links, list):
        raise ToolError("links: a list of {from, to, label}")
    if layout == "flow":
        if not links:                                         # a process: every column leads to the next
            links = [{"from": k, "to": k + 1, "label": ""} for k in range(len(cols) - 1)]
        marks = "①②③④"
        cols = [dict(c, title=marks[k] + " " + str(c.get("title") or "")) if isinstance(c, dict) else c for k, c in enumerate(cols)]
    nav = _texts(spec.get("nav"), "nav", 6)
    out = "<html><head><meta charset='utf-8'><style>%s</style></head><body>" % CSS
    out += '<div class="top"><span class="sq"></span>%s<div class="nav">%s</div></div>' % (
        _e(spec.get("label")), "".join('<span%s>%s</span>' % (' class="on"' if i == len(nav) - 1 else "", _e(n)) for i, n in enumerate(nav)))
    out += '<div class="head"><h1>%s%s</h1>' % (_e(spec.get("title")), ' <span class="acc">%s</span>' % _e(spec["title_accent"]) if spec.get("title_accent") else "")
    if spec.get("subtitle"):
        out += '<p class="sub">%s</p>' % _e(spec["subtitle"])
    out += "</div>"
    fl = spec.get("flow")
    steps = [x for x in (fl.get("steps") or [])[:7] if isinstance(x, dict)] if isinstance(fl, dict) else []
    big = steps if steps_only else []                          # the steps fill the body; no band below
    if steps_only:
        steps = []
    notes = _texts(spec.get("footnotes"), "footnotes", 4)
    # vertical layout: header to 152, the flow band (when any) above the footnotes and footer, the zones between
    bottom = 50 if notes else 34
    flow_h = 112 if steps else 0
    top = 158 if spec.get("subtitle") else 122
    main_bottom = bottom + (flow_h + 12 if steps else 0)
    weights = []
    for c in cols:
        w = c.get("width") if isinstance(c, dict) else 1
        weights.append(w if isinstance(w, (int, float)) and not isinstance(w, bool) and 0.3 <= w <= 4 else 1)
    avail = 1512 - 46 * (len(cols) - 1)
    if layout == "compare":
        t = spec.get("table") if isinstance(spec.get("table"), dict) else spec if spec.get("headers") else None
        out += '<div class="main" style="top:%dpx;bottom:%dpx">%s</div>' % (top, main_bottom, _table(t, 900 - top - main_bottom))
    elif big:
        out += '<div class="main" style="top:%dpx;bottom:%dpx"><div class="ch"><span class="bar"></span>%s</div>' % (top, main_bottom, _e(fl.get("title")))
        out += '<table style="margin-top:%dpx"><tr>' % max(0, (900 - top - main_bottom - 60 - 170) // 2)   # the row about 170 px tall, centered
        for k, x in enumerate(big):
            if k:
                out += '<td class="bigarrow" style="width:40px">→</td>'
            out += '<td style="vertical-align:middle"><div class="bigstep%s"><div class="t">%s</div><div class="s">%s</div></div></td>' % (
                " on" if x.get("highlight") else "", _e(x.get("title")), _e(x.get("text")))
        out += "</tr></table></div>"
    else:
        out += '<div class="main" style="top:%dpx;bottom:%dpx"><table style="height:%dpx"><tr>' % (top, main_bottom, 900 - top - main_bottom)
    for k, c in enumerate(cols):
        wpx = int(avail * weights[k] / sum(weights))
        flow = layout == "flow"
        out += '<td style="width:%dpx"%s>%s</td>' % (wpx, ' class="flowcol"' if flow else "", _column(c, 900 - top - main_bottom, wpx - 30, flow))
        if k + 1 < len(cols):
            out += _links(links, k, "link flowlink" if flow else "link")
    if layout != "compare" and not big:
        out += "</tr></table></div>"
    if steps:
        out += '<div class="flow" style="bottom:%dpx;height:%dpx"><div class="ch"><span class="bar"></span>%s</div><table><tr>' % (bottom, flow_h, _e(fl.get("title")))
        for k, x in enumerate(steps):
            if k:
                out += '<td class="sarrow" style="width:30px">→</td>'
            out += '<td><div class="step%s"><div class="t">%s</div><div class="s">%s</div></div></td>' % (
                " on" if x.get("highlight") else "", _e(x.get("title")), _e(x.get("text")))
        n = fl.get("note")
        if isinstance(n, dict) and (n.get("title") or n.get("text")):
            out += '<td style="width:14px"></td><td style="width:230px"><div class="fnote"><div class="t">%s</div><div class="s">%s</div></div></td>' % (
                _e(n.get("title")), _e(n.get("text")))
        out += "</tr></table></div>"
    if notes:
        out += '<div class="foot">%s</div>' % "   ".join(_e(x) for x in notes)
    out += '<div class="footer"><span>%s</span><span class="pg">%s</span></div>' % (_e(spec.get("footer")), _e(spec.get("page")))
    return out + "</body></html>"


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


def _pics_named(s):
    """
    in:  s — markdown that may hold data: pictures
    out: the markdown with each picture's data replaced by a note, so a kept source stays short: a later call names the
         picture again by its file link (/v1/qml/attachments/ID/content)
    """
    return re.sub(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+", "PICTURE-GIVE-ITS-FILE-LINK-AGAIN", s)


def _refuse(url, *args, **kwargs):
    """
    in:  url — a resource the HTML names
    out: none (raises: the slide uses no outside resource)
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


def _name_of(title, fmt):
    """
    in:  title — the slide's title (may be empty); fmt — png / pdf
    out: a file name: the title's letters, digits, spaces, '-' and '_' (spaces as '_'), at most 60 characters
    """
    base = re.sub(r"[^\w\- ]", "", title or "", flags=re.UNICODE).strip().replace(" ", "_")[:60] or "slide"
    return base + "." + fmt


def _title_of(page):
    """
    in:  page — HTML text
    out: the text of its <title>, else of its first <h1>, without tags ("" when it has neither)
    """
    m = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I) or re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S | re.I)
    return html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).strip() if m else ""


def _tex_text(f):
    """
    in:  f — the inside of $...$
    out: the formula as text (sup / sub tags), or None when it has a command not known here (then it stays as written)
    """
    t = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox|operatorname)\s*\{([^{}]*)\}", r"\1", f)
    t = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "\u00b0", t)
    t = re.sub(r"\\([%$#&_{}])", r"\1", t)
    t = re.sub(r"\\([A-Za-z]+|,)", lambda m: TEX.get(m.group(1), "\0"), t)
    if "\0" in t or "\\" in t:
        return None
    t = re.sub(r"\^\{([^{}]*)\}", r"<sup>\1</sup>", t)
    t = re.sub(r"_\{([^{}]*)\}", r"<sub>\1</sub>", t)
    t = re.sub(r"\^([\w.+-])", r"<sup>\1</sup>", t)
    t = re.sub(r"_(\w)", r"<sub>\1</sub>", t)
    return None if re.search(r"[{}^]", t) else " ".join(t.split())


def _tex(page):
    """
    in:  page — HTML text
    out: the text with short formulas ($...$ with a LaTeX command, a power or an index) as text; "$5 and $10" and
         formulas with unknown commands stay as they are
    """
    def one(m):
        if not re.search(r"[\\^_]", m.group(1)):
            return m.group(0)
        t = _tex_text(m.group(1))
        return m.group(0) if t is None else t
    return re.sub(r"\$([^$\n<>]{1,120})\$", one, page)


def _render(page, fmt, title, pages_ok):
    """
    in:  page — the whole HTML; fmt — png / pdf; title — for the file name; pages_ok — a page longer than one slide is
         cut to the first page (the JSON design); False: refused with the reason (HTML the model wrote)
    out: MCP content: a short text and the slide as a resource blob
    """
    try:
        import weasyprint
    except ImportError:
        raise ToolError("slides need the weasyprint package on the server")
    doc = weasyprint.HTML(string=page, url_fetcher=_no_fetch).render()
    if len(doc.pages) > 1 and not pages_ok:
        raise ToolError("the slide runs past one 1600x900 page (%d pages): nothing was made. Write the HTML again with less "
                        "text, smaller type or a tighter layout so everything fits in 1600x900" % len(doc.pages))
    note = "" if len(doc.pages) == 1 else " (the content runs past one slide: only the first page is kept; use fewer cards or items)"
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "s.pdf")
        doc.copy(doc.pages[:1]).write_pdf(pdf)
        out = pdf
        if fmt == "png":
            r = subprocess.run(["pdftoppm", "-r", "192", "-png", "-singlefile", "-f", "1", "-l", "1", pdf, os.path.join(d, "s")],
                               capture_output=True, timeout=60)
            if r.returncode != 0:
                raise ToolError("pdftoppm: " + r.stderr.decode(errors="replace")[:200])
            out = os.path.join(d, "s.png")
        with open(out, "rb") as f:
            data = f.read()
    name = _name_of(title, fmt)
    return [{"type": "text", "text": "made the slide %s (%d KB)%s" % (name, max(1, len(data) // 1024), note)},
            {"type": "resource", "resource": {"uri": "file:///" + name, "mimeType": "image/png" if fmt == "png" else "application/pdf",
                                              "blob": base64.b64encode(data).decode()}}]


# ---- deck from markdown: the model writes the content, the design is fixed here (PDF by weasyprint, PPTX by pandoc)

# the page frame: the tool's, after any template, so a template cannot change the slide size
FRAME_CSS = """
@page { size: 1600px 900px; margin: 0; }
html, body { margin: 0 !important; padding: 0 !important; }
.slide { width: 1600px !important; height: 900px !important; overflow: hidden !important; position: relative;
         page-break-after: always; box-sizing: border-box !important; margin: 0 !important; }
"""
# layout and type sizes only (no colors, backgrounds or borders), under every template: what a template leaves out
# (a row of cards, the size of a title) still gets a sound layout
BASE_CSS = """
* { box-sizing: border-box; }
body { font-family: "NanumSquare", "NanumGothic", sans-serif; }
.slide { padding: 4rem 5rem 4.4rem; display: flex; flex-direction: column; }
.title { font-size: 3.4rem; margin: 0 0 0.75rem; line-height: 1.2; }
.lead { font-size: 1.8rem; margin: 0; line-height: 1.4; }
.content { flex: 1 1 auto; display: flex; flex-direction: column; justify-content: center; font-size: 1.8rem; line-height: 1.5; padding-top: 1.5rem; }
.content p { margin: 0 0 1rem; } .content li { margin: 0 0 0.6rem; }
figure.pic { margin: 0 0 1rem; text-align: center; } figure.pic img { max-width: 100%; max-height: 30rem; object-fit: contain; }
figure.pic figcaption { font-size: 1.3rem; margin-top: 0.4rem; }
.cards, .kpis, .steps, .cols { display: flex; gap: 1.5rem; margin-bottom: 1rem; }
.card, .kpi, .step, .col { flex: 1 1 0; min-width: 0; padding: 1.5rem; }
.card { font-size: 1.55rem; } .card-title { font-size: 2rem; margin: 0 0 0.8rem; }
.step { text-align: center; font-size: 1.7rem; } .num { display: block; font-size: 2rem; font-weight: 800; margin-bottom: 0.6rem; }
.arrow { flex: 0 0 auto; align-self: center; font-size: 2.4rem; }
.kpi { text-align: center; } .value { font-size: 4.5rem; font-weight: 800; line-height: 1.1; } .label { font-size: 1.55rem; margin-top: 0.8rem; }
table.data { width: 100%; border-collapse: collapse; font-size: 1.55rem; } table.data th, table.data td { padding: 0.9rem 1.2rem; text-align: left; }
.chart table { width: 100%; border-collapse: collapse; table-layout: fixed; } .chart td { vertical-align: bottom; text-align: center; padding: 0 1.4rem; }
.caption { font-size: 1.7rem; font-weight: 800; margin-bottom: 0.8rem; } .bar-value { font-size: 1.7rem; font-weight: 800; }
.bar-fill { margin: 0 12%; } .bar-label { font-size: 1.55rem; padding-top: 0.6rem !important; }
.page { position: absolute; right: 2.75rem; bottom: 1.6rem; font-size: 1.1rem; }
.card, .kpi, .step, .col, .bar, .bar-label, .chart, .cards, .kpis, .steps, .cols, .content, .title, .lead { position: relative; }
"""
# the design used when the call gives no template; a template the model writes styles the same classes (TEMPLATE_DOC)
DEFAULT_CSS = """
* { box-sizing: border-box; }
body { font-family: "NanumSquare", "NanumGothic", sans-serif; color: #1F1B2E; }
.slide { background: #FFFFFF; padding: 4rem 5rem 4.4rem; display: flex; flex-direction: column; border-top: 0.75rem solid #6A4BF2; }
.title { font-size: 3.6rem; font-weight: 800; margin: 0 0 0.75rem; line-height: 1.2; }
.lead { font-size: 1.9rem; color: #5E5A70; margin: 0; line-height: 1.4; }
.content { flex: 1 1 auto; display: flex; flex-direction: column; justify-content: center; font-size: 1.9rem; line-height: 1.5; padding-top: 1.5rem; }
.content p { margin: 0 0 1.1rem; } .content ul, .content ol { margin: 0 0 1.1rem; padding-left: 1.2em; } .content li { margin: 0 0 0.75rem; }
li.sub { margin-left: 1.3em; font-size: 0.88em; color: #3D3A4A; }
strong { color: #6A4BF2; } code { background: #F3F0FF; padding: 0 0.25rem; border-radius: 0.25rem; }
.cards { display: flex; gap: 1.5rem; margin-bottom: 1.1rem; }
.card { flex: 1 1 0; background: #F7F5FF; border: 2px solid #DCD5FB; border-top: 0.5rem solid #6A4BF2; border-radius: 1rem; padding: 1.75rem; font-size: 1.6rem; }
.card-title { font-size: 2.1rem; margin: 0 0 1rem; color: #2B1A63; }
.card ul { margin: 0; }
.cols { display: flex; gap: 2.5rem; } .col { flex: 1 1 0; background: #FAFAFC; border-radius: 1rem; padding: 1.75rem; }
.steps { display: flex; align-items: stretch; margin-bottom: 1.1rem; }
.step { flex: 1 1 0; background: #F3F0FF; border-radius: 1rem; padding: 1.9rem 1rem; text-align: center; font-size: 1.75rem; font-weight: 700; }
.num { display: block; width: 3.6rem; height: 3.6rem; line-height: 3.6rem; margin: 0 auto 1rem; border-radius: 50%; background: #6A4BF2; color: #FFFFFF; font-weight: 800; }
.arrow { flex: 0 0 auto; align-self: center; color: #6A4BF2; font-size: 2.5rem; font-weight: 800; padding: 0 0.6rem; }
table.data { width: 100%; border-collapse: collapse; margin-bottom: 1.1rem; font-size: 1.6rem; }
table.data th { background: #6A4BF2; color: #FFFFFF; font-weight: 800; padding: 1rem 1.25rem; text-align: left; }
table.data td { padding: 0.95rem 1.25rem; border-bottom: 1.5px solid #DCD5FB; vertical-align: top; }
table.data tr:nth-child(even) td { background: #F7F5FF; } table.data td:first-child { font-weight: 800; color: #2B1A63; }
.chart table { width: 100%; border-collapse: collapse; table-layout: fixed; }
.chart td { vertical-align: bottom; text-align: center; padding: 0 1.4rem; }
.caption { font-size: 1.75rem; font-weight: 800; color: #2B1A63; margin-bottom: 0.9rem; }
.bar-value { font-size: 1.75rem; font-weight: 800; color: #2B1A63; margin-bottom: 0.5rem; }
.bar-fill { background: #6A4BF2; border-radius: 0.6rem 0.6rem 0 0; margin: 0 12%; }
.bar.max .bar-fill { background: #2B1A63; }
.bar-label { border-top: 3px solid #3D3A4A; padding-top: 0.75rem !important; font-size: 1.6rem; color: #3D3A4A; }
.kpis { display: flex; gap: 1.75rem; margin-bottom: 1.5rem; }
.kpi { flex: 1 1 0; min-width: 0; border: 2px solid #DCD5FB; border-radius: 1.1rem; padding: 2.75rem 1.5rem; text-align: center; background: #F7F5FF; }
.value { font-size: 4.75rem; font-weight: 800; color: #6A4BF2; line-height: 1.1; }
.label { font-size: 1.6rem; color: #3D3A4A; margin-top: 0.9rem; }
.slide.cover { background: #2B1A63; color: #FFFFFF; justify-content: center; padding: 0 8rem; border-top: 0; }
.cover .title { font-size: 5rem; } .cover .lead { color: #C9BCFF; font-size: 2.25rem; }
.cover .content { color: #E9E4FF; flex: 0 0 auto; padding-top: 2.5rem; } .cover strong { color: #FFFFFF; }
.slide.dark { background: #1F1B2E; color: #FFFFFF; } .dark .lead { color: #C9BCFF; } .dark .card, .dark .kpi, .dark .col { background: #2B2640; border-color: #3D3760; color: #FFFFFF; }
.dark .card-title, .dark .bar-value, .dark .caption { color: #C9BCFF; } .dark .label, .dark .bar-label { color: #E9E4FF; }
.dark table.data td { color: #FFFFFF; border-color: #3D3760; } .dark table.data tr:nth-child(even) td { background: #2B2640; }
.dark table.data td:first-child { color: #C9BCFF; } .dark strong { color: #C9BCFF; }
.page { position: absolute; right: 2.75rem; bottom: 1.6rem; font-size: 1.1rem; color: #8A8699; } .cover .page { display: none; }
"""
TEMPLATE_DOC = (
    "template: the deck's design as one HTML document whose <style> styles the HTML the tool makes from the markdown "
    "(its <body> is not used). Every slide is <section class=\"slide KIND ...\"> (KIND: cover for the title slide, else "
    "slide-text, slide-cards, slide-steps, slide-kpi, slide-chart, slide-table or slide-cols by its first content; plus "
    "classes from '# title {.name}', e.g. {.dark}) holding <h1 class=\"title\">, <p class=\"lead\">, "
    "<div class=\"content\"> and <div class=\"page\">. Inside .content: p, ul / ol with li (li.sub nested); "
    ".cards > .card > h3.card-title + content; .steps > .step > span.num + div, with div.arrow between steps; "
    ".kpis > .kpi > div.value + div.label; .chart > div.caption + table (td.bar (td.bar.max for the largest) > "
    "div.bar-value + div.bar-fill, then td.bar-label); table.data with th / td; .cols > .col; figure.pic > img + figcaption. A row of cards, steps or KPI "
    "numbers holds 1 to 6 items and has the class n2 .. n6 for 2 to 6: lay it out to fill the width for any count "
    "(e.g. display: flex with flex: 1 1 0 on the items), not a fixed number of columns. The slide is 1600x900 px; "
    "give sizes in rem (1rem = 16px; the tool makes rem smaller when a slide's text does not fit). Fonts NanumSquare, "
    "NanumGothic; no URLs or web fonts; pictures only as the markdown picture lines")
MAX_TEMPLATE = 60_000       # characters of a template
MAX_MD = 200_000            # characters of a deck written as markdown
MAX_SLIDES = 40             # slides in one deck
FITS = (1.6, 1.45, 1.3, 1.18, 1.08, 1.0, 0.92, 0.84, 0.76, 0.68, 0.6)   # type scales, largest first: a slide gets the largest that fits


def _md_inline(s):
    """
    in:  s — one line of markdown text
    out: its HTML (escaped first; **bold**, *italic*, `code`)
    """
    t = html.escape(s.strip(), quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<em>\1</em>", t)
    return t


def _md_slides(md):
    """
    in:  md — the deck: slides apart by a line of ---, and (as pandoc does) by a # or ## heading once the slide has
         content under its title; a heading right after the title with nothing between stays on the slide (its lead)
    out: list of slides, each a list of its lines
    """
    out, cur, fence, body = [], [], False, False
    for ln in md.replace("\r\n", "\n").split("\n"):
        t = ln.strip()
        if t.startswith("```"):
            fence = not fence
        if not fence and re.fullmatch(r"-{3,}", t):
            out.append(cur)
            cur, body = [], False
            continue
        if not fence and re.match(r"#{1,2}\s", t):
            if body:
                out.append(cur)
                cur, body = [], False
        elif t:
            body = True
        cur.append(ln)
    out.append(cur)
    return [s for s in out if any(x.strip() for x in s)]


def _md_blocks(lines):
    """
    in:  lines — the lines of a slide (or of one column / card)
    out: list of blocks: (kind, data); kinds h1, lead, h3, ul, ol, table, chart, kpi, p, cols, notes (lines)
    """
    bl, i = [], 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        m = re.match(r"```\s*(\w*)", s)
        if m:
            kind, body = m.group(1).lower(), []
            for i in range(i + 1, len(lines)):
                if lines[i].strip().startswith("```"):
                    break
                body.append(lines[i])
            i += 1
            if kind == "chart":
                rows, cap = [], ""
                for b in body:
                    if b.strip().startswith("#"):
                        cap = b.strip().lstrip("#").strip()
                    elif ":" in b:
                        k, v = b.rsplit(":", 1)
                        mm = re.search(r"-?\d[\d,]*\.?\d*", v)
                        if mm:
                            rows.append((k.strip(), v.strip(), float(mm.group(0).replace(",", ""))))
                bl.append(("chart", (cap, rows)))
            elif kind == "kpi":
                bl.append(("kpi", [tuple(x.strip() for x in (b.split("|", 1) + [""])[:2]) for b in body if b.strip()]))
            else:
                bl.append(("p", "<code>" + "<br>".join(html.escape(b) for b in body) + "</code>"))
            continue
        m = re.match(r":{3,}\s*\{?\s*\.?(\w+)", s)
        if m:
            # a fenced div (pandoc): columns holds column divs; notes are for the speaker (PPTX only)
            name, depth, inner = m.group(1), 1, []
            for i in range(i + 1, len(lines)):
                t = lines[i].strip()
                if re.match(r":{3,}\s*\S", t):
                    depth += 1
                elif re.fullmatch(r":{3,}", t):
                    depth -= 1
                    if depth == 0:
                        break
                inner.append(lines[i])
            i += 1
            if name == "columns":
                cols, cur, d = [], None, 0
                for t in inner:
                    ts = t.strip()
                    if d == 0 and re.match(r":{3,}\s*\{?\s*\.?column\b", ts):
                        cur, d = [], 1
                        continue
                    if re.match(r":{3,}\s*\S", ts):
                        d += 1
                    elif re.fullmatch(r":{3,}", ts):
                        d -= 1
                        if d == 0:
                            cols.append(cur)
                            cur = None
                            continue
                    if cur is not None:
                        cur.append(t)
                bl.append(("cols", [_md_blocks(c) for c in cols] or [_md_blocks(inner)]))
            elif name == "notes":
                bl.append(("notes", [t for t in inner if t.strip()]))
            else:
                bl.extend(_md_blocks(inner))
            continue
        m = re.fullmatch(r"!\[([^\]]*)\]\((data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+)\)", s, re.I)
        if m:
            bl.append(("img", (m.group(1).strip(), m.group(2))))   # a picture of its own line
            i += 1
            continue
        if s.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|?[\s:|-]+\|?", lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            bl.append(("table", (rows[0], rows[2:])))
            continue
        m = re.match(r"(#{1,6})\s+(.*)", s)
        if m:
            bl.append(("h1" if len(m.group(1)) <= 2 else "h3", m.group(2).strip()))
            i += 1
            continue
        if s.startswith(">"):
            bl.append(("lead", s.lstrip(">").strip()))
            i += 1
            continue
        m = re.match(r"([-*+]|\d+[.)])\s+", s)
        if m:
            kind, items = ("ol" if m.group(1)[0].isdigit() else "ul"), []
            while i < len(lines):
                t = lines[i]
                mm = re.match(r"(\s*)([-*+]|\d+[.)])\s+(.*)", t)
                if not mm:
                    if t.strip() and items and t.startswith((" ", "\t")):
                        items[-1] = (items[-1][0], items[-1][1] + " " + t.strip())
                        i += 1
                        continue
                    break
                items.append((len(mm.group(1).expandtabs(4)) >= 2, mm.group(3)))
                i += 1
            bl.append((kind, items))
            continue
        para = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"(#{1,6}\s|>|[-*+]\s|\d+[.)]\s|\||```|:::)", lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        bl.append(("p", " ".join(para)))
    return bl


def _md_html(blocks):
    """
    in:  blocks — from _md_blocks (without the slide's title and lead)
    out: HTML of the content in the classes of TEMPLATE_DOC: ### headings become cards side by side (each with the
         blocks under it), a numbered list of up to 6 short items a row of steps, chart a bar chart, kpi big numbers,
         tables table.data
    """
    out, i = [], 0
    while i < len(blocks):
        kind, d = blocks[i]
        if kind == "h3":
            cards = []
            while i < len(blocks) and blocks[i][0] == "h3":
                j = i + 1
                while j < len(blocks) and blocks[j][0] not in ("h3", "cols", "notes"):
                    j += 1
                cards.append('<div class="card"><h3 class="card-title">%s</h3>%s</div>' % (_md_inline(blocks[i][1]), _md_html(blocks[i + 1:j])))
                i = j
            out.append('<div class="cards%s">%s</div>' % (_md_count(len(cards)), "".join(cards)))
            continue
        if kind == "ul" or (kind == "ol" and not _md_steps(d)):
            out.append(('<ul>%s</ul>' if kind == "ul" else '<ol>%s</ol>') %
                       "".join('<li%s>%s</li>' % (' class="sub"' if sub else "", _md_inline(t)) for sub, t in d))
        elif kind == "ol":
            steps = ['<div class="step"><span class="num">%d</span><div>%s</div></div>' % (n + 1, _md_inline(t)) for n, (_, t) in enumerate(d)]
            out.append('<div class="steps%s">%s</div>' % (_md_count(len(steps)), '<div class="arrow">\u2192</div>'.join(steps)))
        elif kind == "table":
            head, rows = d
            out.append('<table class="data"><tr>%s</tr>%s</table>' % ("".join("<th>%s</th>" % _md_inline(c) for c in head),
                       "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % _md_inline(c) for c in r) for r in rows)))
        elif kind == "chart":
            cap, rows = d
            if rows:
                top = max(abs(r[2]) for r in rows) or 1.0
                big = max(range(len(rows)), key=lambda k: rows[k][2])
                bars = "".join('<td class="bar%s"><div class="bar-value">%s</div><div class="bar-fill" style="height:%.2frem"></div></td>' %
                               (" max" if k == big else "", _md_inline(v), max(0.25, 20.0 * abs(x) / top)) for k, (_, v, x) in enumerate(rows))
                labs = "".join('<td class="bar-label">%s</td>' % _md_inline(lab) for lab, _, _ in rows)
                out.append('<div class="chart">%s<table><tr>%s</tr><tr>%s</tr></table></div>' %
                           ('<div class="caption">%s</div>' % _md_inline(cap) if cap else "", bars, labs))
        elif kind == "kpi":
            # long values (or many cards) get smaller numbers so every card keeps its share of the row
            room = 1400 / max(1, len(d)) - 60
            size = min(1.0, room / (0.7 * 76 * max(1, max(len(v) for v, _ in d))))
            out.append(('<div class="kpis' + _md_count(len(d)) + '">%s</div>') % "".join('<div class="kpi"><div class="value"><span style="font-size:%d%%">%s</span></div>'
                                                              '<div class="label">%s</div></div>' % (round(100 * size), _md_inline(v), _md_inline(l))
                                                              for v, l in d))
        elif kind == "cols":
            out.append('<div class="cols">%s</div>' % "".join('<div class="col">%s</div>' % _md_html(c) for c in d))
        elif kind == "img":
            out.append('<figure class="pic"><img src="%s" alt="%s">%s</figure>' % (d[1], html.escape(d[0]),
                       "<figcaption>%s</figcaption>" % _md_inline(d[0]) if d[0] else ""))
        elif kind == "p":
            out.append("<p>%s</p>" % (d if d.startswith("<code>") else _md_inline(d)))
        elif kind in ("h1", "lead"):
            out.append("<p><strong>%s</strong></p>" % _md_inline(d))
        i += 1
    return "".join(out)


def _md_count(n):
    """
    in:  n — items of a row (cards, steps, KPI numbers)
    out: " n2" .. " n6" (a class a template can lay the row out by), "" for other counts
    """
    return " n%d" % n if 2 <= n <= 6 else ""


def _md_steps(items):
    """
    in:  items — a numbered list's (sub, text) items
    out: True when it is drawn as a row of steps (2 to 6 short items, none nested)
    """
    return 2 <= len(items) <= 6 and not any(sub for sub, _ in items) and max(len(t) for _, t in items) <= 70


def _md_classes(title):
    """
    in:  title — a slide title, maybe ending in pandoc attributes "{.dark .wide}"
    out: (the title without them, the class names in them)
    """
    m = re.search(r"\s*\{([^{}]*)\}\s*$", title)
    if not m:
        return title, []
    return title[:m.start()], [c[1:] for c in m.group(1).split() if re.fullmatch(r"\.[A-Za-z][\w-]{0,30}", c)]


def _md_slide(lines, n, total):
    """
    in:  lines — one slide's lines; n — its number (1-based); total — slides in the deck
    out: (title, HTML of the slide as <section class="slide KIND ...">, see TEMPLATE_DOC)
    """
    blocks = _md_blocks(lines)
    title = lead = ""
    cls = []
    if blocks and blocks[0][0] == "h1":
        title, cls = _md_classes(blocks.pop(0)[1])
    if blocks and blocks[0][0] in ("lead", "h1") and title:
        lead = blocks.pop(0)[1]
    shown = [b for b in blocks if b[0] != "notes"]
    if n == 1 and all(k == "p" for k, _ in shown) and len(shown) <= 2:
        kind = "cover"
    else:
        first = next((k if k != "ol" or _md_steps(d) else "text" for k, d in shown if k in ("h3", "ol", "kpi", "chart", "table", "cols")), "text")
        kind = {"h3": "cards", "ol": "steps"}.get(first, first)
    sec = '<section class="%s">%s%s<div class="content">%s</div><div class="page">%d / %d</div></section>' % (
        " ".join(["slide", kind if kind == "cover" else "slide-" + kind] + [c for c in cls if c != "slide"]),
        '<h1 class="title">%s</h1>' % _md_inline(title) if title else "",
        '<p class="lead">%s</p>' % _md_inline(lead) if lead else "", _md_html(blocks), n, total)
    return title, sec


def _overflows(page):
    """
    in:  page — a rendered weasyprint page (one slide)
    out: True when the slide's text (its .title, .lead or .content and what they hold) does not fit: a box reaches past
         the 1600x900 slide (cut off by the slide's overflow: hidden, so the page count alone does not show it), or a
         box of the content starts above the content's own top or the content above the bottom of the title and lead
         (content centered in too little room spills upward, over the title). A template's decorations (pseudo-elements, shadows) do not count
    """
    todo, inner = [page._page_box], []
    while todo:
        b = todo.pop()
        el = getattr(b, "element", None)
        cls = el.get("class", "").split() if el is not None and hasattr(el, "get") else []
        if any(c in ("title", "lead", "content") for c in cls):
            inner.append((b, getattr(b, "position_y", 0) + b.margin_top if "content" in cls else -1.0))
            continue
        todo.extend(getattr(b, "children", None) or [])
    # the content starts below the title and the lead (a flex column short of room pulls it up over them)
    heads = [b for b, top in inner if top < 0]
    floor = max((getattr(b, "position_y", 0) + b.margin_top + b.border_height() for b in heads), default=0.0)
    if any(top >= 0 and top < floor - 0.5 for _, top in inner):
        return True
    while inner:
        b, top = inner.pop()
        inner.extend((c, top) for c in (getattr(b, "children", None) or []))
        try:
            w, h = b.border_width(), b.border_height()
        except (AttributeError, TypeError):
            continue
        x, y = getattr(b, "position_x", 0) + b.margin_left, getattr(b, "position_y", 0) + b.margin_top
        if y + h > 900.5 or x + w > 1600.5 or x < -0.5 or (top >= 0 and y < top - 0.5):
            return True
    return False


def _template_css(template):
    """
    in:  template — the deck's design: one HTML document with <style> (see TEMPLATE_DOC), or bare CSS
    out: its CSS
    """
    if not isinstance(template, str) or not template.strip():
        raise ToolError("template: one HTML document with a <style> (see the tool's description)")
    if len(template) > MAX_TEMPLATE:
        raise ToolError("template over %d characters" % MAX_TEMPLATE)
    if "<" not in template:
        return template
    css = re.findall(r"<style[^>]*>(.*?)</style>", template, re.S | re.I)
    if not css:
        raise ToolError("template: no <style> in it; put the design in a <style>")
    return _px_rem("\n".join(css))


def _px_rem(css):
    """
    in:  css — a template's CSS
    out: the CSS with type sizes in px written in rem (16px = 1rem), so a template that sized its type in px still gets
         the fitting of _md_deck (larger type on a short slide, smaller on a long one)
    """
    return re.sub(r"(font-size\s*:\s*)(\d+(?:\.\d+)?)px", lambda m: "%s%.4grem" % (m.group(1), float(m.group(2)) / 16), css)


def _md_text(t):
    """
    in:  t — markdown text of one line
    out: the line with short formulas as pandoc text (^sup^, ~sub~)
    """
    def one(m):
        if not re.search(r"[\\^_]", m.group(1)):
            return m.group(0)
        x = _tex_text(m.group(1))
        return m.group(0) if x is None else re.sub(r"<sup>(.*?)</sup>", r"^\1^", re.sub(r"<sub>(.*?)</sub>", r"~\1~", x))
    return re.sub(r"\$([^$\n]{1,120})\$", one, t)


def _md_pandoc(blocks):
    """
    in:  blocks — from _md_blocks
    out: pandoc markdown of them, a blank line between blocks (charts and KPI blocks as tables)
    """
    out = []
    for kind, d in blocks:
        if kind == "h1":
            out.append("# " + _md_text(d))
        elif kind == "h3":
            out.append("### " + _md_text(d))
        elif kind == "lead":
            out.append("> " + _md_text(d))
        elif kind in ("ul", "ol"):
            out.append("\n".join(("    " if sub else "") + ("1. " if kind == "ol" else "- ") + _md_text(t) for sub, t in d))
        elif kind == "table":
            head, rows = d
            line = lambda r: "| " + " | ".join(_md_text(c) for c in r) + " |"
            out.append("\n".join([line(head), "|" + "---|" * len(head)] + [line(r) for r in rows]))
        elif kind == "chart":
            cap, rows = d
            out.append(("**%s**\n\n" % cap if cap else "") + "| | |\n|---|---|\n" + "\n".join("| %s | %s |" % (k, v) for k, v, _ in rows))
        elif kind == "kpi":
            out.append("\n".join("- **%s** %s" % (v, l) for v, l in d))
        elif kind == "cols":
            out.append(":::: columns\n\n" + "\n\n".join("::: column\n\n%s\n\n:::" % _md_pandoc(c) for c in d) + "\n\n::::")
        elif kind == "notes":
            out.append("::: notes\n\n%s\n\n:::" % "\n".join(d))
        elif kind == "img":
            out.append("![%s](%s)" % (_md_text(d[0]), d[1]))
        elif kind == "p":
            out.append(re.sub(r"</?code>", "`", d).replace("<br>", "\n") if d.startswith("<code>") else _md_text(d))
    return "\n\n".join(out)


def _md_pptx(slides, d):
    """
    in:  slides — the deck's slides (lists of lines); d — a temporary directory
    out: path of the PPTX pandoc made, one slide per slide of the deck
    """
    parts = []
    for s in slides:
        blocks = _md_blocks(s)
        if not blocks or blocks[0][0] != "h1":
            parts.append("---")    # no title: pandoc starts the slide on the rule
        parts.append(_md_pandoc(blocks))
    md_path, out = os.path.join(d, "deck.md"), os.path.join(d, "deck.pptx")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
    r = subprocess.run(["pandoc", md_path, "-f", "markdown", "-t", "pptx", "--slide-level=1", "-o", out],
                       capture_output=True, timeout=120)
    if r.returncode != 0:
        raise ToolError("pandoc: " + r.stderr.decode(errors="replace")[:300])
    return out


CHECK_DPI = 48              # raster of the checks (1600x900 px slide -> 800x450)
MIN_CONTRAST = 3.0          # text and the background under it (WCAG large text)
MIN_FILL = 0.2              # the content's text spans at least this share of the room below the title
SMALL_SCALE = 0.76          # a slide fitted only at this type scale or below has small type
SEVERE_CONTRAST = 2.0       # text below this contrast cannot be read: the deck is refused (REFUSE_MAX times)
REFUSE_MAX = 2              # refusals of one deck (by its first title) before it is made with the problems reported
_refused = {}               # first slide title -> refusals so far (this tool process)


def _luma(rgb):
    """
    in:  rgb — (r, g, b) in 0..1
    out: relative luminance (WCAG)
    """
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (f(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _text_boxes(page):
    """
    in:  page — a rendered weasyprint page (one slide)
    out: list of (part, x, y, w, h, rgb): the text pieces of the slide's .title, .lead and .content with their color
    """
    out, todo = [], [(page._page_box, None)]
    while todo:
        b, part = todo.pop()
        el = getattr(b, "element", None)
        cls = el.get("class", "").split() if el is not None and hasattr(el, "get") else []
        part = next((c for c in cls if c in ("title", "lead", "content")), part)
        # the slide's own text: not a template's decoration (::before / ::after content such as a check mark)
        if type(b).__name__ == "TextBox" and part and (b.text or "").strip() and "::" not in (getattr(b, "element_tag", "") or ""):
            try:
                rgb = tuple(b.style["color"].to("srgb").coordinates)[:3]
            except Exception:
                rgb = (0.0, 0.0, 0.0)
            out.append((part, b.position_x, b.position_y, b.width, b.height, rgb))
        todo.extend((c, part) for c in (getattr(b, "children", None) or []))
    return out


def _check(pages, scales, pdf, d):
    """
    in:  pages — the rendered slides (one weasyprint document each); scales — the type scale each was fitted at;
         pdf — the deck's PDF path; d — a temporary directory
    out: (problems, severe, preview): the problems a model can fix, one line per slide ("" when none): text that does not stand
         out from the background under it (measured on a raster of the PDF), little of the slide used, small type;
         severe — the lines of the slides that cannot be read; preview — PNG bytes of all slides side by side, small
         (b"" when it cannot be made), for a model that sees images (qml_serve --tool-images)
    """
    try:
        from PIL import Image
    except ImportError:
        return "", "", b""
    r = subprocess.run(["pdftoppm", "-r", str(CHECK_DPI), "-png", pdf, os.path.join(d, "c")], capture_output=True, timeout=120)
    if r.returncode != 0:
        return "", "", b""
    shots = sorted(f for f in os.listdir(d) if f.startswith("c") and f.endswith(".png"))
    lines, severe = [], []
    for n, (doc, k) in enumerate(zip(pages, scales)):
        if n >= len(shots):
            break
        img = Image.open(os.path.join(d, shots[n])).convert("RGB")
        sx, sy = img.width / 1600.0, img.height / 900.0
        boxes = _text_boxes(doc.pages[0])
        bad = {}
        for part, x, y, w, h, rgb in boxes:
            if w < 4 or h < 4:
                continue
            region = img.crop((int(x * sx), int(y * sy), max(int(x * sx) + 1, int((x + w) * sx)), max(int(y * sy) + 1, int((y + h) * sy))))
            px = sorted(region.getdata(), key=lambda p: sum(p))
            # the background under the text: of a dark and a light share of the box's pixels, the one farther from the
            # text's color (a large glyph can cover most of its box, so neither share alone is safe)
            lt = _luma(rgb)
            lb = max((_luma(tuple(c / 255.0 for c in q)) for q in (px[len(px) // 5], px[len(px) * 4 // 5])), key=lambda v: abs(v - lt))
            ratio = (max(lt, lb) + 0.05) / (min(lt, lb) + 0.05)
            if ratio < MIN_CONTRAST:
                bad[part] = min(ratio, bad.get(part, 99.0))
        why = ["%s text barely differs from its background (contrast %.1f:1, needs %.0f:1)" % (p, v, MIN_CONTRAST) for p, v in bad.items()]
        grave = [w for (p, v), w in zip(bad.items(), why) if v < SEVERE_CONTRAST]
        content = [b for b in boxes if b[0] == "content"]
        heads = [b for b in boxes if b[0] != "content"]
        cover = 'class="slide cover' in getattr(doc, "_qml_html", "")
        if content and not cover:
            top = max([y + h for _, _, y, _, h, _ in heads] or [0.0])
            x0 = min(b[1] for b in content); x1 = max(b[1] + b[3] for b in content)
            y0 = min(b[2] for b in content); y1 = max(b[2] + b[4] for b in content)
            fill = (x1 - x0) * (y1 - y0) / max(1.0, 1600.0 * (900.0 - top))
            if fill < MIN_FILL:
                why.append("its content spans only %d%% of the room below the title (much empty space: more facts, larger "
                           "parts or another layout)" % round(100 * fill))
        if k <= SMALL_SCALE:
            why.append("its text fits only in small type (scale %.2f): split it or shorten it" % k)
        if why:
            lines.append("slide %d: %s" % (n + 1, "; ".join(why)))
        if grave:
            severe.append("slide %d: %s" % (n + 1, "; ".join(grave)))
    # the preview: every slide at 480x270, 4 to a row, numbered by place
    cols = min(4, len(shots)) or 1
    sheet = Image.new("RGB", (cols * 480, ((len(shots) + cols - 1) // cols) * 270), "white")
    for n, f in enumerate(shots):
        sheet.paste(Image.open(os.path.join(d, f)).convert("RGB").resize((480, 270)), ((n % cols) * 480, (n // cols) * 270))
    path = os.path.join(d, "preview.png")
    sheet.save(path, optimize=True)
    with open(path, "rb") as f:
        preview = f.read()
    return "\n".join(lines), "\n".join(severe), preview


def _md_deck(md, fmt, title, template=None):
    """
    in:  md — the deck as markdown (see SCHEMA); fmt — pdf | pptx | png (png: one slide only); title — file name ("" = the
         first slide's title); template — the deck's design (see TEMPLATE_DOC; None = DEFAULT_CSS, not for pptx)
    out: MCP content: a short text and the deck as a resource blob
    note: every slide gets the largest type scale (FITS) at which it fits its page, so a short slide fills the page and
          a long one gets smaller type; one too long even at the smallest is refused with its number
    """
    slides = _md_slides(md)
    if not slides:
        raise ToolError("markdown: no slide (write # title lines, slides apart by a line of ---)")
    if len(slides) > MAX_SLIDES:
        raise ToolError("markdown: %d slides, at most %d" % (len(slides), MAX_SLIDES))
    if fmt == "png" and len(slides) > 1:
        raise ToolError("format png is for one slide; a deck of %d slides is pdf or pptx" % len(slides))
    design = BASE_CSS + (DEFAULT_CSS if template is None else _template_css(template))
    titles, check, preview = [], "", b""
    with tempfile.TemporaryDirectory() as d:
        if fmt == "pptx":
            for k, s in enumerate(slides):
                titles.append(_md_slide(s, k + 1, len(slides))[0])
            with open(_md_pptx(slides, d), "rb") as f:
                data = f.read()
            mime = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        else:
            try:
                import weasyprint
            except ImportError:
                raise ToolError("slides need the weasyprint package on the server")
            pages, long, scales = [], [], []
            for k, s in enumerate(slides):
                t, sec = _md_slide(s, k + 1, len(slides))
                titles.append(t)
                for x in FITS:
                    doc = weasyprint.HTML(string="<html><head><style>%s</style><style>%s</style><style>html { font-size: %.2fpx "
                                          "!important; }</style></head><body>%s</body></html>" % (design, FRAME_CSS, 16 * x, _tex(sec)),
                                          url_fetcher=_no_fetch).render()
                    if len(doc.pages) == 1 and not _overflows(doc.pages[0]):
                        break
                if len(doc.pages) > 1 or _overflows(doc.pages[0]):
                    long.append(k + 1)
                doc._qml_html = sec
                pages.append(doc)
                scales.append(x)
            key = next((t for t in titles if t), "")
            if long and _refused.get(key, 0) < REFUSE_MAX:
                _refused[key] = _refused.get(key, 0) + 1
                raise ToolError("slide %s of %d has more than fits on one page even with small type (or parts of it land "
                                "outside their place, e.g. absolutely positioned): nothing was made. Split it into two slides, "
                                "shorten it or change the template, and call again with the whole deck" %
                                (", ".join(str(x) for x in long), len(slides)))
            pdf = os.path.join(d, "s.pdf")
            pages[0].copy([p.pages[0] for p in pages]).write_pdf(pdf)
            check, severe, preview = _check(pages, scales, pdf, d)
            if long:
                # made after REFUSE_MAX refusals: the slides keep their smallest type and the rest is cut off
                check = "\n".join(["slide %d: part of it is cut off or out of place" % x for x in long] + ([check] if check else []))
                severe = severe or "cut off"
            if severe and _refused.get(key, 0) < REFUSE_MAX:
                _refused[key] = _refused.get(key, 0) + 1
                raise ToolError("nothing was made: the user could not use these slides. %s\nFix them in the template or the "
                                "markdown and call again with the whole deck (all its problems: %s)" %
                                (severe, check.replace("\n", "; ")))
            if severe:
                check += "\n(made although these remain after %d tries; tell the user)" % REFUSE_MAX
            _refused.pop(key, None)
            out, mime = pdf, "application/pdf"
            if fmt == "png":
                r = subprocess.run(["pdftoppm", "-r", "192", "-png", "-singlefile", pdf, os.path.join(d, "s")], capture_output=True, timeout=60)
                if r.returncode != 0:
                    raise ToolError("pdftoppm: " + r.stderr.decode(errors="replace")[:200])
                out, mime = os.path.join(d, "s.png"), "image/png"
            with open(out, "rb") as f:
                data = f.read()
    name = _name_of(title or next((t for t in titles if t), "slides"), fmt)
    base = name.rsplit(".", 1)[0]
    # the deck's sources go back too, so a later turn can read them (qml__read_attachment) and change only what is asked
    out = [{"type": "text", "text": "made %s: %d slide%s (%d KB). Its sources are kept with it: %s.md (the content) and%s; "
                                    "to change the deck later, read them and call again with them changed (a new title, "
                                    "e.g. ending in _v2)" % (name, len(slides), "" if len(slides) == 1 else "s", max(1, len(data) // 1024),
                                                             base, " %s_template.html (the design)" % base if template is not None
                                                             else " no template (the default design)") +
                                    ("\nCheck of the rendered slides (the user sees these problems; fix them in the markdown or "
                                     "the template and call again with title %s_v2, at most twice):\n%s" % (base, check) if check
                                     else "\nCheck of the rendered slides: no problem found")},
           {"type": "resource", "resource": {"uri": "file:///" + name, "mimeType": mime, "blob": base64.b64encode(data).decode()}},
           {"type": "resource", "resource": {"uri": "file:///%s.md" % base, "mimeType": "text/markdown",
                                             "blob": base64.b64encode(_pics_named(md).encode()).decode()}}]
    if template is not None:
        out.append({"type": "resource", "resource": {"uri": "file:///%s_template.html" % base, "mimeType": "text/html",
                                                     "blob": base64.b64encode(template.encode()).decode()}})
    if preview and fmt == "pdf":
        out.append({"type": "resource", "resource": {"uri": "file:///%s_preview.png" % base, "mimeType": "image/png",
                                                     "blob": base64.b64encode(preview).decode()}})
    return out


def tool_create(a):
    """
    in:  a — {markdown: the deck (see SCHEMA; format pdf (default) | pptx | png, title, template), or html: the whole slide as an
         HTML document, or spec: the slide's content for the fixed design; format: png |
         pdf (default png), theme: purple | blue | green | mono (default purple), layout: zones | flow | compare (default
         zones); theme and layout only with spec}
    out: MCP content: a short text and the slide as a resource blob
    """
    md = a.get("markdown")
    if md is not None:
        if a.get("html") is not None:
            raise ToolError("give markdown (a deck) or html (one slide), not both")
        if not isinstance(md, str) or not md.strip():
            raise ToolError("markdown: the slides, apart by lines of ---")
        if _text_len(md)[0] > MAX_MD:
            raise ToolError("markdown over %d characters" % MAX_MD)
        fmt = a.get("format") or "pdf"
        if fmt not in ("pdf", "pptx", "png"):
            raise ToolError("format: pdf, pptx or png")
        if a.get("template") is not None and fmt == "pptx":
            raise ToolError("template is for pdf / png; a pptx gets the plain PowerPoint design")
        return _md_deck(md, fmt, a.get("title") if isinstance(a.get("title"), str) else "", a.get("template"))
    fmt = a.get("format") or "png"
    if fmt not in ("png", "pdf"):
        raise ToolError("format: png or pdf")
    page = a.get("html")
    if page is not None:
        if not isinstance(page, str) or not page.strip():
            raise ToolError("html: the whole slide as one HTML document")
        if _text_len(page)[0] > MAX_HTML:
            raise ToolError("html over %d characters" % MAX_HTML)
        # the page is one 1600 x 900 slide whatever the document says about its page
        return _render(PAGE_CSS + _tex(page), fmt, _title_of(page), False)
    spec = a.get("spec")
    if spec is None:
        raise ToolError("give markdown (the slides) or html (one slide as an HTML document)")
    if isinstance(spec, str):
        import json
        try:
            spec = json.loads(spec)
        except ValueError:
            raise ToolError("spec: a JSON object")
    if not isinstance(spec, dict):
        raise ToolError("spec: an object {label, title, title_accent, subtitle, columns, links, flow, footnotes, footer}")
    # the model sometimes puts theme / layout inside spec: taken from there when the arguments lack them
    theme = a.get("theme") or spec.get("theme") or "purple"
    layout = a.get("layout") or spec.get("layout") or "zones"
    if theme not in THEMES:
        raise ToolError("theme: " + ", ".join(THEMES))
    if layout not in LAYOUTS:
        raise ToolError("layout: " + ", ".join(LAYOUTS))
    if len(repr(spec)) > MAX_SPEC:
        raise ToolError("spec over %d characters" % MAX_SPEC)
    page = _html(spec, layout)
    for old, new in zip(THEMES["purple"], THEMES[theme]):    # the theme's colors in place of the purple design's
        page = page.replace(old, new)
    return _render(page, fmt, spec.get("title"), True)


_CARD = {"type": "object", "properties": {
    "title": {"type": "string"}, "subtitle": {"type": "string", "description": "one short line under the title"},
    "items": {"type": "array", "items": {"type": "string"}, "description": "2-4 short bullet lines"},
    "badge": {"type": "string", "description": "a tag at the top right, e.g. 25 Hz+"},
    "color": {"enum": list(COLORS), "description": "card color (default white)"}}, "required": ["title"]}
# the fixed IR design's arguments: tool_create still reads them, but they are not shown to the model
_SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "spec": {"type": "object", "description": "the slide's content; the design is fixed (16:9, purple accent, Korean fonts)",
                 "properties": {
                     "label": {"type": "string", "description": "small section label at the top left, e.g. QML PHYSICAL AI · 기술 구성"},
                     "nav": {"type": "array", "items": {"type": "string"}, "description": "top-right tabs, the last one highlighted"},
                     "title": {"type": "string"}, "title_accent": {"type": "string", "description": "the title's second part, in purple"},
                     "subtitle": {"type": "string", "description": "one sentence under the title"},
                     "columns": {"type": "array", "description": "1-4 zones side by side", "items": {"type": "object", "properties": {
                         "title": {"type": "string"}, "note": {"type": "string", "description": "small gray text after the zone title"},
                         "width": {"type": "number", "description": "relative width (default 1; the main zone e.g. 2)"},
                         "accent": {"type": "boolean", "description": "purple frame for the main zone"},
                         "banner": {"type": "object", "properties": {"title": {"type": "string"}, "text": {"type": "string"}},
                                    "description": "dark strip at the top of the zone"},
                         "grid": {"type": "integer", "description": "cards per row (1-4)"},
                         "cards": {"type": "array", "items": _CARD},
                         "bars": {"type": "array", "items": {"type": "object", "properties": {"title": {"type": "string"}, "text": {"type": "string"}}},
                                  "description": "wide strips at the bottom of the zone"}}}},
                     "links": {"type": "array", "description": "labeled arrows between neighboring columns (0-based)",
                               "items": {"type": "object", "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "label": {"type": "string"}}}},
                     "flow": {"type": "object", "description": "band of steps at the bottom", "properties": {
                         "title": {"type": "string"},
                         "steps": {"type": "array", "items": {"type": "object", "properties": {"title": {"type": "string"}, "text": {"type": "string"},
                                                                                          "highlight": {"type": "boolean"}}}},
                         "note": {"type": "object", "properties": {"title": {"type": "string"}, "text": {"type": "string"}}}}},
                     "table": {"type": "object", "description": "layout compare: headers (first = the item column), rows, "
                                                               "highlight (the column to stress, e.g. our product)",
                               "properties": {"headers": {"type": "array", "items": {"type": "string"}},
                                              "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                                              "highlight": {"type": "integer"}}},
                     "footnotes": {"type": "array", "items": {"type": "string"}},
                     "footer": {"type": "string"}, "page": {"type": "string"}}},
        "format": {"enum": ["png", "pdf"], "description": "png (default) or pdf"},
        "theme": {"enum": list(THEMES), "description": "color theme: purple (default, the company IR design), blue, green, mono"},
        "layout": {"enum": list(LAYOUTS), "description": "zones (default): zones of cards side by side; flow: the columns as numbered "
                                                         "steps of a process with arrows; compare: spec.table as a comparison table"},
    },
    "additionalProperties": False,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "markdown": {"type": "string", "description": "the whole deck as markdown; the design is done for you. Slides apart by a "
                     "line of ---. Each slide: '# title', then '> one key sentence' (optional), then the content: bullet lists; "
                     "'### heading' + its bullets for each card (cards stand side by side); a numbered list of short items for "
                     "process steps; markdown tables for comparisons; a ```chart block of 'label: value' lines (an optional "
                     "'# caption' line first) for a bar chart; a ```kpi block of 'value | label' lines for big numbers; "
                     "'::: columns' with '::: column' parts (each closed by ':::') for side-by-side parts; a line of only "
                     "'![caption](/v1/qml/attachments/ID/content)' for a picture (ID: the label of an attached picture, FILE-n, or "
                     "the id in the link image__create gave; the server puts the picture itself in); '::: notes' for "
                     "speaker notes. A first slide with only a title and a key sentence is the cover. Content: every point "
                     "carries concrete facts (numbers, names, dates, causes and effects, examples), never a bare label; 3-6 "
                     "points per slide or card; longer explanations in '::: notes'; sources on the last slide; when the chat "
                     "holds no material for the topic, find it first (web__search, attached files). To change an earlier "
                     "deck: read its NAME.md and NAME_template.html (files of the chat) with qml__read_attachment, change only "
                     "what is asked, and call again with title NAME_v2"},
        "template": {"type": "string", "description": TEMPLATE_DOC + ". Design it for the deck's topic and audience (colors, "
                     "type, backgrounds, card / chart / KPI / step shapes, a look per KIND); without it a plain default design is used"},
        "format": {"enum": ["pdf", "pptx", "png"], "description": "markdown: pdf (default), pptx (editable PowerPoint) or png "
                   "(one slide only); html: png (default) or pdf"},
        "title": {"type": "string", "description": "file name (default: the first slide's title)"},
        "html": {"type": "string", "description": "only for ONE slide whose design markdown cannot give: the whole slide as one "
                 "HTML document with an inline <style>; the page is 1600x900 px and everything must fit in it. No external "
                 "resources: no URLs, scripts or web fonts; a picture only as <img src=\"/v1/qml/attachments/ID/content\"> "
                 "(ID: FILE-n of an attached picture or the id image__create gave; the server puts it in); fonts NanumSquare, "
                 "NanumGothic. Put the slide's title in <title>"},
    },
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Make presentation slides: a whole deck in ONE call (never one call per slide): the content as "
                          "markdown and your own design for it as template. The tool joins them, fits every slide to 16:9 "
                          "and makes one PDF (or an editable PPTX). Prefer this to diagram__create when the user wants slides "
                          "or an IR-style figure.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": True}}, tool_create)]

if __name__ == "__main__":
    serve("qml-slide", "1.0", TOOLS)
