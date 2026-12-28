# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/music.py — MCP server "music": a song (sung lyrics) or an instrumental piece made by the music model of a
# qml_serve (POST /v1/audio/music, GET /v1/audio/music/{id}, GET .../content, DELETE; docs/manual/generation.md section 8). The
# calling model writes the style and the parts of the lyrics; the tool puts the parts in the order of a song of the asked length, waits
# for the piece and returns it as an MCP resource (qml_serve keeps it as the caller's attachment of the chat and the
# answer's qml.outputs lists it), then deletes the job so the file is kept in one place only. MP3 when ffmpeg is on the
# PATH, otherwise the WAV. The server is named by QML_MUSIC_REMOTE_URL (it may be the one that runs this tool) and signed in with
# the API key in QML_MUSIC_REMOTE_KEY_FILE (tenant "default", user "music-remote"). Python standard library only.

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

REMOTE = os.environ.get("QML_MUSIC_REMOTE_URL", "").rstrip("/")
REMOTE_TENANT, REMOTE_USER = "default", "music-remote"
WAIT_S = 900
POLL_S = 1
PART = 1 << 20
PARTS = {"V1": ("Verse 1", "verse1"), "P": ("Pre-Chorus", "pre_chorus"), "C": ("Chorus", "chorus"), "V2": ("Verse 2", "verse2"),
         "V3": ("Verse 3", "verse3"), "B": ("Bridge", "bridge"), "O": ("Outro", "outro"), "I": ("Intro", None), "N": ("Instrumental", None)}
ORDERS = ((45, "V1 C"), (90, "V1 C O"), (150, "I V1 P C V2 C O"), (210, "I V1 P C V2 P C B C O"), (601, "I V1 P C V2 P C N V3 B C C O"))
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open      # the server is on this host or a private line


def _req(method, path, body=None, timeout=60, part=None):
    """
    in:  method, path — of the music server; body — JSON value or None; timeout — seconds; part — (first, last) byte asked for
    out: the reply's bytes (a failed status raises ToolError with the server's message)
    """
    try:
        with open(os.environ.get("QML_MUSIC_REMOTE_KEY_FILE", ""), "r") as f:
            key = f.read().strip()
    except OSError:
        raise ToolError("music server: QML_MUSIC_REMOTE_KEY_FILE is not readable")
    hd = {"Authorization": "Bearer " + key, "X-QML-Tenant": REMOTE_TENANT, "X-QML-User": REMOTE_USER, "X-QML-Role": "user",
          "User-Agent": "qml-music", "Content-Type": "application/json"}
    if part:
        hd["Range"] = "bytes=%d-%d" % part
    data = None if body is None else json.dumps(body).encode()
    try:
        with _open(urllib.request.Request(REMOTE + path, data, hd, method=method), timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        try:
            m = json.loads(e.read())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            m = ""
        raise ToolError("music server: HTTP %d %s" % (e.code, str(m)[:200]))
    except Exception as e:                             # network, timeout
        raise ToolError("music server: %s: %s" % (type(e).__name__, str(e)[:200]))


def _content(path):
    """
    in:  path — of a completed job
    out: the WAV, read in parts of PART bytes (a private line can lose a long reply); a part that breaks off is read again
    """
    out, size = b"", None
    while size is None or len(out) < size:
        for t in range(3):
            try:
                b = _req("GET", path + "/content", timeout=60, part=(len(out), len(out) + PART - 1))
                break
            except ToolError:
                if t == 2:
                    raise
        if size is None:
            if b[:4] != b"RIFF":
                raise ToolError("music server: not a WAV")
            size = int.from_bytes(b[4:8], "little") + 8
        if not b:
            raise ToolError("music server: the file ended early")
        out += b
    return out


def _lyrics(a, sec):
    """
    in:  a — the call's arguments; sec — the song's length
    out: the lyrics with section tags in the order of a song of this length (the chorus comes back with the same words); "" without words
    """
    got = {}
    for key in [p[1] for p in PARTS.values() if p[1]]:
        v = a.get(key)
        if v is None:
            continue
        if isinstance(v, str):
            v = v.split("\n")
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ToolError(key + ": a list of sung lines")
        got[key] = [x.strip() for x in v if x.strip() and not re.fullmatch(r"\s*\[.*\]\s*", x)]
    if not any(got.values()):
        return ""
    order = next(o for lim, o in ORDERS if sec < lim).split()
    out = []
    for k in order:
        tag, key = PARTS[k]
        if key is None or got.get(key):
            out.append("\n".join(["[%s]" % tag] + (got[key] if key else [])))
    return "\n\n".join(out)


def _mp3(wav):
    """
    in:  wav — the piece
    out: (bytes, extension, MIME type): MP3 192 kbit/s, or the WAV where ffmpeg is missing or fails
    """
    ff = shutil.which("ffmpeg")
    if ff:
        r = subprocess.run([ff, "-v", "error", "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1"], input=wav,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
        if r.returncode == 0 and r.stdout:
            return r.stdout, "mp3", "audio/mpeg"
    return wav, "wav", "audio/wav"


def tool_create(a):
    """
    in:  a — {title, style, language, seconds, verse1, pre_chorus, chorus, verse2, verse3, bridge, outro}
    out: MCP content: a short text and the piece as a resource
    """
    if not REMOTE:
        raise ToolError("music server: QML_MUSIC_REMOTE_URL is not set")
    style, title = a.get("style"), a.get("title") or "music"
    if not isinstance(style, str) or not style.strip():
        raise ToolError("style: text required")
    if not isinstance(title, str):
        raise ToolError("title: text")
    sec = a.get("seconds", 180)
    if isinstance(sec, bool) or not isinstance(sec, (int, float)) or not 10 <= sec <= 600:
        raise ToolError("seconds: 10 to 600")
    text = _lyrics(a, sec)
    body = {"prompt": style.strip()[:1500], "seconds": int(sec)}
    if text:
        body["lyrics"] = text
        lang = a.get("language") or "ko"
        if not isinstance(lang, str) or not re.fullmatch(r"[a-z]{2,3}", lang):
            raise ToolError("language: a code such as ko, en, ja")
        body["vocal_language"] = lang
    t0 = time.time()
    j = json.loads(_req("POST", "/v1/audio/music", body))
    path = "/v1/audio/music/" + j["id"]
    while j.get("status") not in ("completed", "failed"):
        if time.time() - t0 > WAIT_S:
            _req("DELETE", path)
            raise ToolError("music server: not done after %d s" % WAIT_S)
        time.sleep(POLL_S)
        j = json.loads(_req("GET", path))
    if j["status"] == "failed":
        e = j.get("error") or {}
        _req("DELETE", path)
        raise ToolError("music server: failed: " + str(e.get("message") if isinstance(e, dict) else e)[:200])
    data, ext, mime = _mp3(_content(path))
    _req("DELETE", path)                               # the file is kept by the caller's server only
    name = "%s-%s.%s" % (re.sub(r"[^\w]+", "-", title.strip()).strip("-")[:40] or "music", time.strftime("%H%M%S"), ext)
    return [{"type": "text", "text": "made %s of %d s in %.0f s; the user has its player and download button, write no address%s" % ("a song" if text else "an instrumental piece", int(sec), time.time() - t0,
                                                                     ". The lyrics as sung:\n" + text if text else "")},
            {"type": "resource", "resource": {"uri": "file:///" + name, "mimeType": mime, "blob": base64.b64encode(data).decode()}}]


def _lines(d):
    return {"type": "array", "items": {"type": "string"}, "description": d}


SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "the piece's title, in the user's language"},
        "style": {"type": "string", "description": "in English, two sentences: genre, tempo in BPM, key, main instruments, and for a song the "
                                                    "singer's voice (female or male, timbre, how it is sung)"},
        "language": {"type": "string", "description": "language code of the lyrics: ko, en, ja, zh ... (default ko)"},
        "seconds": {"type": "integer", "description": "length, 10 to 600 (default 180)"},
        "verse1": _lines("4 sung lines; 7 to 14 syllables a line in Korean"),
        "pre_chorus": _lines("2 sung lines"),
        "chorus": _lines("4 sung lines with the title's thought; repeated by the tool"),
        "verse2": _lines("4 sung lines"),
        "verse3": _lines("4 sung lines, only for songs over 210 seconds"),
        "bridge": _lines("4 sung lines"),
        "outro": _lines("2 sung lines"),
    },
    "required": ["title", "style"],
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Make a song with a singing voice, or an instrumental piece, when the user asks for music, a song, a melody or background "
                          "music. For a song write original lyrics as lists of lines: verse1 and chorus always; for 150 seconds or "
                          "more also pre_chorus, verse2, bridge and outro. Only sung words, no tags. When the user gives lyrics, use "
                          "their words. For an instrumental piece leave every lyrics field out. A song of 3 minutes takes about 80 seconds. The "
                          "user sees a player and a download button below the answer: do not write the file's address or a link.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": False}}, tool_create)]

if __name__ == "__main__":
    serve("qml-music", "1.0", TOOLS)
