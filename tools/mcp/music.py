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
# edit makes a part of such a file new or the piece longer: the MP3 carries the data the music model goes on from (the WAV's chunk
# "qmlM", in a private ID3 frame of the owner OWNER), the engine passes the caller's own file in as a data: URL.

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
OWNER, CHUNK, MAGIC = b"qml-music\0", b"qmlM", b"QMLMUSIC1\n"
EDIT_MIN, EDIT_MAX = 3, 90          # seconds of one new part (the model's documentation)
OVERLAP = 10                        # seconds of the old ending made new when a piece gets longer and no start is given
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


def _parts(a):
    """
    in:  a — the call's arguments
    out: {part: its sung lines}, only the parts with words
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
    return {k: v for k, v in got.items() if v}


def _lyrics(a, sec):
    """
    in:  a — the call's arguments; sec — the song's length
    out: the lyrics with section tags in the order of a song of this length (the chorus comes back with the same words); "" without words
    """
    got = _parts(a)
    if not got:
        return ""
    order = next(o for lim, o in ORDERS if sec < lim).split()
    out = []
    for k in order:
        tag, key = PARTS[k]
        if key is None or got.get(key):
            out.append("\n".join(["[%s]" % tag] + (got[key] if key else [])))
    return "\n\n".join(out)


def _changed(lyrics, got, longer):
    """
    in:  lyrics — of the earlier piece; got — _parts of the call; longer — the piece gets a new end
    out: the lyrics of the new piece: a longer one has the given parts after the old ones, otherwise a given part takes the place of the
         old one (every time it is sung), or stands at the end when the song had none
    """
    secs = [s for s in re.split(r"\n\s*\n", lyrics.strip()) if s.strip()]
    for tag, key in PARTS.values():
        if not got.get(key):
            continue
        new = "\n".join(["[%s]" % tag] + got[key])
        at = [] if longer else [i for i, s in enumerate(secs) if s.split("\n")[0].strip().lower() == "[%s]" % tag.lower()]
        for i in at:
            secs[i] = new
        if not at:
            secs.append(new)
    return "\n\n".join(secs)


def _chunk(wav):
    """
    in:  wav — a WAV file's bytes
    out: the body of its chunk CHUNK, or None
    """
    at = 12
    while wav[:4] == b"RIFF" and at + 8 <= len(wav):
        n = int.from_bytes(wav[at + 4:at + 8], "little")
        if wav[at:at + 4] == CHUNK:
            return wav[at + 8:at + 8 + n]
        at += 8 + n + (n & 1)
    return None


def _id3(blob):
    """
    in:  blob — the chunk's body
    out: an ID3v2.3 tag that carries it in a PRIV frame (players skip it)
    """
    body = OWNER + blob
    frame = b"PRIV" + len(body).to_bytes(4, "big") + b"\0\0" + body
    n = len(frame)
    return b"ID3\3\0\0" + bytes((n >> s) & 0x7F for s in (21, 14, 7, 0)) + frame


def _source(url):
    """
    in:  url — the argument song, the engine having put the file in as a data: URL
    out: (the data the music model goes on from, its first line's values)
    """
    m = re.match(r"data:audio/[a-z0-9.+-]+;base64,", url) if isinstance(url, str) else None
    if not m:
        raise ToolError('song: the link of a song made here, "/v1/qml/attachments/FILE-n/content", as the whole value')
    try:
        f = base64.b64decode(url[m.end():], validate=True)
    except ValueError:
        raise ToolError("song: not readable")
    blob = _chunk(f)
    if f[:4] == b"ID3\3":
        at, end = 10, 10 + sum((b & 0x7F) << s for b, s in zip(f[6:10], (21, 14, 7, 0)))
        while blob is None and at + 10 <= end and f[at:at + 4].strip(b"\0"):
            n = int.from_bytes(f[at + 4:at + 8], "big")
            if f[at:at + 4] == b"PRIV" and f[at + 10:at + 10 + len(OWNER)] == OWNER:
                blob = f[at + 10 + len(OWNER):at + 10 + n]
            at += 10 + n
    if not blob or not blob.startswith(MAGIC):
        raise ToolError("song: this file cannot be changed: it was made before songs could be changed, or somewhere else. Make a new song with create")
    try:
        head = json.loads(blob[len(MAGIC):blob.index(b"\n", len(MAGIC))])
        return blob, {"seconds": int(head["seconds"]), "lyrics": str(head.get("lyrics") or ""), "prompt": str(head.get("prompt") or ""),
                      "vocal_language": str(head.get("vocal_language") or "")}
    except (ValueError, KeyError, TypeError):
        raise ToolError("song: its data is not readable")


def _wav_of(blob):
    """
    in:  blob — the chunk's body
    out: a WAV without samples that carries it (all the music server reads of src_audio)
    """
    fmt = b"fmt " + (16).to_bytes(4, "little") + bytes.fromhex("0100020080bb000000ee020004001000")
    body = b"WAVE" + fmt + b"data\0\0\0\0" + CHUNK + len(blob).to_bytes(4, "little") + blob + b"\0" * (len(blob) & 1)
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def _mp3(wav):
    """
    in:  wav — the piece
    out: (bytes, extension, MIME type): MP3 192 kbit/s with the data edit goes on from, or the WAV where ffmpeg is missing or fails
    """
    ff = shutil.which("ffmpeg")
    if ff:
        r = subprocess.run([ff, "-v", "error", "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "192k", "-id3v2_version", "0", "-f", "mp3", "pipe:1"], input=wav,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
        if r.returncode == 0 and r.stdout:
            blob = _chunk(wav)
            return (_id3(blob) if blob else b"") + r.stdout, "mp3", "audio/mpeg"
    return wav, "wav", "audio/wav"


def _language(a, default):
    """
    in:  a — the call's arguments; default — without the argument language
    out: the language code
    """
    lang = a.get("language") or default
    if not isinstance(lang, str) or not re.fullmatch(r"[a-z]{2,3}", lang):
        raise ToolError("language: a code such as ko, en, ja")
    return lang


def _title(a):
    """
    in:  a — the call's arguments
    out: the piece's title
    """
    title = a.get("title") or "music"
    if not isinstance(title, str):
        raise ToolError("title: text")
    return title


def _make(body, title, said):
    """
    in:  body — of POST /v1/audio/music; title; said — (the finished Music object, seconds it took) -> the text for the model
    out: MCP content: that text and the piece as a resource
    """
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
    return [{"type": "text", "text": said(j, time.time() - t0)},
            {"type": "resource", "resource": {"uri": "file:///" + name, "mimeType": mime, "blob": base64.b64encode(data).decode()}}]


def tool_create(a):
    """
    in:  a — {title, style, language, seconds, verse1, pre_chorus, chorus, verse2, verse3, bridge, outro}
    out: MCP content: a short text and the piece as a resource
    """
    if not REMOTE:
        raise ToolError("music server: QML_MUSIC_REMOTE_URL is not set")
    style, title = a.get("style"), _title(a)
    if not isinstance(style, str) or not style.strip():
        raise ToolError("style: text required")
    sec = a.get("seconds", 180)
    if isinstance(sec, bool) or not isinstance(sec, (int, float)) or not 10 <= sec <= 600:
        raise ToolError("seconds: 10 to 600")
    text = _lyrics(a, sec)
    body = {"prompt": style.strip()[:1500], "seconds": int(sec)}
    if text:
        body["lyrics"], body["vocal_language"] = text, _language(a, "ko")
    return _make(body, title, lambda j, t: "made %s of %d s (seed %s) in %.0f s; the user has its player and download button, write no address%s" % (
        "a song" if text else "an instrumental piece", int(sec), j.get("seed"), t, ". The lyrics as sung:\n" + text if text else ""))


def tool_edit(a):
    """
    in:  a — {song, title, repainting_start, repainting_end, style, language, verse1 ... outro}
    out: MCP content: a short text and the new piece as a resource (the earlier file stays as it is)
    """
    if not REMOTE:
        raise ToolError("music server: QML_MUSIC_REMOTE_URL is not set")
    blob, old = _source(a.get("song"))
    n = old["seconds"]
    lo, hi = a.get("repainting_start"), a.get("repainting_end")
    for v in (lo, hi):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise ToolError("repainting_start, repainting_end: seconds")
    if lo is None and hi is None:
        raise ToolError("repainting_start, repainting_end: which seconds to make new (the piece has %d s; an end past it makes it longer)" % n)
    hi = n if hi is None else hi
    longer = hi > n
    lo = (max(0, n - OVERLAP) if longer else 0) if lo is None else lo
    if not 0 <= lo <= n or hi > 600 or not EDIT_MIN <= hi - lo <= EDIT_MAX:
        raise ToolError("one call makes %d to %d seconds new; asked: %g to %g of a piece of %d s (at most 600 s long)" % (EDIT_MIN, EDIT_MAX, lo, hi, n))
    body = {"task_type": "repaint", "src_audio": "data:audio/wav;base64," + base64.b64encode(_wav_of(blob)).decode(), "repainting_start": lo, "repainting_end": hi}
    style, got = a.get("style"), _parts(a)
    if style is not None and not isinstance(style, str):
        raise ToolError("style: text")
    if style and style.strip():
        body["prompt"] = style.strip()[:1500]
    text = old["lyrics"]
    if got:
        text = body["lyrics"] = _changed(old["lyrics"], got, longer)
        body["vocal_language"] = _language(a, old["vocal_language"] or "ko")
    return _make(body, _title(a), lambda j, t: "made seconds %g to %g new, the piece has %d s now (seed %s), in %.0f s; the earlier file is still there. The user has the "
                 "player and download button of the new one, write no address%s" % (lo, hi, j.get("seconds") or n, j.get("seed"), t, ". The lyrics now:\n" + text if text else ""))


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

EDIT_SCHEMA = {
    "type": "object",
    "properties": dict({
        "song": {"type": "string", "description": "the link of the piece to change, always whole: /v1/qml/attachments/FILE-n/content, FILE-n from the "
                                                 "user's message or the earlier result"},
        "title": SCHEMA["properties"]["title"],
        "repainting_start": {"type": "number", "description": "first second to make new. Left out when the piece gets longer: 10 seconds before its "
                                                              "end, so that the old ending goes on into the new part"},
        "repainting_end": {"type": "number", "description": "last second to make new; past the end of the piece it gets longer (30 seconds more on a "
                                                            "piece of 60 s: 90). At most 90 seconds from the start in one call"},
        "style": {"type": "string", "description": "leave out to keep the style; otherwise as in create, for the new part"},
    }, **{k: {"type": "array", "items": {"type": "string"}, "description": "new words of this part; leave out what stays"} for k in
          ("verse1", "pre_chorus", "chorus", "verse2", "verse3", "bridge", "outro")}),
    "required": ["song", "title"],
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Make a song with a singing voice, or an instrumental piece, when the user asks for music, a song, a melody or background "
                          "music. For a song write original lyrics as lists of lines: verse1 and chorus always; for 150 seconds or "
                          "more also pre_chorus, verse2, bridge and outro. Only sung words, no tags. When the user gives lyrics, use "
                          "their words. For an instrumental piece leave every lyrics field out. A song of 3 minutes takes about 80 seconds. The "
                          "user sees a player and a download button below the answer: do not write the file's address or a link.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": False}}, tool_create),
         ({"name": "edit",
           "description": "Change a piece made earlier with create: make some of its seconds new, with other words or another style, or make it longer. The "
                          "rest stays as it is and the voice and melody go on. Use it when the user wants to continue, extend or correct a song they have; "
                          "never make a new song for that. For a longer song write the words of the added part (one or two parts, e.g. bridge and "
                          "outro). To change words the seconds where they are sung are needed: when the user names none, ask. The earlier file stays.",
           "inputSchema": EDIT_SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": False}}, tool_edit)]

if __name__ == "__main__":
    serve("qml-music", "1.1", TOOLS)
