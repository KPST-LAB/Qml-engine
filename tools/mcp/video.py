# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/video.py — MCP server "video": a short video with its sound made from a text description by a text-to-video
# model served by another qml_serve (OpenAI's Videos API: POST /v1/videos, GET /v1/videos/{id}, GET .../content,
# DELETE /v1/videos/{id}; docs/manual/api.md). The calling model writes the description in the three fields of the MiniMax-H3
# prompt (scene, soundscape, music; the role of MiniMax's hosted H3-Context-IR, which is not released); the tool joins
# them as the model's own prompt format ("field: text" blocks), waits for the video, returns the MP4 as an MCP resource
# (qml_serve keeps it as the caller's attachment of the chat and the answer's qml.outputs lists it), then deletes the job
# on the video server so the file is kept in one place only. The video server is named by QML_VIDEO_REMOTE_URL and signed
# in with the API key in QML_VIDEO_REMOTE_KEY_FILE (that server runs --api-key-file --trust-identity-headers; tenant
# "default", user "video-remote"). Python standard library only.

import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

REMOTE = os.environ.get("QML_VIDEO_REMOTE_URL", "").rstrip("/")
REMOTE_TENANT, REMOTE_USER = "default", "video-remote"   # identity of the calls on the video server
WAIT_S = 900                # a job waits behind others (one video at a time) and takes up to about 3 min itself
POLL_S = 3
SIZES = ("960x544", "1344x768", "544x960", "768x1344")
FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")


def _req(method, path, body=None, timeout=60):
    """
    in:  method, path — of the video server; body — JSON value or None; timeout — seconds
    out: (status, bytes) of the reply
    """
    try:
        with open(os.environ.get("QML_VIDEO_REMOTE_KEY_FILE", ""), "r") as f:
            key = f.read().strip()
    except OSError:
        raise ToolError("video server: QML_VIDEO_REMOTE_KEY_FILE is not readable")
    hd = {"Authorization": "Bearer " + key, "X-QML-Tenant": REMOTE_TENANT, "X-QML-User": REMOTE_USER, "X-QML-Role": "user",
          "User-Agent": "qml-video"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        hd["Content-Type"] = "application/json"
    try:
        with urllib.request.urlopen(urllib.request.Request(REMOTE + path, data, hd, method=method), timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:                             # network, timeout
        raise ToolError("video server: %s: %s" % (type(e).__name__, str(e)[:200]))


def _json(st, b, what):
    """
    in:  st, b — a reply; what — the step, for the message
    out: the reply's JSON object (a failed status raises ToolError with the server's message)
    """
    try:
        d = json.loads(b or b"{}")
    except ValueError:
        d = {}
    if st != 200:
        e = d.get("error") if isinstance(d, dict) else None
        raise ToolError("video server (%s): HTTP %d %s" % (what, st, (e.get("message") if isinstance(e, dict) else "")[:200]))
    return d


def _name(text):
    """
    in:  text — the scene description
    out: file name: the first English words and the time made, e.g. snowy-mountain-village-183412.mp4
    """
    words, n = [], 0
    for w in "".join(c if c.isascii() and c.isalnum() else " " for c in text.lower()).split():
        if len(words) == 6 or n + len(w) > 40:
            break
        words.append(w)
        n += len(w) + 1
    return "%s-%s.mp4" % ("-".join(words) or "video", time.strftime("%H%M%S"))


def tool_create(a):
    """
    in:  a — {integrated_multimodal_description, overall_soundscape, non_diegetic_music, size, seconds}
    out: MCP content: a short text and the MP4 (video and sound) as a resource
    """
    if not REMOTE:
        raise ToolError("video server: QML_VIDEO_REMOTE_URL is not set")
    parts = []
    for f in FIELDS:
        v = a.get(f)
        if v is None and f != FIELDS[0]:
            continue
        if not isinstance(v, str) or not v.strip():
            raise ToolError(f + ": text required")
        parts.append("%s: %s" % (f, v.strip()[:3000]))
    size = a.get("size") or SIZES[0]
    if size not in SIZES:
        raise ToolError("size: one of " + ", ".join(SIZES))
    sec = a.get("seconds", 5)
    if isinstance(sec, bool) or not isinstance(sec, (int, float)) or not 4 <= sec <= 5.2:
        raise ToolError("seconds: 4 to 5")
    t0 = time.time()
    j = _json(*_req("POST", "/v1/videos", {"prompt": "\n\n".join(parts), "size": size, "seconds": sec}), "create")
    vid = j.get("id")
    while j.get("status") not in ("completed", "failed"):
        if time.time() - t0 > WAIT_S:
            raise ToolError("video server: not done after %d s (job %s)" % (WAIT_S, vid))
        time.sleep(POLL_S)
        j = _json(*_req("GET", "/v1/videos/" + vid), "status")
    if j["status"] == "failed":
        e = j.get("error") or {}
        _req("DELETE", "/v1/videos/" + vid)
        raise ToolError("video server: failed: " + str(e.get("message") if isinstance(e, dict) else e)[:200])
    st, mp4 = _req("GET", "/v1/videos/%s/content" % vid, timeout=120)
    if st != 200 or mp4[4:8] != b"ftyp":
        raise ToolError("video server (content): HTTP %d" % st)
    _req("DELETE", "/v1/videos/" + vid)                # the file is kept by the caller's server only
    import base64
    text = "made a %s video of %s s with stereo sound in %.0f s" % (j.get("size", size), j.get("seconds", sec), time.time() - t0)
    return [{"type": "text", "text": text},
            {"type": "resource", "resource": {"uri": "file:///" + _name(a.get(FIELDS[0], "")), "mimeType": "video/mp4",
                                              "blob": base64.b64encode(mp4).decode()}}]


SCHEMA = {
    "type": "object",
    "properties": {
        "integrated_multimodal_description": {
            "type": "string",
            "description": "in English, concrete and in time order: the setting (place, era, time of day, weather, light), "
                           "the people and objects and how they look, what each does and how they move, the camera (shot "
                           "size, angle, movement), the style and mood; spoken lines in quotes with the speaker and language"},
        "overall_soundscape": {"type": "string", "description": "in English: the sounds heard in the scene, near and far, "
                                                                "and when they happen (steps, wind, voices, objects)"},
        "non_diegetic_music": {"type": "string", "description": "in English: background music (instruments, mood, tempo), "
                                                                "or 'none'"},
        "size": {"type": "string", "enum": list(SIZES), "description": "width x height: 960x544 (landscape, about 1 min to make), "
                                                                         "1344x768 (landscape, about 2.5 min), 544x960 / 768x1344 (portrait)"},
        "seconds": {"type": "number", "description": "length, 4 to 5 seconds (default 5)"},
    },
    "required": ["integrated_multimodal_description", "overall_soundscape"],
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Make a short video (about 5 seconds, 24 fps) with its stereo sound from a text description, when "
                          "the user asks for a video, clip or moving scene. First understand what the user gave (the "
                          "conversation, pictures, documents) and turn it into the fields: what is seen in time order, what is "
                          "heard, and the music; all in English, concrete. One video takes 1 to 3 minutes. The server keeps the "
                          "MP4 and gives the user its link.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": False}}, tool_create)]

if __name__ == "__main__":
    serve("qml-video", "1.0", TOOLS)
