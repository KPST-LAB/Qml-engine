# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/image.py — MCP server "image": a picture made from a text description by a diffusion model on the GPU. The
# PNG goes back as an MCP resource named from the description (_png_part); qml_serve keeps it as the caller's attachment of the chat and the answer's
# qml.outputs lists it (docs/manual/api.md). The model folder (diffusers layout) is named by QML_IMAGE_MODEL; first one:
# Tongyi-MAI/Z-Image-Turbo (Apache 2.0, 8 steps, a Qwen3 text encoder that reads Korean descriptions). Run with a Python
# that has torch and diffusers (the stack's image-venv). The model is loaded when the server starts (from a network disk
# that takes minutes); a call made before that waits for it.
# Remote mode (until the qml-os router routes tools): with QML_IMAGE_REMOTE_URL, the address of another
# qml_serve whose tool servers run this "image" server, no model is loaded here; a call goes to that
# server's POST /v1/qml/tools/image__create/call signed in gateway mode with the secret in QML_IMAGE_REMOTE_SECRET_FILE
# (tenant "default", user "image-remote"), and the PNG it made is read back and returned as made here.
# That server keeps its copy as the image-remote user's attachment.

import base64
import hashlib
import hmac
import io
import json
import os
import random
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

LOAD_WAIT_S = 900           # how long a call waits for the model to load
STEPS = 9                   # Z-Image-Turbo: 9 scheduler steps (8 transformer passes), no classifier-free guidance
_state = {"pipe": None, "error": None}
_loaded = threading.Event()
REMOTE = os.environ.get("QML_IMAGE_REMOTE_URL", "").rstrip("/")
REMOTE_TENANT, REMOTE_USER = "default", "image-remote"   # identity of the calls on the other server


def _load():
    """
    in:  none (QML_IMAGE_MODEL)
    out: none (_state pipe or error set, _loaded set)
    """
    try:
        path = os.environ.get("QML_IMAGE_MODEL", "")
        if not path or not os.path.isdir(path):
            raise RuntimeError("QML_IMAGE_MODEL is not a model folder")
        import torch
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
        _state["pipe"] = _speed_up(pipe.to("cuda"))
    except Exception as e:                             # the reason goes to every call
        _state["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    _loaded.set()


def _speed_up(pipe):
    """
    in:  pipe — the loaded pipeline on the GPU
    out: pipe, its transformer on PyTorch's flash attention (the default picks cuDNN, which prepares every new size and
         text length for 1.0 - 1.4 s) and its blocks compiled for any size, one picture made so that the compile time
         (10 - 20 s) falls here and not on the first call. A step that fails is left out: the pictures are made without it, slower
    """
    import torch
    try:
        pipe.transformer.set_attention_backend("_native_flash")
        _draw(pipe, "a red ball", 512, 512, 0)
    except Exception as e:
        print("image: flash attention not used: %s" % str(e)[:200], file=sys.stderr, flush=True)
        pipe.transformer.set_attention_backend("native")
    try:
        pipe.transformer.compile_repeated_blocks(dynamic=True)
        _draw(pipe, "a red ball", 1024, 1024, 0)
    except Exception as e:
        print("image: blocks not compiled: %s" % str(e)[:200], file=sys.stderr, flush=True)
        torch.compiler.set_stance("force_eager")
    return pipe


def _draw(pipe, prompt, w, h, seed):
    """
    in:  pipe — the pipeline; prompt, w, h — checked arguments; seed — of the starting noise
    out: the picture (PIL image)
    """
    import torch
    with torch.inference_mode():
        return pipe(prompt=prompt, width=w, height=h, num_inference_steps=STEPS, guidance_scale=0.0,
                    generator=torch.Generator("cuda").manual_seed(seed)).images[0]


def _side(v, name):
    """
    in:  v — a width or height argument (None: 1024); name — for the message
    out: the value, a multiple of 64 from 512 to 1536
    """
    v = 1024 if v is None else v
    if isinstance(v, bool) or not isinstance(v, int) or v < 512 or v > 1536 or v % 64:
        raise ToolError("%s: a multiple of 64 from 512 to 1536" % name)
    return v


def _signed(method, uri):
    """
    in:  method, uri — the request line's method and target (path + query)
    out: gateway identity headers for the server at REMOTE (X-QML-Signature over method, uri, tenant, user, agent, role,
         time with the secret of QML_IMAGE_REMOTE_SECRET_FILE)
    """
    try:
        with open(os.environ.get("QML_IMAGE_REMOTE_SECRET_FILE", ""), "rb") as f:
            secret = f.read().strip()
    except OSError:
        raise ToolError("image server: QML_IMAGE_REMOTE_SECRET_FILE is not readable")
    t = str(int(time.time()))
    msg = "\n".join([method, uri, REMOTE_TENANT, REMOTE_USER, "", "user", t]).encode()
    return {"X-QML-Tenant": REMOTE_TENANT, "X-QML-User": REMOTE_USER, "X-QML-Role": "user", "X-QML-Agent": "",
            "X-QML-Auth-Time": t, "X-QML-Signature": hmac.new(secret, msg, hashlib.sha256).hexdigest(), "User-Agent": "qml-image"}


def _remote(prompt, w, h):
    """
    in:  prompt, w, h — checked arguments
    out: MCP content as tool_create's, the picture made by the image tool of the server at REMOTE
    """
    uri = "/v1/qml/tools/image__create/call"
    hd = dict(_signed("POST", uri), **{"Content-Type": "application/json"})
    body = json.dumps({"arguments": {"prompt": prompt, "width": w, "height": h}}).encode()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(REMOTE + uri, body, hd), timeout=LOAD_WAIT_S))
        if r.get("is_error") or not r.get("outputs"):
            raise ToolError("image server: " + str(r.get("content") or r.get("error") or "no image")[:200])
        u = r["outputs"][0]["url"]
        png = urllib.request.urlopen(urllib.request.Request(REMOTE + u, None, _signed("GET", u)), timeout=120).read()
    except ToolError:
        raise
    except Exception as e:                             # network, HTTP status, JSON
        raise ToolError("image server: %s: %s" % (type(e).__name__, str(e)[:200]))
    text = (r.get("content") or "").split("\n")[0] or "made a %dx%d image" % (w, h)
    return [{"type": "text", "text": text}, _png_part(png, prompt)]


def _png_part(png, prompt):
    """
    in:  png — the picture's bytes; prompt — its description
    out: MCP content part: the PNG as a resource whose URI names the file (qml_serve names the attachment from the URI's
         last part): the first English words of the description and the time made, e.g. cat-on-grass-183412.png
    """
    words, n = [], 0
    for w in "".join(c if c.isascii() and c.isalnum() else " " for c in prompt.lower()).split():
        if len(words) == 6 or n + len(w) > 40:
            break
        words.append(w)
        n += len(w) + 1
    name = "%s-%s.png" % ("-".join(words) or "image", time.strftime("%H%M%S"))
    return {"type": "resource", "resource": {"uri": "file:///" + name, "mimeType": "image/png",
                                             "blob": base64.b64encode(png).decode()}}


def tool_create(a):
    """
    in:  a — {prompt, width, height}
    out: MCP content: a short text and the PNG image
    """
    prompt = a.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ToolError("prompt required")
    w, h = _side(a.get("width"), "width"), _side(a.get("height"), "height")
    if REMOTE:
        return _remote(prompt[:2000], w, h)
    if not _loaded.wait(LOAD_WAIT_S):
        raise ToolError("the image model is still loading; try again in a few minutes")
    if _state["error"]:
        raise ToolError("image model: " + _state["error"])
    import torch
    seed = random.randrange(1 << 31)
    try:
        img = _draw(_state["pipe"], prompt[:2000], w, h, seed)
    finally:
        # the picture's working memory back to the GPU: kept by torch's cache it stays taken (about 5 GB at 1024 x 1024),
        # and the engine and the other tool servers on the same GPU (OCR) cannot use it
        torch.cuda.empty_cache()
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=1)              # the same pixels as level 6, about 7 % larger, 0.1 s instead of 0.4 s
    return [{"type": "text", "text": "made a %dx%d image (seed %d)" % (w, h, seed)}, _png_part(buf.getvalue(), prompt)]


SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "description": "in English, concrete: the objects and where they are (left / center / right), "
                                                    "the style the user asked for (or, when none was asked, one that fits the purpose), "
                                                    "background, colors; words to show in the picture only as short English labels in quotes"},
        "width": {"type": "integer", "description": "pixels, a multiple of 64 from 512 to 1536 (default 1024)"},
        "height": {"type": "integer", "description": "pixels, a multiple of 64 from 512 to 1536 (default 1024)"},
    },
    "required": ["prompt"],
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Make a picture (photo, illustration, scene, icon-style figure) from a text description. Write the "
                          "prompt in English and concretely: the objects and their places, the style the user asked for, background and colors, and "
                          "any words only as short English labels in quotes (the model cannot write Korean or long text). Not for "
                          "diagrams with many words, boxes and arrows: use slide__create or diagram__create. The server keeps "
                          "the image and gives the user its link.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": False}}, tool_create)]

if __name__ == "__main__":
    if not REMOTE:
        threading.Thread(target=_load, daemon=True).start()
    serve("qml-image", "1.0", TOOLS)
