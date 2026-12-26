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
# Characters: with QML_IMAGE_CHARACTERS, a folder of character cards (its form: above CARD_LAYERS below), create also takes
# characters, list_characters names the examples and create_character makes a user's own. Needs opencv (cv2). Without it, and in remote mode, the tools are as before.

import base64
import hashlib
import hmac
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, serve  # noqa: E402

LOAD_WAIT_S = 900           # how long a call waits for the model to load
STEPS = 9                   # Z-Image-Turbo: 9 scheduler steps (8 transformer passes), no classifier-free guidance
_state = {"pipe": None, "error": None, "compiled": False, "cast_error": None}
_loaded = threading.Event()
REMOTE = os.environ.get("QML_IMAGE_REMOTE_URL", "").rstrip("/")
CAST = bool(os.environ.get("QML_IMAGE_CHARACTERS")) and not REMOTE     # characters are offered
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
        if CAST:
            try:
                _load_cast()
            except Exception as e:                     # pictures without characters still work
                _state["cast_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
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
        _state["compiled"] = True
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


def _seed(v):
    """
    in:  v — the seed argument (None: a random one)
    out: the seed of the starting noise, 0 to 2^31 - 1
    """
    if v is None:
        return random.randrange(1 << 31)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v >= 1 << 31:
        raise ToolError("seed: a whole number from 0 to 2147483647")
    return v


def _remote(prompt, w, h, seed):
    """
    in:  prompt, w, h, seed — checked arguments
    out: MCP content as tool_create's, the picture made by the image tool of the server at REMOTE
    """
    uri = "/v1/qml/tools/image__create/call"
    hd = dict(_signed("POST", uri), **{"Content-Type": "application/json"})
    body = json.dumps({"arguments": {"prompt": prompt, "width": w, "height": h, "seed": seed}}).encode()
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


# ---- characters: the same people in new pictures, without training (QML_IMAGE_CHARACTERS) ----
#
# The scene is drawn from words alone, "{number}" replaced by the character's look. Which face is whose comes from the
# attention of the picture's rows to the words of each character. Every head is then drawn again, six enlarged heads on one
# picture, with the keys and values of the character's card added to the attention of layers 15 - 29 and everything outside
# the heads held, and put back when it is one face at the same angle and closer to the card.
# Folder: characters.json {"characters": [{"number", "name", "look", "cards": [{"file", "pose", "sim", "face", "feature"}]}]}
# with the card pictures (close-ups on a plain background; the first card is the front view; face: the 15 numbers of the
# YuNet detector, feature: the 128 of SFace, sim: likeness to the first card), yunet.onnx and sface.onnx (OpenCV's models).
# These are the examples every user sees. A user's own character is a picture create_character made: six close-ups of one
# invented person on one PNG, with name and look in its text block CARD_TEXT. The engine keeps it as that user's file and
# puts it into a later call as a data: URL; this server keeps nothing of it after the call.

CARD_LAYERS = range(15, 30)     # layers that see the cards
SAME = 0.363                    # SFace cosine of the same person (OpenCV's threshold)
MOUTH = 0.12                    # most a redrawn mouth may change in width, in distances of the eyes
FACE_SCORE = 0.6                # YuNet score of a face
WORDS_MAX = 512                 # tokens of a description the text encoder keeps
SHEET_W, SHEET_H, CELL = 1536, 1024, 512
CARD_TEXT = "qml-character"     # name of the PNG text block {name, look, seed}
CARD_CUT = 6                    # pixels left out at the edge of a close-up on a character picture
CARD_TRIES = 3                  # pictures drawn at most until the faces of a new character are usable
VIEWS = (("front", "facing the camera with a neutral face"), ("laughing", "facing the camera, laughing with an open mouth"),
         ("left", "head turned to the left, three-quarter view"), ("right", "head turned to the right, three-quarter view"),
         ("profile", "side profile facing left"), ("down", "head tilted down, looking down"))
_cast = {}                      # number -> example character, filled by _load_cast
_own = {}                       # name -> the caller's own character, during one call only
_kit = {}                       # cv2, numpy, detector, recognizer, processors


class _Hook:
    """What the attention of the running picture records or adds (one picture at a time)."""
    step = 0            # step of the running transformer pass
    rows = 0            # picture rows; the words follow
    att = None          # list: attention of the picture's rows to the words, layers 10 - 24 of steps 2 - 5
    keep = None         # dict: (step, layer) -> keys, values of the picture's rows
    packs = None        # list of {kv, pos, box}: rows of the cards added for the rows in box
    words = None        # mask, picture + words: which rows see each other
    refine = None       # mask of the text refiner
    freqs = None
    mask = None


def _rope(pos):
    """
    in:  pos — [n][3] places of rows
    out: their rotary factors, as Z-Image's transformer makes them
    """
    import torch
    parts = []
    for i, d in enumerate((32, 48, 48)):
        inv = 1.0 / (256.0 ** (torch.arange(0, d, 2, device="cuda").float() / d))
        a = torch.outer(pos[:, i].float(), inv)
        parts.append(torch.polar(torch.ones_like(a), a))
    return torch.cat(parts, -1)[None, :, None]


def _turn(x, f):
    """
    in:  x — [1][n][heads][d]; f — rotary factors
    out: x turned by f
    """
    import torch
    return torch.view_as_real(torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2)) * f).flatten(3).type_as(x)


class _Attention:
    """Attention of one transformer layer: records or adds rows as _Hook says."""

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, a, x, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        import torch
        import torch.nn.functional as F
        q = a.norm_q(a.to_q(x).unflatten(-1, (a.heads, -1)))
        k = a.norm_k(a.to_k(x).unflatten(-1, (a.heads, -1)))
        v = a.to_v(x).unflatten(-1, (a.heads, -1))
        n, at = _Hook.rows, (_Hook.step, self.layer)
        if _Hook.keep is not None and self.layer in CARD_LAYERS:
            _Hook.keep[at] = (k[0, :n].clone(), v[0, :n].clone())
        f = freqs_cis.unsqueeze(2)
        q, k, m = _turn(q, f), _turn(k, f), None
        if _Hook.att is not None and 10 <= self.layer < 25 and 2 <= _Hook.step < 6:
            w = q[0, :n].float().permute(1, 0, 2) @ k[0, n:].float().permute(1, 2, 0) / q.shape[-1] ** 0.5
            _Hook.att.append(w.softmax(-1).mean(0))
        if _Hook.packs and self.layer in CARD_LAYERS:
            if _Hook.freqs is None:
                _Hook.freqs = _rope(torch.cat([c["pos"] for c in _Hook.packs]))
                rows = q.shape[1]
                _Hook.mask = torch.zeros(rows, rows + len(_Hook.freqs[0]), dtype=torch.bool, device="cuda")
                _Hook.mask[:, :rows] = True if _Hook.words is None else _Hook.words
                at0 = rows
                for c in _Hook.packs:
                    end = at0 + len(c["pos"])
                    _Hook.mask[:n, at0:end] = c["box"][:, None]
                    at0 = end
            ek = torch.cat([c["kv"][at][0] for c in _Hook.packs])[None].to(k.dtype)
            ev = torch.cat([c["kv"][at][1] for c in _Hook.packs])[None].to(v.dtype)
            k, v, m = torch.cat([k, _turn(ek, _Hook.freqs)], 1), torch.cat([v, ev], 1), _Hook.mask[None, None]
        elif _Hook.words is not None:
            m = _Hook.words[None, None]
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=m)
        return a.to_out[0](o.transpose(1, 2).flatten(2, 3))


class _Refiner:
    """Attention of the text refiner: with _Hook.refine every phrase sees itself and the common phrase only."""

    def __call__(self, a, x, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        import torch.nn.functional as F
        q = a.norm_q(a.to_q(x).unflatten(-1, (a.heads, -1)))
        k = a.norm_k(a.to_k(x).unflatten(-1, (a.heads, -1)))
        v = a.to_v(x).unflatten(-1, (a.heads, -1))
        f = freqs_cis.unsqueeze(2)
        o = F.scaled_dot_product_attention(_turn(q, f).transpose(1, 2), _turn(k, f).transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=None if _Hook.refine is None else _Hook.refine[None, None])
        return a.to_out[0](o.transpose(1, 2).flatten(2, 3))


def _hooked(pipe, prompt, seed, w, h, change=None, **hook):
    """
    in:  pipe; prompt — a description or its embeddings; seed; w, h; change — (step, latents) -> latents after every step;
         hook — fields of _Hook
    out: the picture, drawn with the attention above. The pipeline's own attention is back afterwards
    """
    import torch
    layers = [(b.attention, _Attention(i)) for i, b in enumerate(pipe.transformer.layers)]
    layers += [(b.attention, _Refiner()) for b in pipe.transformer.context_refiner]
    old = [a.processor for a, _ in layers]
    for name in ("att", "keep", "packs", "words", "refine", "freqs", "mask"):
        setattr(_Hook, name, hook.get(name))
    _Hook.step, _Hook.rows = 0, (w // 16) * (h // 16)

    def after(p, i, t, kw):
        x = kw["latents"]
        _Hook.step = i + 1
        return {"latents": change(i, x) if change else x}

    text = {"prompt": prompt} if isinstance(prompt, str) else {"prompt": None, "prompt_embeds": [prompt]}
    torch.compiler.set_stance("force_eager")          # the compiled blocks hold the pipeline's own attention
    try:
        for a, p in layers:
            a.set_processor(p)
        with torch.inference_mode():
            return pipe(width=w, height=h, num_inference_steps=STEPS, guidance_scale=0.0,
                        generator=torch.Generator("cuda").manual_seed(seed), callback_on_step_end=after,
                        callback_on_step_end_tensor_inputs=["latents"], **text).images[0]
    finally:
        for (a, _), p in zip(layers, old):
            a.set_processor(p)
        for name in ("att", "keep", "packs", "words", "refine", "freqs", "mask"):
            setattr(_Hook, name, None)
        torch.compiler.set_stance("default" if _state.get("compiled") else "force_eager")


def _load_cast():
    """
    in:  none (QML_IMAGE_CHARACTERS)
    out: none (_cast and _kit filled); raises when the folder is not usable
    """
    import cv2
    import numpy as np
    from PIL import Image
    path = os.environ["QML_IMAGE_CHARACTERS"]
    _kit.update(cv2=cv2, np=np, det=cv2.FaceDetectorYN.create(os.path.join(path, "yunet.onnx"), "", (320, 320), FACE_SCORE),
                rec=cv2.FaceRecognizerSF.create(os.path.join(path, "sface.onnx"), ""))
    with open(os.path.join(path, "characters.json"), encoding="utf-8") as f:
        listed = json.load(f)["characters"]
    for c in listed:
        cards = []
        for x in c["cards"]:
            im = Image.open(os.path.join(path, os.path.basename(x["file"]))).convert("RGB")
            cards.append({"im": im, "pose": x["pose"], "sim": float(x["sim"]),
                          "f": (np.array(x["face"], np.float32), np.array([x["feature"]], np.float32))})
        _cast[int(c["number"])] = {"id": int(c["number"]), "name": c["name"], "look": c["look"], "cards": _more(cards)}


def _more(cards):
    """
    in:  cards — [{im, pose, sim, f}]
    out: the same with every turned head also seen from the other side, and each with the mask of its head
    """
    from PIL import Image
    for x in [y for y in cards if y["pose"] not in ("front", "laughing")]:
        im = x["im"].transpose(Image.FLIP_LEFT_RIGHT)
        f = _faces(im, 1)
        if f:
            cards.append({"im": im, "pose": x["pose"] + " mirrored", "sim": x["sim"], "f": max(f, key=lambda r: r[0][2])})
    for x in cards:
        x["mask"] = _head_mask(x)
    return cards


def _person(n):
    """
    in:  n — number of an example character or name of the caller's own
    out: the character {id, name, look, cards}
    """
    return _own[n] if isinstance(n, str) else _cast[n]


def _cut_cards(im):
    """
    in:  im — a character picture
    out: its close-ups as cards {im, pose, sim, f}, the front view first; [] when that shows no face
    """
    cards = []
    for k, (pose, _) in enumerate(VIEWS):
        x, y = k % 3 * CELL + CARD_CUT, k // 3 * CELL + CARD_CUT
        cell = im.crop((x, y, x + CELL - 2 * CARD_CUT, y + CELL - 2 * CARD_CUT))
        f = [q for q in _faces(cell, 1) if q[0][2] > 90]
        if f:
            f = max(f, key=lambda q: q[0][2])
            cards.append({"im": cell, "pose": pose, "sim": _alike(cards[0]["f"], f) if cards else 1.0, "f": f})
        elif not k:
            return []
    return cards


def _look(v):
    """
    in:  v — the look argument
    out: it on one line; raises when it is not a short English description
    """
    import unicodedata
    if not isinstance(v, str) or not v.strip():
        raise ToolError("look required")
    v = unicodedata.normalize("NFKD", v.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-"))
    v = " ".join("".join(c for c in v if not unicodedata.combining(c)).split()).rstrip(". ")
    if not v.isascii():
        raise ToolError("look: write it in English (the picture model reads English)")
    if len(v) < 8 or len(v) > 300 or "{" in v or "}" in v:
        raise ToolError("look: 8 to 300 characters, without braces: age, hair, face and clothes")
    return v


def _name(v):
    """
    in:  v — a character's name
    out: it, trimmed; raises when it cannot stand as {name} in a prompt or in a file name
    """
    v = " ".join(v.split()) if isinstance(v, str) else ""
    if not v or len(v) > 30 or v.isdigit() or not all(c.isalnum() or c in " _-" for c in v):
        raise ToolError("name: 1 to 30 letters, digits, spaces, _ or -, not digits only")
    return v


def _own_person(v):
    """
    in:  v — data: URL the engine put in place of the link to one of the caller's files
    out: the character on that picture {name, look, cards}
    """
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(base64.b64decode(v.split(",", 1)[1], validate=True)), formats=["PNG"])
        if im.size != (SHEET_W, SHEET_H):
            raise ValueError("size")
        im.load()
        about = json.loads(im.text[CARD_TEXT])
        name, look = _name(about["name"]), _look(about["look"])
    except Exception:                                  # any other picture, a photo of somebody included
        raise ToolError("characters: that file is not a character picture; create_character makes them")
    cards = _cut_cards(im.convert("RGB"))
    if not cards:
        raise ToolError("characters: no face found on the picture of " + name)
    return {"name": name, "look": look, "cards": _more(cards)}


def _faces(im, up=2):
    """
    in:  im — a picture; up — enlarged this much before the search
    out: every face: (YuNet's 15 numbers in pixels of im, SFace feature)
    """
    from PIL import Image
    np = _kit["np"]
    b = np.asarray(im if up == 1 else im.resize((im.width * up, im.height * up), Image.LANCZOS))[:, :, ::-1].copy()
    _kit["det"].setInputSize((b.shape[1], b.shape[0]))
    r = _kit["det"].detect(b)[1]
    if r is None:
        return []
    return [(np.concatenate([v[:14] / up, v[14:]]), _kit["rec"].feature(_kit["rec"].alignCrop(b, v)).copy()) for v in r]


def _alike(a, b):
    """
    in:  a, b — faces
    out: cosine of their features
    """
    return float(_kit["rec"].match(a[1], b[1], _kit["cv2"].FaceRecognizerSF_FR_COSINE))


def _points(f):
    """
    in:  f — a face
    out: its five points (eyes, nose, mouth corners), [5][2]
    """
    return f[0][4:14].reshape(5, 2).astype(float)


def _shape(f):
    """
    in:  f — a face
    out: its five points without place, size and tilt
    """
    np, q = _kit["np"], _points(f)
    q = q - q.mean(0)
    u = q[1] - q[0]
    u = u / max(1e-6, float(np.hypot(*u)))
    q = q @ np.array([[u[0], u[1]], [-u[1], u[0]]]).T
    return q / np.sqrt((q ** 2).sum())


def _angle(a, b):
    """
    in:  a, b — faces
    out: how differently they are turned (0: the same)
    """
    return float(_kit["np"].sqrt(((_shape(a) - _shape(b)) ** 2).sum()))


def _onto(a, b):
    """
    in:  a, b — faces
    out: the 2 x 3 matrix that lays a's points on b's (turn, one scale, shift)
    """
    np, cv2 = _kit["np"], _kit["cv2"]
    return cv2.estimateAffinePartial2D(_points(a).reshape(-1, 1, 2).astype(np.float32),
                                       _points(b).reshape(-1, 1, 2).astype(np.float32), method=cv2.LMEDS)[0]


def _oval(box, w, h, wide, up, down, soft=0.12):
    """
    in:  box — x, y, width, height of a face; w, h — of the mask; wide, up, down — half axes in face sizes; soft — edge
    out: a soft oval round the head, [h][w] 0 to 1
    """
    np = _kit["np"]
    x, y, fw, fh = box[:4]
    yy, xx = np.mgrid[0:h, 0:w]
    dy = yy - (y + fh * 0.42)
    r = np.sqrt(((xx - x - fw / 2) / (max(fw, fh * 0.8) * wide)) ** 2 + (dy / np.where(dy < 0, fh * up, fh * down)) ** 2)
    return np.clip((1 - r) / soft, 0, 1).astype(np.float32)


def _head_mask(card):
    """
    in:  card — {im, f}
    out: soft mask of its whole head: hair, hat, beard, without the plain background
    """
    np, cv2 = _kit["np"], _kit["cv2"]
    a = np.asarray(card["im"]).astype(float)
    h, w = a.shape[:2]
    corners = np.concatenate([a[:h // 8, :w // 8].reshape(-1, 3), a[:h // 8, -w // 8:].reshape(-1, 3)])
    d = cv2.GaussianBlur((np.abs(a - np.median(corners, 0)).max(-1) > 28).astype(np.float32), (0, 0), h / 170)
    return (_oval(card["f"][0], w, h, 1.35, 1.6, 1.0, 0.08) * np.clip((d - 0.5) / 0.3, 0, 1)).astype(np.float32)


def _outline(cell, box):
    """
    in:  cell — a 512 x 512 picture of one head; box — its face
    out: mask of the head in it (GrabCut)
    """
    np, cv2 = _kit["np"], _kit["cv2"]
    b = cv2.resize(cell, (256, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    q = [v / 2 for v in box[:4]]
    g = np.where(_oval(q, 256, 256, 1.5, 1.75, 1.15) > 0.5, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    g[_oval(q, 256, 256, 1.0, 1.1, 1.0) > 0.5] = cv2.GC_PR_FGD
    g[_oval(q, 256, 256, 0.5, 0.6, 0.7) > 0.5] = cv2.GC_FGD
    cv2.grabCut(b, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    m = ((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)).astype(np.uint8)
    lab = cv2.connectedComponents(m)[1]
    at = lab[int(min(255, max(0, q[1] + q[3] / 2))), int(min(255, max(0, q[0] + q[2] / 2)))]
    m = cv2.dilate((lab == at).astype(np.uint8), np.ones((7, 7), np.uint8))
    return cv2.resize(m.astype(np.float32), (CELL, CELL), interpolation=cv2.INTER_LINEAR)


def _tokens(pipe, text):
    """
    in:  text — a description
    out: its tokens in the pipeline's chat form
    """
    s = pipe.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=True)
    return pipe.tokenizer(s).input_ids


def _word_rows(pipe, text, part):
    """
    in:  text — a description; part — words that stand in it
    out: the rows of part's tokens
    """
    pieces = [pipe.tokenizer.decode([i]) for i in _tokens(pipe, text)]
    at, o, rows = "".join(pieces).index(part), 0, []
    for n, x in enumerate(pieces):
        if o < at + len(part) and o + len(x) > at:
            rows.append(n)
        o += len(x)
    return rows


def _best_pairs(cost):
    """
    in:  cost — [n][m] finite numbers
    out: pairs (i, j), each row and column at most once, min(n, m) of them, the sum smallest (Hungarian method)
    """
    np = _kit["np"]
    if cost.shape[0] > cost.shape[1]:
        return [(i, j) for j, i in _best_pairs(cost.T)]
    n, m = cost.shape
    u, v, mate, way = np.zeros(n + 1), np.zeros(m + 1), np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        mate[0], j0 = i, 0
        low, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            red = cost[mate[j0] - 1] - u[mate[j0]] - v[1:]
            better = ~used[1:] & (red < low[1:])
            low[1:][better], way[1:][better] = red[better], j0
            j1 = 1 + int(np.argmin(np.where(used[1:], np.inf, low[1:])))
            d = low[j1]
            u[mate[used]] += d
            v[used] -= d
            low[~used] -= d
            j0 = j1
            if mate[j0] == 0:
                break
        while j0:
            mate[j0] = mate[way[j0]]
            j0 = way[j0]
    return [(mate[j] - 1, j - 1) for j in range(1, m + 1) if mate[j]]


def _whose(pipe, im, numbers, att, text):
    """
    in:  im — the scene; numbers — its characters; att — attention of its rows to the words; text — its description
    out: {number: face}
    """
    import torch
    np = _kit["np"]
    faces = _faces(im)
    if not faces:
        return {}
    big = max(f[0][2] for f in faces)
    faces = [f for f in faces if f[0][2] > 0.3 * big]
    a = torch.stack(att).mean(0)
    a = a / a.mean(0, keepdim=True)
    gw, gh = im.width // 16, im.height // 16
    share, like = np.zeros((len(faces), len(numbers))), np.zeros((len(faces), len(numbers)))
    rows_of = [_word_rows(pipe, text, _person(n)["look"]) for n in numbers]
    for j, f in enumerate(faces):
        x, y, w, h = f[0][:4]
        rows = [r * gw + c for r in range(max(0, int((y - h * 0.3) / 16)), min(gh, int((y + h * 2.2) / 16) + 1))
                for c in range(max(0, int((x - w * 0.4) / 16)), min(gw, int((x + w * 1.4) / 16) + 1))]
        v = a[rows].mean(0)
        for k, n in enumerate(numbers):
            share[j, k], like[j, k] = float(v[rows_of[k]].mean()), _alike(_person(n)["cards"][0]["f"], f)
    p = share / share.sum(0, keepdims=True)
    p = p / p.sum(1, keepdims=True)
    pairs = _best_pairs(-(np.log(p + 1e-6) + np.nan_to_num(like)))
    return {numbers[k]: faces[j] for j, k in pairs}


def _territory(whose, w, h):
    """
    in:  whose — {number: face}; w, h — of the picture
    out: [h][w] the id of the character whose head is nearest, -1 where none is
    """
    np, cv2 = _kit["np"], _kit["cv2"]
    own, best = np.full((h // 16, w // 16), -1), np.full((h // 16, w // 16), 1.0)
    yy, xx = np.mgrid[0:h // 16, 0:w // 16] * 16 + 8
    for n, f in whose.items():
        x, y, fw, fh = f[0][:4]
        r = np.sqrt(((xx - x - fw / 2) / (max(fw, fh * 0.8) * 1.1)) ** 2 + ((yy - y - fh * 0.4) / (fh * 1.2)) ** 2)
        own[r < best] = _person(n)["id"]
        best = np.minimum(best, r)
    return cv2.resize(own.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(int)


def _facing(f):
    """
    in:  f — a face
    out: words for where the head is turned, from the nose between the eyes
    """
    q = _shape(f)
    v = float(q[2, 0] - (q[0, 0] + q[1, 0]) / 2)
    if abs(v) < 0.07:
        return "facing the camera"
    side = "left" if v < 0 else "right"
    return "head turned to the %s%s, looking to the %s, not at the camera" % (side, ", side profile" if abs(v) > 0.3 else "", side)


def _mouth(f):
    """
    in:  f — a face
    out: width of its mouth over the distance of its eyes (wider when it laughs)
    """
    np, q = _kit["np"], _points(f)
    return float(np.hypot(*(q[3] - q[4])) / max(1.0, np.hypot(*(q[0] - q[1]))))


def _mood(prompt, n):
    """
    in:  prompt — the scene as written, with {number} or {name}; n — a character
    out: (words for its head: mouth and gaze only, True when it laughs). What the hands do is left out on purpose: a head
         drawn with those words gets hands of its own
    """
    part = " ".join([prompt.split("{")[0]] + re.findall(r"\{\s*%s\s*\}([^{]*)" % re.escape(str(n)), prompt)).lower()   # what is said of all comes first
    say, laughs = [], bool(re.search(r"\blaugh|\bgrin|\bbeam|\bcheer|(broad|big|wide|bright)(ly)? smil|smil\w* (broad|wide|bright)", part))
    if laughs:
        say.append("laughing with an open mouth")
    elif re.search(r"\bblow\w* (out|on|at|air|the candle)|puffed cheeks", part):
        say.append("cheeks full, blowing air with pursed lips")
    elif re.search(r"\bsing(s|ing)?\b|\bshout|mouth (is |wide |slightly )?open|open mouth|\bamaze|\bastonish", part):
        say.append("mouth open")
    elif re.search(r"\bsmil", part):
        say.append("smiling")
    if re.search(r"eyes closed|closed eyes|asleep|sleeping", part):
        say.append("eyes closed")
    elif re.search(r"(look|gaz|star|peer|glanc)\w* (\w+ )?down|head (\w+ )?(down|bowed|lowered|bent)|eyes (\w+ )?down", part):
        say.append("eyes looking down")
    elif re.search(r"(look|gaz|star|peer|glanc)\w* (\w+ )?up|head (\w+ )?(up|back)\b|eyes (\w+ )?up", part):
        say.append("eyes looking up")
    return "".join(", " + x for x in say), laughs


def _latents(pipe, im):
    """
    in:  im — a picture
    out: its latents
    """
    import torch
    np, v = _kit["np"], pipe.vae
    x = torch.from_numpy(np.asarray(im).copy()).cuda().float().permute(2, 0, 1)[None] / 127.5 - 1
    with torch.inference_mode():
        z = v.encode(x.to(next(v.parameters()).dtype)).latent_dist.mode().float()
        return (z - v.config.shift_factor) * v.config.scaling_factor


def _held(pipe, x0, steps, seed, free=None):
    """
    in:  x0 — latents; steps — the picture is held at x0 up to this step; seed; free — mask that is let go after it
         (None: everything)
    out: the change of _hooked that does it
    """
    import torch
    noise = torch.randn(x0.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))

    def change(i, x):
        if i + 1 > steps and free is None:
            return x
        s = float(pipe.scheduler.sigmas[i + 1])
        y = ((1 - s) * x0 + s * noise).to(x.dtype)
        return y if i + 1 <= steps else torch.where(free, x, y)
    return change


def _phrases(pipe, common, phrases, cells):
    """
    in:  common — words for the whole picture; phrases — one a cell; cells — [rows] the phrase of every picture row, -1: none
    out: embeddings, mask of the picture's and words' rows, mask of the words' rows: a cell sees its own phrase and itself
    """
    import torch
    with torch.inference_mode():
        e = [pipe.encode_prompt(prompt=x, device="cuda", do_classifier_free_guidance=False)[0][0] for x in [common] + phrases]
    c = torch.cat([torch.full((len(x),), i - 1) for i, x in enumerate(e)])
    c = torch.cat([c, torch.full(((-len(c)) % 32,), -1)]).cuda()
    g = torch.as_tensor(cells).flatten().cuda()
    n = len(g)
    m = torch.ones(n + len(c), n + len(c), dtype=torch.bool, device="cuda")
    words = (c[:, None] == c[None]) | (c[None] == -1)
    seen = (c[None] == -1) | (g[:, None] == c[None])
    m[n:, n:], m[:n, n:], m[n:, :n] = words, seen, seen.T | (c[:, None] == -1)
    m[:n, :n] = (g[:, None] == g[None]) | (g[None] == -1) | (g[:, None] == -1)
    return torch.cat(e), m, words


def _card_for(n, f, laughs):
    """
    in:  n — a character; f — its face in the scene; laughs — it laughs there
    out: the card turned most like it, a little for the card's likeness
    """
    cards = [c for c in _person(n)["cards"] if c["pose"] == "laughing" and c["sim"] > 0.3] if laughs else []
    cards = cards or [c for c in _person(n)["cards"] if c["pose"] != "laughing"]
    return min(cards, key=lambda c: _angle(c["f"], f) + 0.25 * (1 - c["sim"]))


def _heads(pipe, im, whose, seed, prompt):
    """
    in:  im — the scene; whose — {number: face}; seed; prompt — as written
    out: (the picture with every head that passed the check drawn from its card, numbers whose head stayed as drawn)
    """
    np = _kit["np"]
    out, own = np.asarray(im).astype(float).copy(), _territory(whose, im.width, im.height)
    todo, left = [], []
    for n, f in whose.items():
        mood, laughs = _mood(prompt, n)
        c = _card_for(n, f, laughs)
        todo.append((n, f, c if _angle(c["f"], f) < 0.2 else None, mood))
    while todo:
        failed = _head_sheet(pipe, im, out, own, todo[:6], seed)
        todo = todo[6:]
        for n, f, c, mood in failed:
            if c is None:
                left.append(n)
            else:
                todo.append((n, f, None, mood))              # once more from the words alone
    from PIL import Image
    return Image.fromarray(out.clip(0, 255).astype("uint8")), left


def _head_sheet(pipe, im, out, own, batch, seed):
    """
    in:  im — the scene; out — the picture under work, changed in place; own — _territory; batch — up to six
         (number, face, card or None, words for the head); seed
    out: the entries whose new head did not pass
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image
    np, cv2 = _kit["np"], _kit["cv2"]
    w, h, src = SHEET_W, SHEET_H, np.asarray(im)
    sheet, canvas = np.full((h, w, 3), 205, np.uint8), np.full((h, w, 3), 205.0)
    cells, card_of, free = np.full((h // 16, w // 16), -1), np.full((h, w), -1), np.zeros((h, w), np.float32)
    phrases, info = [], []
    for e, (n, f, card, mood) in enumerate(batch):
        ox, oy = e % 3 * CELL, e // 3 * CELL
        x, y, fw, fh = f[0][:4]
        z = CELL / (3.4 * max(fw, fh * 0.8))
        to = np.array([[z, 0, ox + 256 - z * (x + fw / 2)], [0, z, oy + 310 - z * (y + fh / 2)]])
        cell = np.zeros((h, w), np.float32)
        cell[oy:oy + CELL, ox:ox + CELL] = 1
        big = cv2.warpAffine(src, to, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        sheet[cell > 0] = big[cell > 0]
        g = f[0].copy()
        g[4:14] = (_points(f) @ to[:, :2].T + to[:, 2]).flatten()
        g[:4] = [x * z + to[0, 2], y * z + to[1, 2], fw * z, fh * z]
        g = (g, None)
        cells[oy // 16:(oy + CELL) // 16, ox // 16:(ox + CELL) // 16] = e
        phrases.append("Close-up portrait photo of %s, %s%s" % (_person(n)["look"], _facing(f), mood))
        old = np.zeros((h, w), np.float32)
        old[oy:oy + CELL, ox:ox + CELL] = _outline(sheet[oy:oy + CELL, ox:ox + CELL], [g[0][0] - ox, g[0][1] - oy, g[0][2], g[0][3]])
        if card is None:
            allowed, grow = _oval(g[0], w, h, 1.0, 1.1, 1.0), np.maximum(old, _oval(g[0], w, h, 0.8, 0.9, 0.9))
        else:
            m = _onto(card["f"], g)
            a = cv2.warpAffine(card["mask"], m, (w, h), flags=cv2.INTER_AREA) * cell
            p = cv2.warpAffine(np.asarray(card["im"]), m, (w, h), flags=cv2.INTER_AREA).astype(float)
            canvas = canvas * (1 - a[..., None]) + p * a[..., None]
            card_of[a > 0.5] = e
            head = a.copy()
            head[int(max(0, g[0][1] + g[0][3] * 1.05)):] = 0        # nothing new below the chin
            allowed, grow = cv2.dilate(head, np.ones((17, 17), np.uint8)), np.maximum(old, head)
        inner = np.zeros((h, w), np.float32)
        inner[oy + 16:oy + CELL - 16, ox + 16:ox + CELL - 16] = 1
        reach = _oval(g[0], w, h, 1.5, 1.75, 1.15)
        free = np.maximum(free, np.minimum(cv2.dilate(grow, np.ones((25, 25), np.uint8)), reach) * inner)
        info.append((n, f, card, mood, to, ox, oy, g, old, allowed, reach))

    e, words, refine = _phrases(pipe, "Six separate close-up portrait photos in a grid of 3 columns and 2 rows, sharp faces", phrases, cells)
    packs = []
    if (card_of >= 0).any():
        kv = {}
        _hooked(pipe, "Six close-up portrait photos in a grid, plain light grey background", seed, w, h, keep=kv,
                change=_held(pipe, _latents(pipe, Image.fromarray(canvas.astype("uint8"))), STEPS, 5))
        for c in np.unique(card_of[card_of >= 0]):
            box = F.avg_pool2d(torch.tensor((card_of == c).astype(np.float32), device="cuda")[None, None], 16)[0, 0].flatten() > 0.4
            at = box.nonzero()[:, 0]
            packs.append({"kv": {s: (k[box], v[box]) for s, (k, v) in kv.items()}, "box": box,
                          "pos": torch.stack([torch.full_like(at, len(refine) + 1), at // (w // 16), at % (w // 16)], 1)})
        del kv
    fr = F.interpolate(torch.tensor(free, device="cuda")[None, None], scale_factor=1 / 8, mode="area") > 0.3
    new = _hooked(pipe, e, seed, w, h, change=_held(pipe, _latents(pipe, Image.fromarray(sheet)), 3, seed, fr),
                  packs=packs, words=words, refine=refine)
    return _put_back(new, out, own, info)


def _put_back(new, out, own, info):
    """
    in:  new — the drawn sheet; out, own — as _head_sheet; info — its entries
    out: the entries that did not pass; the others are laid into out
    """
    np, cv2 = _kit["np"], _kit["cv2"]
    a_new, failed = np.asarray(new), []
    h, w = a_new.shape[:2]
    for n, f, card, mood, to, ox, oy, g, old, allowed, reach in info:
        fw, mid = g[0][2], _points(g).mean(0)
        found = [q for q in _faces(new.crop((ox, oy, ox + CELL, oy + CELL)), 1) if q[0][2] > 0.45 * fw]
        for q in found:
            q[0][[0, 4, 6, 8, 10, 12]] += ox
            q[0][[1, 5, 7, 9, 11, 13]] += oy
        near = [q for q in found if np.hypot(*(_points(q).mean(0) - mid)) < 0.35 * fw]
        front = _person(n)["cards"][0]["f"]
        ok = len(near) == 1 and _angle(near[0], g) < 0.12 and abs(_mouth(near[0]) - _mouth(g)) < MOUTH and not any(
            q is not near[0] and np.hypot(*(_points(q).mean(0) - _points(near[0]).mean(0))) < 1.3 * fw for q in found)
        # from the card: the same person; from the words: not less like the card than the scene's head
        if not ok or _alike(front, near[0]) < (SAME if card else _alike(front, f)):
            failed.append((n, f, card, mood))
            continue
        head = np.zeros((h, w), np.float32)
        box = [near[0][0][0] - ox, near[0][0][1] - oy, near[0][0][2], near[0][0][3]]
        head[oy:oy + CELL, ox:ox + CELL] = _outline(a_new[oy:oy + CELL, ox:ox + CELL], box)
        a = np.maximum(np.maximum(old, np.minimum(head, allowed)), _oval(g[0], w, h, 0.7, 0.7, 0.75))
        cell = np.zeros((h, w), np.float32)
        cell[oy + 8:oy + CELL - 8, ox + 8:ox + CELL - 8] = 1
        a = cv2.GaussianBlur(np.minimum(a, reach) * cell, (0, 0), 4)
        size, back = (out.shape[1], out.shape[0]), cv2.invertAffineTransform(to)
        p = cv2.warpAffine(a_new, back, size, flags=cv2.INTER_AREA).astype(float)
        k = cv2.warpAffine(a, back, size, flags=cv2.INTER_AREA)
        other = cv2.GaussianBlur(((own >= 0) & (own != _person(n)["id"])).astype(np.float32), (0, 0), 3)     # a neighbour's head stays
        k = (k * np.maximum(1 - other, _oval(f[0], *size, 1.0, 1.0, 1.0)))[..., None]
        out[:] = out * (1 - k) + p * k
    return failed


def _fill(prompt, numbers):
    """
    in:  prompt — with {number} or {name} where a character first appears; numbers — the scene's characters
    out: the prompt with their looks; the same braces again: "the ..."
    """
    seen = set()

    def put(m):
        n = " ".join(m[1].split())
        n = int(n) if n.isdigit() else n
        if n not in numbers:
            raise ToolError("prompt: {%s} is not in characters; there are %s" % (n, ", ".join("{%s}" % x for x in numbers)))
        look = _person(n)["look"]
        if n in seen:
            return re.sub(r"^an? ", "the ", re.split(r" with | wearing | in a ", look)[0])
        seen.add(n)
        return look
    text = re.sub(r"\{([^{}]+)\}", put, prompt)
    lost = [n for n in numbers if n not in seen]
    if lost:
        raise ToolError("prompt: write %s where the character stands, in place of a description of the person"
                        % ", ".join("{%s}" % n for n in lost))
    return text


def _draw_cast(pipe, prompt, numbers, w, h, seed):
    """
    in:  pipe; prompt, w, h, seed — as _draw; numbers — the scene's characters
    out: (the picture, a line for the model: whose face is not visible, whose head stayed as first drawn)
    """
    text = _fill(prompt, numbers)
    n = len(_tokens(pipe, text))
    if n > WORDS_MAX:
        raise ToolError("prompt with the looks of the characters: %d tokens, at most %d; shorten the prompt or name fewer characters" % (n, WORDS_MAX))
    att = []
    im = _hooked(pipe, text, seed, w, h, att=att)
    whose = _whose(pipe, im, numbers, att, text)
    del att
    left = []
    if whose:
        im, left = _heads(pipe, im, whose, seed, prompt)
    say = ""
    lost = [n for n in numbers if n not in whose]
    if lost:
        say += "; no face visible of %s" % ", ".join("%s" % n for n in lost)
    if left:
        say += "; head kept as first drawn, may look less like the character: %s" % ", ".join("%s" % n for n in left)
    return im, say


def _numbers(v):
    """
    in:  v — the characters argument
    out: numbers of example characters and names of own ones (then in _own), each once
    """
    if v is None or v == []:
        return []
    if not CAST:
        raise ToolError("characters: this server has no characters")
    if not isinstance(v, list) or any(isinstance(n, bool) or not isinstance(n, (int, str)) for n in v):
        raise ToolError("characters: a list of numbers from list_characters and links of the user's character pictures")
    out = []
    for n in sorted(dict.fromkeys(v), key=lambda x: not str(x).startswith("data:")):    # links first: a name beside its link is the same person
        if isinstance(n, str) and n.startswith("data:image/"):
            c = _own_person(n)
            n = c["name"]
            if n in _own:
                raise ToolError("characters: two different characters are named %s; make one again under another name" % n)
            c["id"] = max(_cast, default=0) + 1 + len(_own)
            _own[n] = c
        elif isinstance(n, str) and n.strip().isdigit():
            n = int(n)
        if isinstance(n, int) and n not in _cast:
            raise ToolError("characters: no character %d; list_characters gives the numbers" % n)
        if isinstance(n, str) and n not in _own:
            raise ToolError("characters: %s is no character picture of this user; write its link as "
                            "/v1/qml/attachments/FILE-n/content, FILE-n from the user's message or create_character's result" % n[:80])
        if n not in out:
            out.append(n)
    return out


def _ready():
    """
    in:  none
    out: none; waits for the model and the cards, raises when they are not there
    """
    if not _loaded.wait(LOAD_WAIT_S):
        raise ToolError("the image model is still loading; try again in a few minutes")
    if _state["error"]:
        raise ToolError("image model: " + _state["error"])


def _cast_ready():
    """
    in:  none
    out: none; as _ready, and raises when the character folder was not usable
    """
    _ready()
    if _state["cast_error"]:
        raise ToolError("characters: " + _state["cast_error"])


def tool_create_character(a):
    """
    in:  a — {name, look, seed}
    out: MCP content: a short text and the character picture, one PNG that create takes in characters
    """
    from PIL.PngImagePlugin import PngInfo
    name, look = _name(a.get("name")), _look(a.get("look"))
    seed = _seed(a.get("seed"))
    _cast_ready()
    import torch
    text = ("A grid of six photos, 3 columns and 2 rows, all of the same person, %s, plain light grey background in every photo. "
            "Top row: %s. Bottom row: %s. Close-up portraits, same face, same hair, same clothes"
            % (look, "; ".join(w for _, w in VIEWS[:3]), "; ".join(w for _, w in VIEWS[3:])))
    best = None
    try:
        for k in range(CARD_TRIES if a.get("seed") is None else 1):
            at = (seed + k) % (1 << 31)
            im = _draw(_state["pipe"], text, SHEET_W, SHEET_H, at)
            cards = _cut_cards(im)
            good = [c["pose"] for c in cards if c["sim"] >= SAME]
            if cards and (best is None or len(good) > len(best[2])):
                best = (im, at, good)
            if len(good) >= 4:
                break
    finally:
        torch.cuda.empty_cache()
    if best is None:
        raise ToolError("no usable face came out; describe a person with a visible face (age, hair, face, clothes)")
    im, seed, good = best
    about = PngInfo()
    about.add_itxt(CARD_TEXT, json.dumps({"name": name, "look": look, "seed": seed}, ensure_ascii=False))
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=6, pnginfo=about)
    part = _png_part(buf.getvalue(), look)
    part["resource"]["uri"] = "file:///character-%s-%s.png" % (name.replace(" ", "_"), time.strftime("%H%M%S"))
    return [{"type": "text", "text": "made the character %s (seed %d), %d of 6 views show the same face. To draw this person in a "
                                     "scene: create with characters [\"/v1/qml/attachments/FILE-n/content\"], FILE-n as named "
                                     "below, and {%s} in the prompt" % (name, seed, len(good), name)}, part]


def tool_list_characters(a):
    """
    in:  a — {pictures}
    out: JSON text {characters: [{number, name, look}]}; with pictures also {sheet: {url, columns, side}}, one small JPEG of
         the faces in the list's order
    """
    _cast_ready()
    r = {"characters": [{"number": n, "name": c["name"], "look": c["look"]} for n, c in _cast.items()]}
    if a.get("pictures") is True:
        from PIL import Image
        side, cols = 64, 5
        sheet = Image.new("RGB", (side * cols, side * max(1, (len(_cast) + cols - 1) // cols)), "white")
        for i, c in enumerate(_cast.values()):
            card = c["cards"][0]
            x, y, w, h = card["f"][0][:4]
            s = 2.0 * max(w, h)
            cx, cy = x + w / 2, y + h * 0.42
            face = Image.new("RGB", (int(s), int(s)), card["im"].getpixel((4, 4)))        # past the card's edge: its background
            face.paste(card["im"], (int(s / 2 - cx), int(s / 2 - cy)))
            sheet.paste(face.resize((side, side), Image.LANCZOS), (i % cols * side, i // cols * side))
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=65)
        r["sheet"] = {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), "columns": cols, "side": side}
    return json.dumps(r, ensure_ascii=False)


def tool_create(a):
    """
    in:  a — {prompt, width, height, seed, characters}
    out: MCP content: a short text and the PNG image
    """
    prompt = a.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ToolError("prompt required")
    people = a.get("characters") or []
    if people and a.get("width") is None and a.get("height") is None:
        w, h = SHEET_W, SHEET_H                         # room for the faces
    else:
        w, h = _side(a.get("width"), "width"), _side(a.get("height"), "height")
    seed = _seed(a.get("seed"))
    if REMOTE:
        return _remote(prompt[:2000], w, h, seed)
    _cast_ready() if people and CAST else _ready()
    _own.clear()
    people, note = _numbers(people), ""
    import torch
    try:
        if people:
            img, note = _draw_cast(_state["pipe"], prompt[:2000], people, w, h, seed)
        else:
            img = _draw(_state["pipe"], prompt[:2000], w, h, seed)
    finally:
        _own.clear()
        # the picture's working memory back to the GPU: kept by torch's cache it stays taken (about 5 GB at 1024 x 1024),
        # and the engine and the other tool servers on the same GPU (OCR) cannot use it
        torch.cuda.empty_cache()
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=1)              # the same pixels as level 6, about 7 % larger, 0.1 s instead of 0.4 s
    return [{"type": "text", "text": "made a %dx%d image (seed %d)%s" % (w, h, seed, note)},
            _png_part(buf.getvalue(), prompt)]


SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "description": "in English, concrete: the objects and where they are (left / center / right), "
                                                    "the style the user asked for (or, when none was asked, one that fits the purpose), "
                                                    "background, colors; words to show in the picture only as short English labels in quotes"},
        "width": {"type": "integer", "description": "pixels, a multiple of 64 from 512 to 1536 (default 1024)"},
        "height": {"type": "integer", "description": "pixels, a multiple of 64 from 512 to 1536 (default 1024)"},
        "seed": {"type": "integer", "description": "leave out for a new picture. To change a picture made earlier: the seed its result "
                                                  "named (made a WxH image (seed N))"},
    },
    "required": ["prompt"],
    "additionalProperties": False,
}

TOOLS = [({"name": "create",
           "description": "Make a picture (photo, illustration, scene, icon-style figure) from a text description. Write the "
                          "prompt in English and concretely: the objects and their places, the style the user asked for, background and colors, and "
                          "any words only as short English labels in quotes (the model cannot write Korean or long text). To change a picture made earlier in the "
                          "chat, call this again with that picture's seed, width and height and its prompt word for word, only "
                          "the words of the asked change different: the rest of the picture then stays nearly the same. Not for "
                          "diagrams with many words, boxes and arrows: use slide__create or diagram__create. The server keeps "
                          "the image and gives the user its link.",
           "inputSchema": SCHEMA,
           "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": False}}, tool_create)]

if CAST:
    SCHEMA["properties"]["characters"] = {
        "type": "array", "items": {"anyOf": [
            {"type": "integer", "description": "number of an example character"},
            {"type": "string", "description": "always the whole link /v1/qml/attachments/FILE-n/content, never only the name or FILE-n"}]},
        "description": "the registered people in the picture; leave out when the user names none. An example character: its number "
                       "from list_characters. The user's own character: the link of its picture, "
                       "\"/v1/qml/attachments/FILE-12/content\", FILE-12 from create_character's result or the user's message. "
                       "So for the user's line [캐릭터: 3 요리사, 민지 FILE-12] write characters [3, \"/v1/qml/attachments/FILE-12/content\"]. In the prompt {3} "
                       "or {민지} (the name, exactly as given) stands for the whole person: the server puts the look there. The "
                       "verb follows at once: \"{3} stands behind the counter and smiles\". The look has age, hair AND "
                       "clothes: never write \"wears\", \"in a dress\" or who it is, unless the user asks for other clothes. "
                       "Everyone exactly once in braces, afterwards he or she"}
    TOOLS[0][0]["description"] += (
        " With characters: a photo, never an illustration (they are photographed people). Write the prompt as one paragraph, at most 120 words. First the number of people and the place, then "
        "for every character what he or she does, holds and looks at, and how they stand to each other (in front of, behind, next "
        "to). A person who looks at something in the background is seen from behind. Default size then 1536 x 1024.")
    TOOLS.append(({"name": "list_characters",
                   "description": "The example characters (number, name, look) that create can draw as the same person in every "
                                  "picture. Call it when the user names one of them or asks which there are. Characters the user "
                                  "made are not here: they are the user's files character-NAME-....png.",
                   "inputSchema": {"type": "object", "properties": {
                       "pictures": {"type": "boolean", "description": "for a screen: also a sheet of their faces; leave out in a chat"}},
                       "additionalProperties": False},
                   "annotations": {"readOnlyHint": True, "openWorldHint": False, "idempotentHint": True}}, tool_list_characters))
    TOOLS.append(({"name": "create_character",
                   "description": "Make a new character of the user: an invented person that create can then draw with the same face "
                                  "in every picture. Call it when the user asks to make or register a character. The result is one "
                                  "picture with six close-ups, kept as the user's file. To make it again, call it again; for a small "
                                  "change keep the seed of the result and change the words of the look.",
                   "inputSchema": {"type": "object", "properties": {
                       "name": {"type": "string", "description": "the name the user gives, as written (Korean stays Korean)"},
                       "look": {"type": "string", "description": "in English, one phrase that starts with a or an: age, man or woman, "
                                                                 "face, hair, clothes; e.g. \"a 25 year old Korean woman with short "
                                                                 "black bobbed hair, a round face, wearing a yellow raincoat\". Only the person: "
                                                                 "no place, no pose, no name"},
                       "seed": {"type": "integer", "description": "leave out for a new character; the seed of an earlier result to change it"}},
                       "required": ["name", "look"], "additionalProperties": False},
                   "annotations": {"readOnlyHint": False, "openWorldHint": False, "idempotentHint": False}}, tool_create_character))

if __name__ == "__main__":
    if not REMOTE:
        threading.Thread(target=_load, daemon=True).start()
    serve("qml-image", "1.0", TOOLS)
