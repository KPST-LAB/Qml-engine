# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""What the setup needs to know of a model file: its sizes, whether it is a mixture of experts, its KV bytes per token."""
import glob
import json
import os
import re
import struct

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9
TABLES, IQ4_NL = "per_layer_token_embd", 20


class ModelError(Exception):
    """not a model file this program reads: the text says why"""


def gguf_header(path):
    """in: a GGUF file. out: (metadata without the long lists, [(tensor name, bytes, type)]); raises ModelError"""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        def get(fmt):
            raw = f.read(struct.calcsize("<" + fmt))
            if len(raw) != struct.calcsize("<" + fmt):
                raise ModelError("%s: the file ends in its header" % path)
            return struct.unpack("<" + fmt, raw)

        def text():
            n, = get("Q")
            if n > size:
                raise ModelError("%s: broken header" % path)
            return f.read(n).decode("utf-8", "replace")

        def value(kind):
            if kind == STRING:
                return text()
            if kind == ARRAY:
                sub, n = get("IQ")
                if n > size:
                    raise ModelError("%s: broken header" % path)
                if sub in SCALAR and n > 4096:
                    f.seek(n * struct.calcsize("<" + SCALAR[sub]), 1)
                    return None
                vals = [value(sub) for _ in range(n)]
                return vals if n <= 4096 else None
            if kind not in SCALAR:
                raise ModelError("%s: unknown value type %d" % (path, kind))
            return get(SCALAR[kind])[0]

        if f.read(4) != b"GGUF":
            raise ModelError("%s: not a GGUF file" % path)
        get("I")
        n_tensor, n_kv = get("QQ")
        kv = {}
        for _ in range(n_kv):
            key = text()
            kv[key] = value(get("I")[0])
        at = []
        for _ in range(n_tensor):
            name = text()
            get("%dQ" % get("I")[0])
            kind, off = get("IQ")
            at.append((off, name, kind))
        data = f.tell()
    at.sort()
    ends = [a[0] for a in at[1:]] + [size - data]
    return kv, [(name, end - off, kind) for (off, name, kind), end in zip(at, ends)]


def split_files(path):
    """in: a GGUF file. out: every file of its set (NAME-00001-of-00003.gguf ...), or the file alone; raises ModelError"""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    files = [path[:m.start()] + "-%05d-of-%s.gguf" % (i, m.group(2)) for i in range(1, int(m.group(2)) + 1)]
    for p in files:
        if not os.path.isfile(p):
            raise ModelError("%s is missing" % p)
    return files


def read(path):
    """in: a GGUF file or a Hugging Face folder.
    out: {path, name, arch, total, experts, tables (bytes), tables_host (the engine reads tables of their type from host memory only), moe, mtp, kv_token (bytes), ctx_max}; raises ModelError"""
    if os.path.isdir(path):
        return read_folder(path)
    files = split_files(path)
    kv, tensors = gguf_header(files[0])
    for p in files[1:]:
        tensors += gguf_header(p)[1]
    arch = kv.get("general.architecture") or ""

    def g(key, default=0):
        v = kv.get(arch + "." + key)
        return default if v is None else v
    layers, heads = g("block_count"), g("attention.head_count", 1)
    heads = max(heads) if isinstance(heads, list) else heads
    kv_heads = g("attention.head_count_kv", heads)
    kv_heads = kv_heads if isinstance(kv_heads, list) else [kv_heads] * layers
    recurrent = g("attention.recurrent_layers", [])
    head = g("embedding_length") // max(heads, 1)
    width = g("attention.key_length", head) + g("attention.value_length", head)
    held = sum(h for i, h in enumerate(kv_heads) if not (i < len(recurrent) and recurrent[i]))
    return {"path": files[0], "name": kv.get("general.name") or os.path.basename(path), "arch": arch,
            "total": sum(b for _, b, _ in tensors), "experts": sum(b for n, b, _ in tensors if "_exps" in n),
            "tables": sum(b for n, b, _ in tensors if n.startswith(TABLES)),
            "tables_host": any(k == IQ4_NL for n, _, k in tensors if n.startswith(TABLES)),
            "moe": g("expert_count") > 0, "mtp": g("nextn_predict_layers") > 0,
            "kv_token": held * width * 2, "ctx_max": g("context_length", 4096)}


def read_folder(path):
    """in: a Hugging Face folder. out: as read()"""
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError):
        raise ModelError("%s: no config.json: not a language model folder" % path)
    c = c.get("text_config") or c
    total = sum(os.path.getsize(p) for p in glob.glob(os.path.join(path, "*.safetensors")))
    if not total:
        raise ModelError("%s: no .safetensors files" % path)
    heads = c.get("num_attention_heads") or 1
    head = c.get("head_dim") or (c.get("hidden_size") or 0) // heads
    moe = any((c.get(k) or 0) > 0 for k in ("num_experts", "num_local_experts", "n_routed_experts"))
    return {"path": path, "name": os.path.basename(os.path.normpath(path)), "arch": c.get("model_type") or "", "total": total,
            "experts": int(total * 0.9) if moe else 0, "tables": 0, "tables_host": False, "moe": moe, "mtp": False,
            "kv_token": (c.get("num_hidden_layers") or 0) * (c.get("num_key_value_heads") or heads) * head * 4,
            "ctx_max": c.get("max_position_embeddings") or 4096}


def find(folders):
    """in: folders. out: the model files in them, first parts only, without embedding, drafter and vision files"""
    out = []
    for d in folders:
        for p in sorted(glob.glob(os.path.join(d, "*.gguf")) + glob.glob(os.path.join(d, "*", "*.gguf"))):
            n = os.path.basename(p).lower()
            m = re.search(r"-(\d{5})-of-\d{5}\.gguf$", n)
            if n.startswith(("bge-", "dflash-", "mtp-", "mmproj")) or (m and m.group(1) != "00001") or p in out:
                continue
            out.append(p)
    return out
