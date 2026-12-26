# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""Engine options for a model on this machine. The rules follow the tested option sets of docs/manual/devices.md."""
import glob
import os

GB = 1e9
EMBED = 1.3 * GB              # the embedding model of RIG on the GPU
SMALL = 13 * GB               # GPUs below it (8 to 12 GB) take the option sets of the small devices
CTX = (4096, 8192, 16384, 32768)


class PlanError(Exception):
    """the model does not run here: the text says why"""


def drafter(path):
    """in: the model file. out: its DFlash-2 drafter (dflash-<same name>) in the same folder, or None"""
    p = os.path.join(os.path.dirname(path), "dflash-" + os.path.basename(path))
    return p if os.path.isfile(p) else None


def options(m, gpus, ram, users, rig):
    """in: model.read(), device.gpus(), bytes of host memory available, "one" or "many", RIG wanted.
    out: ([engine options], placement word, rig usable); raises PlanError"""
    g = gpus[0]
    alike = [x for x in gpus if x["sm"] == g["sm"] and x["free"] >= 0.9 * g["free"]]
    vram = g["bytes"]
    small, big = vram < SMALL, vram >= 80 * GB
    room = g["free"] if not g["integrated"] else min(vram, ram)
    reserve = (2 if small else 3 if not big else 12) * GB
    slots = 1 if users == "one" else (8 if big else 4)
    ctx0 = min(CTX[0], m["ctx_max"])
    need = m["total"] + slots * ctx0 * m["kv_token"] + reserve + (EMBED if rig else 0)
    args, place, n = [], "gpu", 1
    if m["tables"] and need - m["tables"] <= room and (m["tables_host"] or (need > room and not g["integrated"])):
        args += ["--ple-host", "on" if m["tables"] * 1.3 < ram and not g["integrated"] else "file"]
        need -= m["tables"]
    if need > room:
        while n < len(alike) and need + (n - 1) * reserve > n * room:
            n += 1
        if need + (n - 1) * reserve > n * room:
            n = 1
    if n > 1:
        args += ["--gpus", str(n)]
        place = "gpus"
    elif need > room:
        if not m["moe"]:
            raise PlanError("needs %.0f GB of GPU memory, this GPU has %.0f GB" % (need / GB, room / GB))
        place = "host"
        args = []
        if g["integrated"]:
            args += ["--expert-host", "on", "--ple-host", "file"] if m["tables"] else ["--expert-host", "on"]
            rig = False                       # no memory left beside the model (devices.md section 4)
            args += ["--batch", "256", "--prefill-batch", "512"]
        else:
            if m["experts"] + max(4 * GB, 0.1 * ram) <= ram:
                args += ["--expert-host", "lend" if small else "on"]
                if m["tables"]:
                    args += ["--ple-host", "file"]
            else:
                args += ["--expert-host", "hybrid"]
                place = "disk"
            if small:
                args += ["--batch", "256", "--prefill-batch", "1024" if m["tables"] else "512"]
        slots = 1 if small or g["integrated"] else slots
    if place == "host" or place == "disk":
        ctx = min(4096 if small or g["integrated"] else 8192, m["ctx_max"])
    else:
        left = n * room - need + slots * ctx0 * m["kv_token"]
        ctx = max([c for c in CTX if c <= m["ctx_max"] and slots * c * m["kv_token"] <= left] or [ctx0])
        d = drafter(m["path"])
        if users == "one" and d and need + os.path.getsize(d) + GB <= room:
            args += ["--draft-model", d, "--mtp-tokens", "15"]
    return ["--slots", str(slots), "--ctx", str(ctx)] + args, place, rig


def embed_file(folders):
    """in: folders. out: the embedding model file in one of them, or None"""
    for d in folders:
        for p in [os.path.join(d, "bge-m3-f16.gguf")] + sorted(glob.glob(os.path.join(d, "*", "bge-m3-f16.gguf"))):
            if os.path.isfile(p):
                return p
    return None
