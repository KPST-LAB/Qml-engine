# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""Monitor of the web UI server: samples of this machine (GPU, CPU, memory, disk; the GPU cards only where nvidia-smi is, that is
where the engine runs beside the web UI) and the last requests this server relayed, with the engine's own times of each.
A thread takes a sample every 2 s and keeps the last 150 (5 minutes).
  start()                               the sampling thread
  record(user, engine, kind, usage, qml) one answered request (called where its usage is counted)
  snapshot(user, all_users)             what the monitor screen draws
  start_engines(engines, fetch)         a thread: each engine's own samples (GET /v1/qml/monitor) every 5 s"""
import os, subprocess, threading, time

N = 150
S = {"t": [], "gpu": [], "vram": [], "temp": [], "power": [], "cpu": [], "ram": [], "disk_r": [], "disk_w": [], "decode": [], "prefill": []}
HOST = {}         # gpu name, vram_total, power_limit, pcie, cores, ram_total
REQ = []          # {at, user, engine, kind, input, reused, output, queue_s, prefill_s, decode_s, sec}
ENG = {}          # engine id -> {"status": HTTP status or 0, "data": the engine's /v1/qml/monitor answer or None}
LOCK = threading.Lock()
_prev = {}


def _push(k, v):
    S[k].append(v)
    del S[k][:-N]


def _gpu():
    """out: (load %, memory used GB, temperature, power W) of the first GPU, or None where nvidia-smi is not."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        rows = [[v.strip() for v in l.split(",")] for l in r.stdout.strip().splitlines() if l.strip()]
        f = lambda v: float(v) if v.replace(".", "", 1).isdigit() else 0.0
        x = rows[0]
        HOST.update(gpu=x[0] + (" x %d" % len(rows) if len(rows) > 1 else ""), vram_total=round(sum(f(q[3]) for q in rows) / 1024, 1),
                    power_limit=round(sum(f(q[6]) for q in rows)), pcie="Gen%s x%s" % (x[7], x[8]))
        return (round(sum(f(q[1]) for q in rows) / len(rows)), round(sum(f(q[2]) for q in rows) / 1024, 2), max(f(q[4]) for q in rows), round(sum(f(q[5]) for q in rows)))
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def _host():
    """out: (cpu %, memory used GB, disk read MB/s, disk write MB/s) since the sample before; zeros where /proc is not."""
    try:
        now = time.time()
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:8]]
        idle, total = v[3] + v[4], sum(v)
        with open("/proc/meminfo") as f:
            m = {l.split(":")[0]: int(l.split()[1]) for l in f if l.split(":")[0] in ("MemTotal", "MemAvailable")}
        rd = wr = 0
        with open("/proc/diskstats") as f:
            for l in f:
                p = l.split()
                whole = (p[2].startswith(("sd", "vd")) and not p[2][-1].isdigit()) or (p[2].startswith("nvme") and "p" not in p[2])
                if whole:
                    rd, wr = rd + int(p[5]) * 512, wr + int(p[9]) * 512
        dt = max(0.001, now - _prev.get("at", now - 2))
        cpu = 100.0 * (1 - (idle - _prev["idle"]) / max(1, total - _prev["total"])) if _prev else 0.0
        out = (round(max(0.0, min(100.0, cpu)), 1), round((m["MemTotal"] - m["MemAvailable"]) / 1048576, 1),
               round(max(0, rd - _prev.get("rd", rd)) / dt / 1e6, 1), round(max(0, wr - _prev.get("wr", wr)) / dt / 1e6, 1))
        _prev.update(at=now, idle=idle, total=total, rd=rd, wr=wr)
        HOST.update(cores=os.cpu_count() or 0, ram_total=round(m["MemTotal"] / 1048576))
        return out
    except (OSError, KeyError, IndexError, ValueError):
        return (0.0, 0.0, 0.0, 0.0)


def record(user, engine, kind, usage, qml):
    """in: who, engine id, feature, the answer's usage and qml objects. out: none; the request kept with its rates: decode =
    generated tokens over the engine's decode time, prefill = newly computed input tokens over (first token - queue - restore)."""
    if not usage:
        return
    q = qml or {}
    inp, out = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    det = usage.get("prompt_tokens_details")
    new_in = int(q.get("prefill_tokens") or 0) or (inp - int(det.get("cached_tokens") or 0) if isinstance(det, dict) else inp)
    dec_ms, pre_ms = float(q.get("decode_ms") or 0), float(q.get("ttft_ms") or 0) - float(q.get("queue_ms") or 0) - float(q.get("restore_ms") or 0)
    with LOCK:
        REQ.append({"at": time.strftime("%H:%M:%S"), "user": user, "engine": engine, "kind": kind, "input": inp, "reused": max(0, inp - new_in), "output": out,
                    "queue_s": round(float(q.get("queue_ms") or 0) / 1000, 2), "decode_s": round(out / (dec_ms / 1000), 1) if out and dec_ms > 0 else 0,
                    "prefill_s": round(new_in / (pre_ms / 1000)) if new_in and pre_ms > 0 else 0,
                    "sec": round((float(q.get("ttft_ms") or 0) + dec_ms) / 1000, 1), "context": int(q.get("context_tokens") or 0)})
        del REQ[:-500]


def start():
    def run():
        while True:
            g, hst = _gpu(), _host()
            with LOCK:
                _push("t", time.strftime("%H:%M:%S"))
                for k, v in zip(("gpu", "vram", "temp", "power"), g or (0, 0, 0, 0)):
                    _push(k, v)
                for k, v in zip(("cpu", "ram", "disk_r", "disk_w"), hst):
                    _push(k, v)
                last = REQ[-1] if REQ else {}
                _push("decode", last.get("decode_s", 0))
                _push("prefill", last.get("prefill_s", 0))
            time.sleep(2)
    threading.Thread(target=run, daemon=True).start()


def start_engines(engines, fetch):
    """in: the engine configs, fetch(engine) -> (status, JSON). out: none; a thread asks each engine for its own samples of
    its machine and process every 5 s (it samples every 2 s and keeps 5 minutes, so one answer holds the whole series).
    An engine without the path (404, a build before it) or one that cannot be reached keeps no data: the screen then shows
    this machine's samples as before."""
    def run():
        while True:
            for e in engines:
                try:
                    st, d = fetch(e)
                except OSError:
                    st, d = 0, None
                with LOCK:
                    ENG[e["id"]] = {"status": st, "data": d if st == 200 and isinstance(d, dict) else None}
            time.sleep(5)
    threading.Thread(target=run, daemon=True).start()


def snapshot(user, all_users):
    """in: who asks, whether every user's requests are shown (an administrator). out: the monitor screen's data."""
    with LOCK:
        mine = [r for r in REQ if all_users or r["user"] == user]
        dec, pre = [r["decode_s"] for r in mine if r["decode_s"]], [r["prefill_s"] for r in mine if r["prefill_s"]]
        tin = sum(r["input"] for r in mine)
        # the engines' own machine samples: administrators only (the engine gives them to its tenant administrator)
        eng = {k: v["data"] for k, v in ENG.items() if v["data"]} if all_users else {}
        return {"series": {k: list(v) for k, v in S.items()}, "host": dict(HOST), "has_gpu": "gpu" in HOST, "engine_mon": eng,
                "requests": [dict(r, user=r["user"] if all_users else "") for r in reversed(mine[-80:])], "total": len(mine),
                "speed": {"decode_avg": round(sum(dec) / len(dec), 1) if dec else 0, "decode_min": min(dec or [0]), "decode_max": max(dec or [0]),
                          "prefill_avg": round(sum(pre) / len(pre)) if pre else 0, "prefill_min": min(pre or [0]), "prefill_max": max(pre or [0]),
                          "input": tin, "output": sum(r["output"] for r in mine), "reused_pct": round(100 * sum(r["reused"] for r in mine) / tin) if tin else 0,
                          "last": mine[-1] if mine else None, "since": mine[0]["at"] if mine else ""}}
