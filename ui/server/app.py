#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""QML web UI server: static files, accounts (sign-up, password login, administrator, personal API keys:
server/accounts.py), relay of /v1/* to a qml-engine with the user's identity (a browser login or a qck_ key of an
OpenAI client), and the small per-user records the engine has no API for yet (schedules, usage, notices).
Python standard library only (psycopg2 when the accounts are in PostgreSQL)."""
import argparse
import base64
import datetime
import hashlib
import hmac
import http.client
import json
import mimetypes
import os
import re
import secrets
import select
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accounts  # noqa: E402
import monitor
import skills  # noqa: E402

ADMIN = accounts.ADMIN   # the first administrator; administrators reach the engine as its tenant administrator (role "tenant")
EXTERNAL_TENANT = "external"   # the engines' tenant of the external API integration (GET /api/admin/usage reads its counters)
RELAY_PREFIXES = ("/v1/",)
# request headers the browser may pass on to the engine (identity headers are set here)
PASS_REQ = ("content-type", "accept", "x-qml-session", "x-qml-encrypt", "x-qml-knowledge",
            "x-qml-chat-id", "x-qml-server-tools", "x-request-id", "range")
PASS_RESP = ("content-type", "content-length", "content-disposition", "x-qml-session",
             "content-range", "accept-ranges", "cache-control")

CFG = {}
LOCK = threading.RLock()


# ---------------------------------------------------------------- store
def user_path(user):
    return os.path.join(CFG["var"], "users", user + ".json")


def load_user(user):
    """in: user id. out: that user's record (prefs, chats, outputs, tasks, agents, runs, notices)."""
    try:
        with open(user_path(user), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    for k, v in (("prefs", {}), ("chats", {}), ("outputs", []), ("tasks", []),
                 ("agents", []), ("runs", []), ("notices", [])):
        d.setdefault(k, v)
    return d


def save_user(user, d):
    """in: user id, record. out: none (written through a temp file)."""
    p = user_path(user)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(tmp, p)


def usage_path():
    return os.path.join(CFG["var"], "usage.json")


ERROR_KINDS = ("engine_down", "http_4xx", "http_5xx", "cut", "finish_error")
ENGINE_KEYS = ("requests", "tokens_in", "tokens_reused", "tokens_out")   # tenant counters kept per day
ENGINE_USAGE = {"at": 0}   # time of the last sample_engine_usage call


def engine_usage_path():
    return os.path.join(CFG["var"], "engine_usage.json")


def sample_engine_usage():
    """in: none. out: none; adds what each engine's tenant counters (this server's tenant and the external integration's,
    every client of the engine) grew since the last call to today's row of var/engine_usage.json:
    {"days": {day: {engine: {tenant: {ENGINE_KEYS}}}}, "last": {engine: {tenant: {ENGINE_KEYS}}}}. The counters start at 0
    when the engine starts: a value lower than the last one means a restart and the whole new value is added; the first
    sample of an engine adds its whole value (the requests since it started). An engine that does not answer is skipped."""
    try:
        with open(engine_usage_path(), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    days, last = d.setdefault("days", {}), d.setdefault("last", {})
    day = datetime.date.today().isoformat()
    for e in CFG["engines"]:
        for t in dict.fromkeys((CFG["tenant"], EXTERNAL_TENANT)):
            try:
                st, j = engine_json(e, ADMIN, "GET", "/v1/qml/tenants/%s/telemetry" % urllib.parse.quote(t), timeout=5, tenant=t)
            except OSError:
                continue
            if st != 200 or not isinstance(j, dict):
                continue
            now = {k: int(j.get(k) or 0) for k in ENGINE_KEYS}
            was = last.setdefault(e["id"], {}).get(t)
            restarted = was is None or now["requests"] < int(was.get("requests") or 0)
            row = days.setdefault(day, {}).setdefault(e["id"], {}).setdefault(t, dict.fromkeys(ENGINE_KEYS, 0))
            for k in ENGINE_KEYS:
                row[k] += now[k] if restarted else max(0, now[k] - int(was.get(k) or 0))
            last[e["id"]][t] = now
    tmp = engine_usage_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    os.replace(tmp, engine_usage_path())


def usage_row(d, user, day, engine, kind):
    """in: the usage file's object, who, day, engine, feature. out: the counts row there (made when missing)."""
    return d.setdefault(user, {}).setdefault(day, {}).setdefault(engine, {}).setdefault(
        kind, {"requests": 0, "input": 0, "output": 0, "computed": 0, "ms": 0})


def add_error(user, engine, kind, what):
    """in: who, which engine, feature, one of ERROR_KINDS. out: none; counts the failed chat request in var/usage.json
    (row field errors: {kind: count}). Requests the user stopped or left are not errors."""
    day = datetime.date.today().isoformat()
    with LOCK:
        try:
            with open(usage_path(), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        errs = usage_row(d, user, day, engine, kind).setdefault("errors", {})
        errs[what] = int(errs.get(what) or 0) + 1
        tmp = usage_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, usage_path())


def add_usage(user, engine, kind, usage, qml):
    """in: who, which engine, feature (chat / task / agent), the response's usage and qml objects.
    out: none; adds to var/usage.json under user / day / engine / feature."""
    if not usage:
        return
    monitor.record(user, engine, kind, usage, qml)
    day = datetime.date.today().isoformat()
    with LOCK:
        try:
            with open(usage_path(), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        row = usage_row(d, user, day, engine, kind)
        qml = qml or {}
        out = int(usage.get("completion_tokens") or 0)
        row["requests"] += 1
        row["input"] += int(usage.get("prompt_tokens") or 0)
        row["output"] += out
        # tokens the engine computed for this request: the input it did not reuse + the generated tokens. usage in the OpenAI
        # meaning (prompt_tokens = the whole input, prompt_tokens_details.cached_tokens = the reused part); an engine that
        # does not give the details: its prefill count
        det = usage.get("prompt_tokens_details")
        new_in = int(usage.get("prompt_tokens") or 0) - int(det.get("cached_tokens") or 0) if isinstance(det, dict) else int(qml.get("prefill_tokens") or 0)
        row["computed"] += max(0, new_in) + out
        row["ms"] += float(qml.get("ttft_ms") or 0) + float(qml.get("decode_ms") or 0)
        tmp = usage_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, usage_path())


# ---------------------------------------------------------------- engine
def engine_by_id(eid):
    for e in CFG["engines"]:
        if e["id"] == eid:
            return e
    return None


def pick_engine(user, asked, scope="chat"):
    """in: user, engine id asked by the request (may be empty), scope (chat / task / agent).
    out: engine config; the user's default for the scope, else the first engine."""
    e = engine_by_id(asked) if asked else None
    if e:
        return e
    pref = load_user(user)["prefs"].get("engine", {})
    return engine_by_id(pref.get(scope) or pref.get("chat") or "") or CFG["engines"][0]


def secret_of(e):
    p = e.get("secret_file")
    if not p:
        return b""
    with open(os.path.expanduser(p), "rb") as f:
        return f.read().strip()


def ident_headers(e, user, method, uri, agent="", tenant=None):
    """in: engine config, user, request method and target (path + query), agent id, tenant (None: this server's).
    out: identity headers for the engine's auth mode (none / key / gateway)."""
    tenant, role = tenant or CFG["tenant"], "tenant" if user == ADMIN or accounts.is_admin(user) else "user"
    h = {"X-QML-Tenant": tenant, "X-QML-User": user, "X-QML-Role": role}
    if agent:
        h["X-QML-Agent"] = agent
    mode = e.get("auth", "none")
    if mode == "key":
        h["Authorization"] = "Bearer " + secret_of(e).decode()
    elif mode == "gateway":
        t = str(int(time.time()))
        msg = "\n".join([method, uri, tenant, user, agent, role, t]).encode()
        h["X-QML-Agent"] = agent
        h["X-QML-Auth-Time"] = t
        h["X-QML-Signature"] = hmac.new(secret_of(e), msg, hashlib.sha256).hexdigest()
    return h


def engine_conn(e, timeout):
    u = urllib.parse.urlsplit(e["url"])
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)


def engine_json(e, user, method, uri, body=None, agent="", timeout=600, tenant=None):
    """in: engine, user, method, target, JSON body, tenant (None: this server's). out: (status, parsed JSON or None)."""
    h = ident_headers(e, user, method, uri, agent, tenant)
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    c = engine_conn(e, timeout)
    try:
        c.request(method, uri, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        try:
            return r.status, json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            return r.status, None
    finally:
        c.close()


def engine_status(e, user):
    """in: engine, user. out: card for the engine screen (state, model, context, slots, features)."""
    card = {"id": e["id"], "title": e.get("title") or e["id"], "state": "down"}
    try:
        st, p = engine_json(e, user, "GET", "/v1/qml/props", timeout=3)
        if st == 200 and p:
            card.update(state="up", model=p.get("model") or p.get("model_alias") or "",
                        ctx=(p.get("default_generation_settings") or {}).get("n_ctx"),
                        slots=p.get("total_slots"),
                        vision=bool((p.get("modalities") or {}).get("vision")),
                        knowledge=bool(p.get("knowledge")), encryption=bool(p.get("encryption")),
                        ocr=bool(p.get("ocr")), embedding=bool(p.get("embedding")))
            st2, l = engine_json(e, user, "GET", "/v1/qml/load", timeout=3)
            if st2 == 200 and l:
                card["busy"] = (l.get("slots") or {}).get("busy")
                card["queued"] = l.get("queued")
        elif st == 404:
            # a server of a generation model (video, image, music) has no /v1/qml/props: up when it lists its model
            st2, l = engine_json(e, user, "GET", "/v1/models", timeout=3)
            data = (l or {}).get("data") if isinstance(l, dict) else None
            if st2 == 200 and data:
                card.update(state="up", model=data[0].get("id") or "")
            else:
                card["error"] = "HTTP %d" % st2
        else:
            card["error"] = "HTTP %d" % st
    except OSError as ex:
        card["error"] = str(ex)
    return card


def ask_engine(user, e, kind, prompt, tools, agent="", knowledge=None, files=None, chat_id=""):
    """One non-stream chat request for a schedule or an agent run.
    in: user, engine, feature kind, text, server tool names, agent id, collections, attachment ids.
    out: {ok, text, session_id, steps, outputs, error}."""
    content = prompt
    if files:
        content = [{"type": "text", "text": prompt}] + [
            {"type": "file", "file": {"file_id": f}} for f in files]
    msgs = [{"role": "user", "content": content}]
    # the skills on for the user (names and descriptions) as a system message; none on: the request as before
    sys_text, _ = skills.system_text(user, load_user(user)["prefs"].get("skills_off", []))
    if sys_text:
        msgs.insert(0, {"role": "system", "content": sys_text})
    body = {"messages": msgs, "stream": False,
            "priority": "background", "server_tools": tools or [],
            "chat_id": chat_id or (kind + "-" + secrets.token_hex(6)),
            "chat_template_kwargs": {"enable_thinking": False}}
    if knowledge:
        body["knowledge"] = knowledge
    try:
        st, r = engine_json(e, user, "POST", "/v1/chat/completions", body, agent=agent)
    except OSError as ex:
        return {"ok": False, "error": "엔진에 연결하지 못했습니다: %s" % ex}
    if st != 200 or not r:
        msg = ((r or {}).get("error") or {}).get("message") if isinstance(r, dict) else ""
        return {"ok": False, "error": "HTTP %d %s" % (st, msg or "")}
    q = r.get("qml") or {}
    add_usage(user, e["id"], kind, r.get("usage"), q)
    msg = (r.get("choices") or [{}])[0].get("message") or {}
    return {"ok": True, "text": msg.get("content") or "", "session_id": str(q.get("session_id") or ""),
            "steps": q.get("tool_runs") or [], "outputs": q.get("outputs") or [],
            "gate": q.get("tool_gate") or []}


# ---------------------------------------------------------------- schedules
def next_time(task, now=None):
    """in: schedule {repeat: once|daily|weekdays|weekly, time: HH:MM, weekday: 0..6}.
    out: unix seconds of the next run after now (0 = no further run)."""
    now = now or datetime.datetime.now()
    hh, mm = [int(x) for x in (task.get("time") or "09:00").split(":")[:2]]
    t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    rep = task.get("repeat", "daily")
    for _ in range(9):
        ok = t > now
        if ok and rep == "weekdays":
            ok = t.weekday() < 5
        if ok and rep == "weekly":
            ok = t.weekday() == int(task.get("weekday", 0))
        if ok:
            return int(t.timestamp())
        t += datetime.timedelta(days=1)
    return 0


def add_notice(d, source, title, text, run_id=""):
    d["notices"].insert(0, {"id": secrets.token_hex(6), "at": int(time.time()), "source": source,
                            "title": title, "text": text[:4000], "run": run_id, "read": False})
    del d["notices"][200:]


def run_task(user, tid):
    """in: user, schedule id. out: the run record (also stored with a notice)."""
    with LOCK:
        d = load_user(user)
        task = next((t for t in d["tasks"] if t["id"] == tid), None)
    if not task:
        return None
    e = pick_engine(user, task.get("engine"), "task")
    res = ask_engine(user, e, "task", task["prompt"], task.get("tools"))
    run = {"id": secrets.token_hex(6), "at": int(time.time()), "kind": "task", "of": tid,
           "title": task["title"], "engine": e["id"], **res}
    with LOCK:
        d = load_user(user)
        for t in d["tasks"]:
            if t["id"] == tid:
                t["last"] = {"at": run["at"], "ok": res["ok"], "session_id": res.get("session_id", ""),
                             "error": res.get("error", "")}
                t["next_at"] = next_time(t) if t.get("repeat") != "once" else 0
                if t.get("repeat") == "once":
                    t["on"] = False
        d["runs"].insert(0, run)
        del d["runs"][100:]
        add_notice(d, "예약 작업", task["title"], res.get("text") or res.get("error", ""), run["id"])
        save_user(user, d)
    return run


ERROR_REPORT = {"pos": None}   # read position in the error_check.py result file (None: start at its end)


# English of the error messages, for requests of the web UI in English (header X-QML-UI-Lang: en); other requests
# keep the Korean text
TEXT_EN = {
    "SKILL.md는 --- 줄로 시작하는 frontmatter가 있어야 합니다": "SKILL.md must start with a frontmatter that begins with a --- line",
    "SKILL.md frontmatter의 끝 --- 줄이 없습니다": "The frontmatter of SKILL.md has no closing --- line",
    "name은 1~64자의 영문 소문자, 숫자, -이고 -로 시작하거나 끝나지 않으며 --가 없어야 합니다":
        "name is 1 to 64 lowercase letters, digits and -, without a leading or trailing - and without --",
    "폴더 이름과 name이 같아야 합니다": "The folder name and name must be the same",
    "description은 1~1024자여야 합니다": "description must be 1 to 1024 characters",
    "compatibility는 500자 이내여야 합니다": "compatibility must be 500 characters or fewer",
    "metadata는 문자열 key: value 목록이어야 합니다": "metadata must be a list of key: value strings",
    ".zip 내용을 읽지 못했습니다": "The .zip could not be read",
    ".zip은 5 MB 이내여야 합니다": "The .zip must be 5 MB or smaller",
    ".zip 형식이 아닙니다": "The file is not a .zip",
    "파일은 100개 이내여야 합니다": "A skill has 100 files at most",
    "풀었을 때 20 MB 이내여야 합니다": "A skill is 20 MB at most when unpacked",
    "SKILL.md가 스킬 폴더 맨 위에 있어야 합니다": "SKILL.md must be at the top of the skill folder",
    "scope는 tenant 또는 user입니다": "scope is tenant or user",
    "tenant 스킬은 관리자만 등록합니다": "Only administrators register tenant skills",
    "이 서버에서는 관리자만 스킬을 등록합니다": "On this server only administrators register skills",
    "SKILL.md는 256 KB 이내여야 합니다": "SKILL.md must be 256 KB or smaller",
    "SKILL.md는 UTF-8이어야 합니다": "SKILL.md must be UTF-8",
    "이 스킬을 바꿀 권한이 없습니다": "You may not change this skill",
    "state는 active 또는 disabled입니다": "state is active or disabled",
    ".zip 파일이나 SKILL.md 본문이 필요합니다": "A .zip file or the text of a SKILL.md is needed",
    "없는 스킬입니다": "No such skill",
    "지원하지 않는 방식입니다": "Method not supported",
    "비밀번호는 8자 이상이어야 합니다": "The password needs 8 characters or more",
    "가입을 받지 않는 서버입니다. 관리자에게 계정을 요청하십시오": "This server takes no sign-ups. Ask an administrator for an account",
    "아이디는 영문 소문자, 숫자, _ . - 로 3~32자이고 소문자나 숫자로 시작합니다 (admin 제외)":
        "A user id is 3 to 32 lowercase letters, digits, _ . - and starts with a lowercase letter or digit (not admin)",
    "이미 있는 아이디입니다": "This user id is taken",
    "아이디나 비밀번호가 맞지 않습니다": "Wrong user id or password",
    "관리자 승인을 기다리는 계정입니다": "This account is waiting for an administrator's approval",
    "사용이 정지된 계정입니다": "This account is suspended",
    "지금 비밀번호가 맞지 않습니다": "The current password is wrong",
    "없는 계정입니다": "No such account",
    "state는 active 또는 disabled입니다": "state is active or disabled",
    "role은 admin 또는 user입니다": "role is admin or user",
    "자기 계정은 정지하거나 일반 사용자로 바꿀 수 없습니다": "You cannot suspend your own account or make it a plain user",
    "자기 계정은 지울 수 없습니다": "You cannot delete your own account",
    "지원하지 않는 요청입니다": "Unsupported request",
    "없는 경로입니다": "No such path",
    "로그인이 필요합니다": "Login needed",
    "PDF 파일이 아니거나 64 MB를 넘습니다": "Not a PDF file, or over 64 MB",
    "API key는 /v1 경로에만 씁니다": "API keys are used only on /v1 paths",
    "없는 key입니다": "No such key",
    "관리자만 할 수 있습니다": "Only administrators can do this",
    "관리자만 볼 수 있습니다": "Only administrators can see this",
    "없는 항목입니다": "No such item",
}
TEXT_EN_RE = [
    (re.compile(r"^로그인 실패가 많아 (\d+)분 뒤에 다시 시도하십시오$"), r"Too many failed logins; try again in \1 min"),
    (re.compile(r"^엔진 (\S+)에 연결하지 못했습니다: (.*)$", re.S), r"Could not reach engine \1: \2"),
    (re.compile(r"^PDF 쪽을 그림으로 바꾸지 못했습니다: (.*)$", re.S), r"Could not turn the PDF pages into images: \1"),
]


def text_en(text):
    """in: a Korean message of this server. out: its English text (the same text when none is known)"""
    if text in TEXT_EN:
        return TEXT_EN[text]
    for rx, rep in TEXT_EN_RE:
        if rx.match(text):
            return rx.sub(rep, text)
    return text


def error_notices():
    """in: none. out: notices to the admin for the new error_check.py records (config error_report_file): "오류 점검" for a
    record with error lines or an address that did not answer for no known reason (a planned stop or restart of its engine
    at that time added for context); "재시작 기록" (not an error) for a record whose only findings are engine starts and
    stops and what they explain (a tunnel's refused connections, an address down while its engine was stopped); an engine that
    stays stopped gives no further notice (its records keep what they explain). The file is
    read from where the last call stopped; records written before this server started are not turned into notices."""
    path = CFG.get("error_report_file")
    if not path:
        return
    path = os.path.expanduser(path)
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if ERROR_REPORT["pos"] is None or size < ERROR_REPORT["pos"]:
        ERROR_REPORT["pos"] = size if ERROR_REPORT["pos"] is None else 0
    if size == ERROR_REPORT["pos"]:
        return
    with open(path, "rb") as f:
        f.seek(ERROR_REPORT["pos"])
        data = f.read()
    end = data.rfind(b"\n") + 1   # a record still being written waits for the next call
    ERROR_REPORT["pos"] += end
    for raw in data[:end].splitlines():
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        hx = r.get("health_explained") or {}
        bad = {k: v for k, v in (r.get("health") or {}).items() if v != 200 and k not in hx}
        errors, events, expl = r.get("errors") or {}, r.get("events") or {}, r.get("explained") or {}
        # what planned stops and restarts explain (shown under the errors, or as a notice of their own)
        context = ["[%s] %s" % (n, " / ".join(ev)) for n, ev in events.items()]
        context += ["[%s] %d줄: %s" % (n, e.get("count", 0), e.get("why", "")) for n, e in expl.items()]
        context += ["%s 응답 없음: %s" % (n, why) for n, why in hx.items()]
        if errors or bad:
            parts = ["%s 응답 없음 (%s, 엔진 중지 기록 없음)" % (k, v) for k, v in bad.items()]
            for name, e in errors.items():
                parts.append("[%s] 오류 %d줄\n%s" % (name, e.get("count", 0), "\n".join(e.get("lines", [])[-5:])))
            if context:
                parts.append("참고 (오류 아님: 같은 시간의 엔진 중지 · 재시작)\n" + "\n".join(context))
            title = "오류 %d건%s" % (sum(e.get("count", 0) for e in errors.values()), ", 응답 없음 %d곳" % len(bad) if bad else "")
            source = "오류 점검"
        elif events:
            what = []
            for n, ev in events.items():
                started, stopped = any(x.startswith("시작") for x in ev), any(x.startswith("정상 중지") for x in ev)
                what.append("%s %s" % (n, "재시작" if started and stopped else "시작" if started else "중지" if stopped else "운영 메모"))
            parts, title, source = context, "%s (오류 아님)" % ", ".join(what), "재시작 기록"
        else:
            continue
        with LOCK:
            d = load_user(ADMIN)
            add_notice(d, source, title, "\n\n".join(parts))
            save_user(ADMIN, d)


DEFAULT_TOOLS = ("weather", "news")   # the RSS tool servers of tools/mcp (no API key): allowed where the tenant has no policy
DEFAULT_ALLOW = ("client", "qml")       # also allowed, not on by default: tools a request brings (run by the client) and the
                                        # engine's own tools (read an attached file, search the user's earlier chats)
POLICY_DONE = set()                     # engines whose tool policy was checked


def default_tool_policy():
    """in: none. out: none; for each engine not checked yet: when this server's tenant has no stored tool policy, puts one
    that allows the RSS tools (weather, news), the tools a request brings and the engine's own tools, and offers the RSS
    tools to requests that name no tools. The engine must take this
    server's administrator identity (auth gateway, or --trust-identity-headers in development); a stored policy is
    never changed. An engine that does not answer is tried again on the next scheduler round"""
    for e in CFG["engines"]:
        if e["id"] in POLICY_DONE:
            continue
        uri = "/v1/qml/tenants/%s/tools" % urllib.parse.quote(CFG["tenant"], safe="")
        try:
            st, j = engine_json(e, ADMIN, "GET", uri, timeout=10)
        except OSError:
            continue
        POLICY_DONE.add(e["id"])
        if st != 200 or not isinstance(j, dict) or j.get("stored") is not False:
            if st != 200:
                print("tool policy of %s: GET %d (left as it is)" % (e["id"], st), flush=True)
            continue
        tools = tuple(CFG.get("tools", DEFAULT_TOOLS))
        pol = {"rules": [{"effect": "allow", "provider": p} for p in tools + DEFAULT_ALLOW], "server_tools": list(tools)}
        try:
            st, _ = engine_json(e, ADMIN, "PUT", uri, pol, timeout=10)
        except OSError:
            st = 0
        print("tool policy of %s: none stored, default (%s) put: %d" % (e["id"], ", ".join(tools), st), flush=True)


def scheduler():
    """Runs due schedules (checked every 20 s) and turns new error check records into notices."""
    while True:
        time.sleep(20)
        try:
            error_notices()
        except Exception as ex:  # keep the loop alive; the error is in the log
            print("error_notices:", ex, flush=True)
        try:
            default_tool_policy()
        except Exception as ex:
            print("default_tool_policy:", ex, flush=True)
        if time.time() - ENGINE_USAGE["at"] >= 60:
            ENGINE_USAGE["at"] = time.time()
            try:
                sample_engine_usage()
            except Exception as ex:
                print("sample_engine_usage:", ex, flush=True)
        now = int(time.time())
        for user in accounts.active_users():
            try:
                d = load_user(user)
                for t in d["tasks"]:
                    if t.get("on") and t.get("next_at") and t["next_at"] <= now:
                        run_task(user, t["id"])
            except Exception as ex:  # keep the loop alive; the error is in the log
                print("scheduler:", user, ex, flush=True)


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "qml-chat"

    def log_message(self, fmt, *args):
        if CFG.get("verbose"):
            super().log_message(fmt, *args)

    # -- helpers
    def send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def err(self, status, code, message):
        if self.headers.get("X-QML-UI-Lang") == "en":
            message = text_en(message)
        self.send_json({"error": {"code": code, "message": message}}, status)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def body_json(self):
        try:
            return json.loads(self.body().decode() or "{}")
        except ValueError:
            return {}

    def user(self):
        """in: none. out: the caller's account id: a browser login token, or (OpenAI clients) a qck_ key; None"""
        a = self.headers.get("Authorization", "")
        if not a.startswith("Bearer "):
            return None
        return accounts.token_user(a[7:]) or accounts.key_user(a[7:])

    # -- routing
    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_PUT(self):
        self.route("PUT")

    def do_PATCH(self):
        self.route("PATCH")

    def do_DELETE(self):
        self.route("DELETE")

    def route(self, method):
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path.startswith(RELAY_PREFIXES):
                return self.relay(method)
            if path.startswith("/api/"):
                return self.api(method, path)
            if method == "GET":
                return self.static(path)
            self.err(405, "method", "지원하지 않는 요청입니다")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def static(self, path):
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        full = os.path.normpath(os.path.join(WEB, rel))
        if not full.startswith(WEB + os.sep) or not os.path.isfile(full):
            return self.err(404, "not_found", "없는 경로입니다")
        with open(full, "rb") as f:
            raw = f.read()
        if rel == "index.html" and CFG.get("lang") == "ko":      # the screen language until the user picks one
            raw = raw.replace(b'<html lang="en">', b'<html lang="ko">', 1)
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)

    # -- relay to the engine
    def relay(self, method):
        user = self.user()
        if not user:
            return self.err(401, "login", "로그인이 필요합니다")
        e = pick_engine(user, self.headers.get("X-QML-Engine", ""))
        kind = self.headers.get("X-QML-UI-Kind", "chat")
        h = {k: v for k, v in self.headers.items() if k.lower() in PASS_REQ}
        h.update(ident_headers(e, user, method, self.path, self.headers.get("X-QML-Agent", "")))
        data = self.body()
        if data:
            h["Content-Length"] = str(len(data))
        c = engine_conn(e, 900)
        done, left = threading.Event(), threading.Event()
        is_chat = method == "POST" and self.path.startswith("/v1/chat/completions")
        rid = next((v for k, v in h.items() if k.lower() == "x-request-id"), "")
        if is_chat and not rid:
            rid = h["X-Request-Id"] = "ui-" + secrets.token_hex(8)
        self.fin_error = False
        self.usage_qml = self.usage_sum = None
        t_start = time.time()

        def watch():
            """in: none. out: none; marks that the browser's connection ended first. The request goes on: the relay
            reads the engine's stream to its end without passing it on, so the engine finishes the turn (tool runs, made
            files) and keeps it in the session, where the chat shows it when loaded again. The stop button still ends
            the request by the engine's abort API, and a request that runs detached_limit_s after the browser left is
            stopped the same way (0 = no limit)"""
            limit = float(CFG.get("detached_limit_s", 1800))
            t_left = 0.0
            while not done.wait(1.0):
                if not left.is_set():
                    try:
                        if select.select([self.connection], [], [], 0)[0] and self.connection.recv(1, socket.MSG_PEEK) == b"":
                            left.set()
                    except OSError:
                        left.set()
                if not left.is_set():
                    continue
                if not t_left:
                    t_left = time.time()
                if limit > 0 and time.time() - t_left >= limit:
                    try:
                        engine_json(e, user, "POST", "/v1/qml/requests/%s/abort" % urllib.parse.quote(rid, safe=""),
                                    agent=self.headers.get("X-QML-Agent", ""), timeout=20)
                    except Exception:
                        pass
                    return

        try:
            c.request(method, self.path, body=data or None, headers=h)
            if is_chat:
                threading.Thread(target=watch, daemon=True).start()
            r = c.getresponse()
        except OSError as ex:
            done.set()
            c.close()
            if is_chat:
                add_error(user, e["id"], kind, "engine_down")
            if left.is_set():
                self.close_connection = True
                return None
            return self.err(503, "engine_down", "엔진 %s에 연결하지 못했습니다: %s" % (e["id"], ex))
        if is_chat and r.status >= 400:
            add_error(user, e["id"], kind, "http_5xx" if r.status >= 500 else "http_4xx")
        try:
            self.send_response(r.status)
            has_len = False
            for k, v in r.getheaders():
                if k.lower() in PASS_RESP:
                    self.send_header(k, v)
                    has_len = has_len or k.lower() == "content-length"
            self.send_header("X-QML-Engine", e["id"])
            if not has_len:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            tail = b""
            while True:
                try:
                    chunk = r.read1(65536)
                except (OSError, http.client.HTTPException) as ex:
                    # the engine's side ended the answer before its end (engine stopped or restarted): the browser
                    # gets the cut stream as before; counted once, one log line instead of a traceback
                    if is_chat:
                        add_error(user, e["id"], kind, "cut")
                        print("relay: answer cut by engine %s: %r" % (e["id"], ex), flush=True)
                    self.close_connection = True
                    break
                if not chunk:
                    break
                if not left.is_set():
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except OSError:
                        left.set()
                if is_chat and r.status == 200:
                    tail = self.scan_usage(tail + chunk, user, e["id"], kind)
            if is_chat and r.status == 200 and tail:
                self.scan_usage(tail + b"\n", user, e["id"], kind)
            if is_chat and self.fin_error:
                add_error(user, e["id"], kind, "finish_error")
            if is_chat and r.status == 200:
                try:
                    self.keep_answer(user, e, t_start)
                except Exception as ex:                      # the answer itself is not touched
                    print("relay: times of an answer not kept: %r" % ex, flush=True)
            if left.is_set():
                self.close_connection = True
        except OSError:
            if not left.is_set():
                raise
            self.close_connection = True
        finally:
            done.set()
            c.close()

    def keep_answer(self, user, e, t_start):
        """in: user, engine, time the request came. out: none; when and how fast the finished answer was made is kept in the
        user's record of the chat, under the engine's id of the answer's message (the engine's messages carry no times):
        answers = {message id: {at (s), sec (whole request), ttft_ms, decode_ms, output (tokens)}}"""
        q, u = self.usage_qml or {}, self.usage_sum or {}
        sid = str(q.get("session_id") or "")
        if not sid or q.get("ttft_ms") is None:
            return                                           # stopped before its end
        now = time.time()
        st, j = engine_json(e, user, "GET", "/v1/qml/sessions/%s/messages?limit=1&max_chars=1" % urllib.parse.quote(sid, safe=""),
                            agent=self.headers.get("X-QML-Agent", ""), timeout=10)
        last = (j.get("messages") or [{}])[-1] if st == 200 and isinstance(j, dict) else {}
        if last.get("role") != "assistant" or not last.get("id"):
            return
        with LOCK:
            d = load_user(user)
            kept = d["chats"].setdefault("%s:%s" % (e["id"], sid), {}).setdefault("answers", {})
            kept.pop(last["id"], None)
            kept[last["id"]] = {"at": int(now), "sec": round(now - t_start, 1), "ttft_ms": round(float(q["ttft_ms"])),
                                "decode_ms": round(float(q.get("decode_ms") or 0)), "output": int(u.get("completion_tokens") or 0)}
            for k in list(kept)[:-1000]:
                del kept[k]
            save_user(user, d)

    def scan_usage(self, buf, user, eid, kind):
        """in: bytes of a chat response seen so far (stream lines or one JSON body).
        out: the unfinished rest; complete lines that carry usage are added to the usage file."""
        *lines, rest = buf.split(b"\n")
        for ln in lines:
            ln = ln.strip()
            if ln.startswith(b"data:"):
                ln = ln[5:].strip()
            if not ln.startswith(b"{") or (b'"usage"' not in ln and b'"qml"' not in ln):
                continue
            try:
                o = json.loads(ln.decode("utf-8", "replace"))
            except ValueError:
                continue
            # the engine sends the usage once: on the chunk without choices (stream_options.include_usage) or on the
            # last choice chunk; the qml object (times) rides on the last choice chunk, before the usage chunk
            # finish_reason "error" at HTTP 200 (engine failure mid-answer, stalled decode): counted once per request
            if any(isinstance(c, dict) and c.get("finish_reason") == "error" for c in o.get("choices") or []):
                self.fin_error = True
            if o.get("qml") and not o.get("usage"):
                self.usage_qml = o["qml"]
            if o.get("usage"):
                self.usage_sum = o["usage"]
                self.usage_qml = o.get("qml") or self.usage_qml
                add_usage(user, eid, kind, o["usage"], o.get("qml") or getattr(self, "usage_qml", None))
        return rest

    def pdf_pages(self, max_pages):
        """POST /api/pdf-pages?max=N, body = a PDF: its first pages as JPEG pictures, for the chat option that lets a model
        with image input read a document's pages as they look (tables, figures) instead of their extracted text.
        in: max_pages (1..16). out: {"pages": [data URL, ...], "total": pages of the document}"""
        data = self.body()
        if not data.startswith(b"%PDF") or len(data) > (64 << 20):
            return self.err(400, "pdf", "PDF 파일이 아니거나 64 MB를 넘습니다")
        n = max(1, min(16, max_pages))
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.pdf")
            with open(src, "wb") as f:
                f.write(data)
            total = 0
            try:
                r = subprocess.run(["pdfinfo", src], capture_output=True, timeout=30)
                for line in r.stdout.decode("utf-8", "replace").splitlines():
                    if line.startswith("Pages:"):
                        total = int(line.split()[1])
                subprocess.run(["pdftoppm", "-r", "110", "-jpeg", "-f", "1", "-l", str(n), src, os.path.join(d, "p")],
                               capture_output=True, timeout=120, check=True)
            except (OSError, subprocess.SubprocessError, ValueError) as ex:
                return self.err(500, "pdf", "PDF 쪽을 그림으로 바꾸지 못했습니다: %s" % type(ex).__name__)
            pages = []
            for name in sorted(os.listdir(d)):
                if name.startswith("p") and name.endswith(".jpg"):
                    with open(os.path.join(d, name), "rb") as f:
                        pages.append("data:image/jpeg;base64," + base64.b64encode(f.read()).decode())
        return self.send_json({"pages": pages, "total": total or len(pages)})

    # -- this server's own API
    def api(self, method, path):
        seg = [s for s in path.split("/") if s][1:]
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))
        if seg == ["config"] and method == "GET":
            return self.send_json({"signup": CFG["signup"]})
        if seg == ["signup"] and method == "POST":
            b = self.body_json()
            u, why = accounts.signup(b.get("user"), b.get("password"), CFG["signup"])
            if not u:
                return self.err(403 if CFG["signup"] == "off" else 400, "signup", why)
            return self.send_json({"user": u["user_id"], "state": u["state"]}, 201)
        if seg == ["login"] and method == "POST":
            b = self.body_json()
            tok, u, why = accounts.login(b.get("user"), b.get("password"))
            if not tok:
                return self.err(401, "login", why)
            return self.send_json({"token": tok, "user": u["user_id"], "role": u["role"]})
        user = self.user()
        if not user:
            return self.err(401, "login", "로그인이 필요합니다")
        a = self.headers.get("Authorization", "")[7:]
        if a.startswith(accounts.KEY_PREFIX):
            return self.err(403, "key", "API key는 /v1 경로에만 씁니다")
        if seg == ["logout"] and method == "POST":
            accounts.logout(a)
            return self.send_json({})
        if seg == ["me"]:
            return self.send_json({"user": user, "tenant": CFG["tenant"], "admin": accounts.is_admin(user),
                                   "prefs": load_user(user)["prefs"]})
        if seg == ["password"] and method == "POST":
            b = self.body_json()
            why = accounts.change_password(user, b.get("old"), b.get("new"))
            return self.err(400, "password", why) if why else self.send_json({})
        if seg == ["keys"] and method == "GET":
            return self.send_json({"keys": accounts.list_keys(user)})
        if seg == ["keys"] and method == "POST":
            key, row = accounts.create_key(user, self.body_json().get("name", ""))
            row["key"] = key
            return self.send_json(row, 201)
        if seg[:1] == ["keys"] and len(seg) == 2 and method == "DELETE":
            return self.send_json({}) if accounts.revoke_key(user, seg[1]) else self.err(404, "not_found", "없는 key입니다")
        if seg[:2] == ["admin", "users"]:
            if not accounts.is_admin(user):
                return self.err(403, "admin", "관리자만 할 수 있습니다")
            if len(seg) == 2 and method == "GET":
                return self.send_json({"users": accounts.list_users(), "signup": CFG["signup"]})
            if len(seg) == 3 and method == "PATCH":
                why = accounts.admin_update(user, seg[2], self.body_json())
                return self.err(400, "user", why) if why else self.send_json({})
            if len(seg) == 3 and method == "DELETE":
                why = accounts.delete_user(user, seg[2])
                if not why:
                    skills.delete_owner(seg[2])
                return self.err(400, "user", why) if why else self.send_json({})
        if seg == ["prefs"] and method == "PUT":
            b = self.body_json()
            with LOCK:
                d = load_user(user)
                d["prefs"].update(b)
                save_user(user, d)
            return self.send_json(d["prefs"])
        if seg == ["monitor"] and method == "GET":
            # the engines' cards, this machine's samples and the requests relayed here (an administrator: every user's)
            d = monitor.snapshot(user, accounts.is_admin(user))
            d["engines"] = [engine_status(e, user) for e in CFG["engines"]]
            return self.send_json(d)
        if seg == ["engines"]:
            return self.send_json({"engines": [engine_status(e, user) for e in CFG["engines"]],
                                   "default": load_user(user)["prefs"].get("engine", {})})
        if seg == ["sessions"]:
            return self.sessions(user)
        if seg[:1] == ["chats"] and len(seg) == 2 and method == "PUT":
            # remember which engine and chat id a session belongs to (not in the engine's list)
            with LOCK:
                d = load_user(user)
                # the key is "<engine>:<session>"; the path segment arrives percent-encoded
                key, rec = urllib.parse.unquote(seg[1]), self.body_json()
                if "answers" in d["chats"].get(key, {}):
                    rec.setdefault("answers", d["chats"][key]["answers"])    # a short answer may end before this call
                d["chats"][key] = rec
                save_user(user, d)
            return self.send_json({})
        if seg[:1] == ["chats"] and len(seg) == 2 and method == "GET":
            # this server's record of one chat of the caller: chat_id, skills, answers (keep_answer)
            return self.send_json(load_user(user)["chats"].get(urllib.parse.unquote(seg[1])) or {})
        if seg == ["outputs"]:
            with LOCK:
                d = load_user(user)
                if method == "POST":
                    for i in self.body_json().get("ids", []):
                        if i not in d["outputs"]:
                            d["outputs"].append(i)
                    save_user(user, d)
            return self.send_json({"ids": d["outputs"]})
        if seg == ["pdf-pages"] and method == "POST":
            return self.pdf_pages(int(q.get("max", 8)))
        if seg == ["usage"]:
            return self.usage(user, int(q.get("days", 7)))
        if seg == ["admin", "usage"]:
            return self.admin_usage(user, int(q.get("days", 7)))
        if seg[:1] == ["tasks"]:
            return self.items(method, seg, user, "tasks")
        if seg == ["runs"]:
            d = load_user(user)
            runs = [r for r in d["runs"] if not q.get("of") or r.get("of") == q["of"]]
            return self.send_json({"runs": runs[:int(q.get("limit", 20))]})
        if seg[:1] == ["skills"]:
            return self.skills_api(user, method, seg[1:])
        if seg[:1] == ["notices"]:
            with LOCK:
                d = load_user(user)
                if method == "POST" and seg[1:] == ["read"]:
                    for n in d["notices"]:
                        n["read"] = True
                    save_user(user, d)
            return self.send_json({"notices": d["notices"][:50],
                                   "unread": sum(1 for n in d["notices"] if not n["read"])})
        self.err(404, "not_found", "없는 경로입니다")

    def skills_api(self, user, method, rest):
        """/api/skills: GET the skills the caller sees, POST one (a base64 .zip in zip, or SKILL.md text in text; scope
        tenant (administrators) or user). /api/skills/{id}: GET details, PATCH {enabled} (the caller's own on / off, in
        prefs skills_off) or {state} (owner or administrator), DELETE. /api/skills/{id}/export: the .zip."""
        admin = accounts.is_admin(user)
        off = load_user(user)["prefs"].get("skills_off", [])
        if not rest:
            if method == "GET":
                return self.send_json({"skills": skills.listing(user, admin, off), "admin": admin,
                                       "upload": bool(admin or CFG.get("user_skills", True))})
            if method != "POST":
                return self.err(405, "method", "지원하지 않는 방식입니다")
            n = int(self.headers.get("Content-Length") or 0)
            if n > skills.BODY_MAX:
                # read the body away (up to 64 MB) so the client gets the answer instead of a broken connection
                while n > 0 and n <= 64 << 20:
                    k = len(self.rfile.read(min(n, 1 << 20)) or b"")
                    if not k:
                        break
                    n -= k
                self.close_connection = True
                return self.err(413, "skill", ".zip은 5 MB 이내여야 합니다")
            b = self.body_json()
            if isinstance(b.get("zip"), str) and b["zip"]:
                files, folder, why = skills.unpack(b["zip"])
            elif isinstance(b.get("text"), str) and b["text"].strip():
                files, folder, why = {"SKILL.md": b["text"].encode()}, "", ""
            else:
                files, folder, why = {}, "", ".zip 파일이나 SKILL.md 본문이 필요합니다"
            if not why:
                d, why = skills.register(user, admin, b.get("scope", "user"), files, folder, CFG.get("user_skills", True))
            return self.err(400, "skill", why) if why else self.send_json(d)
        row = skills.get(rest[0], user)
        if row and not skills.visible(row, user) and not admin:
            row = None
        if not row:
            return self.err(404, "not_found", "없는 스킬입니다")
        if rest[1:] == ["export"] and method == "GET":
            data = skills.export(row)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="%s.zip"' % row["name"])
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if rest[1:]:
            return self.err(404, "not_found", "없는 경로입니다")
        if method == "GET":
            return self.send_json(skills.detail(row, user, admin, off))
        if method == "PATCH":
            b = self.body_json()
            if "state" in b:
                if not skills.can_edit(row, user, admin):
                    return self.err(403, "skill", "이 스킬을 바꿀 권한이 없습니다")
                why = skills.set_state(row, b["state"])
                if why:
                    return self.err(400, "skill", why)
            if "enabled" in b:
                with LOCK:
                    d = load_user(user)
                    off = [x for x in d["prefs"].get("skills_off", []) if x != row["skill_id"]]
                    if not b["enabled"]:
                        off.append(row["skill_id"])
                    d["prefs"]["skills_off"] = off
                    save_user(user, d)
            return self.send_json(skills.public(skills.get(row["skill_id"], user) or row, user, admin, off))
        if method == "DELETE":
            if not skills.can_edit(row, user, admin):
                return self.err(403, "skill", "이 스킬을 바꿀 권한이 없습니다")
            skills.delete(row)
            return self.send_json({})
        return self.err(405, "method", "지원하지 않는 방식입니다")

    def sessions(self, user):
        """Chat list of every engine that answers, newest first, with this server's chat id map."""
        d = load_user(user)
        out = []
        for e in CFG["engines"]:
            try:
                st, r = engine_json(e, user, "GET", "/v1/qml/sessions?limit=60", timeout=4)
            except OSError:
                continue
            if st != 200 or not r:
                continue
            for s in r.get("sessions", []):
                s["engine"] = e["id"]
                # records written earlier have the percent-encoded key
                key = e["id"] + ":" + str(s.get("id"))
                rec = d["chats"].get(key) or d["chats"].get(urllib.parse.quote(key, safe="")) or {}
                s["chat_id"] = rec.get("chat_id", "")
                s["skills"] = rec.get("skills", [])   # [[skill id, version]] the chat started with
                out.append(s)
        out.sort(key=lambda s: -(s.get("updated") or 0))
        self.send_json({"sessions": out})

    def usage(self, user, days):
        """GET /api/usage?days=N: the user's usage through this server per day, engine and feature; for the admin the whole
        service: every user's plus the external API's requests (feature "external", the engine's external tenant counters
        kept per day in var/engine_usage.json: input = new + reused tokens, computed = new input + output tokens)."""
        try:
            with open(usage_path(), encoding="utf-8") as f:
                every = json.load(f)
        except (OSError, ValueError):
            every = {}
        if not accounts.is_admin(user):
            mine = every.get(user, {})
        else:
            mine = {}
            for byday in every.values():
                for day, per_engine in byday.items():
                    for eng, kinds in per_engine.items():
                        for kind, c in kinds.items():
                            r = mine.setdefault(day, {}).setdefault(eng, {}).setdefault(
                                kind, {"requests": 0, "input": 0, "output": 0, "computed": 0, "ms": 0})
                            for k in ("requests", "input", "output", "computed", "ms"):
                                r[k] += int(c.get(k) or 0)
                            for k, n in (c.get("errors") or {}).items():
                                r.setdefault("errors", {})[k] = r.get("errors", {}).get(k, 0) + int(n or 0)
            try:
                with open(engine_usage_path(), encoding="utf-8") as f:
                    per_day = json.load(f).get("days") or {}
            except (OSError, ValueError):
                per_day = {}
            for day, per_engine in per_day.items():
                for eng, tenants in per_engine.items():
                    x = tenants.get(EXTERNAL_TENANT)
                    if x:
                        mine.setdefault(day, {}).setdefault(eng, {})["external"] = {
                            "requests": int(x.get("requests") or 0),
                            "input": int(x.get("tokens_in") or 0) + int(x.get("tokens_reused") or 0),
                            "output": int(x.get("tokens_out") or 0),
                            "computed": int(x.get("tokens_in") or 0) + int(x.get("tokens_out") or 0), "ms": 0}
        today = datetime.date.today()
        rows = []
        for i in range(days - 1, -1, -1):
            day = (today - datetime.timedelta(days=i)).isoformat()
            rows.append({"day": day, "engines": mine.get(day, {})})
        self.send_json({"days": rows, "limit": CFG.get("month_token_limit", 0),
                        "month": {k: v for k, v in mine.items() if k[:7] == today.isoformat()[:7]}})

    def admin_usage(self, user, days):
        """GET /api/admin/usage?days=N (admin only): per engine, the engine's tenant counters since it started (this server's
        tenant and the external integration's: requests and tokens of every client, the web UI's and the API's) and the
        usage this server relayed for every user (the last N days and this month), and the tenant counters kept per day
        (var/engine_usage.json, every client of the engine: this server's and the external API's) over the same periods.
        out: {days, engines: [{id, title, tenants: [{tenant, requests, tokens_in, tokens_out, tokens_reused, ttft_mean_ms}
        or {tenant, error}], web: {days: counts, month: counts}, tenant_days: {days: {tenant: {ENGINE_KEYS}}, month: {tenant:
        {ENGINE_KEYS}}}}]}, counts = {requests, input, output, computed, errors: {ERROR_KINDS: count}}"""
        if not accounts.is_admin(user):
            return self.err(403, "admin", "관리자만 볼 수 있습니다")
        try:
            with open(usage_path(), encoding="utf-8") as f:
                every = json.load(f)
        except (OSError, ValueError):
            every = {}
        try:
            with open(engine_usage_path(), encoding="utf-8") as f:
                per_day = json.load(f).get("days") or {}
        except (OSError, ValueError):
            per_day = {}
        today = datetime.date.today()
        first, month = (today - datetime.timedelta(days=max(1, days) - 1)).isoformat(), today.isoformat()[:7]
        keys = ("requests", "input", "output", "computed")
        engines = []
        for e in CFG["engines"]:
            web = {"days": dict(dict.fromkeys(keys, 0), errors=dict.fromkeys(ERROR_KINDS, 0)),
                   "month": dict(dict.fromkeys(keys, 0), errors=dict.fromkeys(ERROR_KINDS, 0))}
            for byday in every.values():
                for day, per_engine in byday.items():
                    for c in per_engine.get(e["id"], {}).values():
                        for part, inside in (("days", day >= first), ("month", day[:7] == month)):
                            if inside:
                                for k in keys:
                                    web[part][k] += int(c.get(k) or 0)
                                for k, n in (c.get("errors") or {}).items():
                                    if k in web[part]["errors"]:
                                        web[part]["errors"][k] += int(n or 0)
            tenants = []
            for t in dict.fromkeys((CFG["tenant"], EXTERNAL_TENANT)):
                try:
                    st, j = engine_json(e, ADMIN, "GET", "/v1/qml/tenants/%s/telemetry" % urllib.parse.quote(t), timeout=5, tenant=t)
                except OSError as x:
                    st, j = str(x), None
                if st == 200 and isinstance(j, dict):
                    tenants.append({k: j.get(k) for k in ("tenant", "requests", "tokens_in", "tokens_out", "tokens_reused", "ttft_mean_ms")})
                else:
                    tenants.append({"tenant": t, "error": st})
            td = {"days": {}, "month": {}}
            for day, per_engine in per_day.items():
                for t, c in (per_engine.get(e["id"]) or {}).items():
                    for part, inside in (("days", day >= first), ("month", day[:7] == month)):
                        if inside:
                            r = td[part].setdefault(t, dict.fromkeys(ENGINE_KEYS, 0))
                            for k in ENGINE_KEYS:
                                r[k] += int(c.get(k) or 0)
            row = {"id": e["id"], "title": e.get("title") or e["id"], "tenants": tenants, "web": web, "tenant_days": td}
            if e.get("user_cost_file"):   # per-user totals written by user_cost.py from the engine's store
                try:
                    with open(os.path.expanduser(e["user_cost_file"]), encoding="utf-8") as f:
                        uc = json.load(f)
                    row["users"], row["users_at"] = uc.get("users") or [], uc.get("at") or 0
                except (OSError, ValueError) as x:
                    row["users"], row["users_at"], row["users_error"] = [], 0, str(x)
            engines.append(row)
        self.send_json({"days": days, "engines": engines})

    def items(self, method, seg, user, name):
        """CRUD and run for schedules (tasks); they live in the user's record."""
        with LOCK:
            d = load_user(user)
            lst = d[name]
            if len(seg) == 1 and method == "GET":
                return self.send_json({name: lst})
            if len(seg) == 1 and method == "POST":
                it = self.body_json()
                it["id"] = ("t" if name == "tasks" else "a") + secrets.token_hex(5)
                it["created"] = int(time.time())
                if name == "tasks":
                    it.setdefault("on", True)
                    it["next_at"] = next_time(it)
                else:
                    it.setdefault("state", "stopped")
                    it["next_at"] = next_time(it) if it.get("trigger") == "schedule" else 0
                lst.insert(0, it)
                save_user(user, d)
                return self.send_json(it, 201)
            it = next((x for x in lst if x["id"] == seg[1]), None) if len(seg) >= 2 else None
            if not it:
                return self.err(404, "not_found", "없는 항목입니다")
            if len(seg) == 2 and method == "GET":
                return self.send_json(it)
            if len(seg) == 2 and method in ("PUT", "PATCH"):
                it.update({k: v for k, v in self.body_json().items() if k not in ("id", "created")})
                if name == "tasks" or it.get("trigger") == "schedule":
                    it["next_at"] = next_time(it)
                save_user(user, d)
                return self.send_json(it)
            if len(seg) == 2 and method == "DELETE":
                lst.remove(it)
                save_user(user, d)
                return self.send_json({})
        if len(seg) == 3 and seg[2] == "run" and method == "POST":
            b = self.body_json()
            run = run_task(user, seg[1])
            return self.send_json(run or {})
        self.err(404, "not_found", "없는 경로입니다")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--port", type=int)
    ap.add_argument("--host")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--admin-password-file", help="first line = the first administrator's password (first start only)")
    ap.add_argument("--reset-password", metavar="USER", help="set USER's password in the account store and exit")
    ap.add_argument("--password-file", help="with --reset-password: first line = the new password (default: a random one)")
    a = ap.parse_args()
    if a.password_file and not a.reset_password:
        sys.exit("--password-file goes with --reset-password USER")
    with open(a.config, encoding="utf-8") as f:
        CFG.update(json.load(f))
    CFG.setdefault("tenant", "default")
    CFG.setdefault("signup", "approve")
    if CFG["signup"] not in accounts.SIGNUP_MODES:
        sys.exit("config signup: approve, open or off, not %r" % CFG["signup"])
    CFG["var"] = os.path.join(ROOT, CFG.get("var", "var"))
    CFG["verbose"] = a.verbose
    host = a.host or CFG.get("host", "127.0.0.1")
    port = a.port or CFG.get("port", 8120)
    db = CFG.get("db") or os.path.join(CFG["var"], "accounts.db")
    pg = db.startswith("postgresql://") or db.startswith("postgres://")
    if a.reset_password:
        # no server: the account store only; the running server sees the new password at the next login
        if not pg and not os.path.exists(db):
            sys.exit("no account store %s (start the web UI once first)" % db)
        accounts.open_db(db)
        try:
            pw, why = accounts.reset_password(a.reset_password, a.password_file or "")
        except ValueError as ex:
            sys.exit(str(ex))
        if why:
            sys.exit(why)
        if pw:
            print("password of %s reset: temporary password %s (log in and change it under Account)" % (a.reset_password, pw))
        else:
            print("password of %s reset from %s" % (a.reset_password, a.password_file))
        return
    os.makedirs(os.path.join(CFG["var"], "users"), exist_ok=True)
    accounts.open_db(db)
    skills.open_store(CFG["var"])
    if not pg:
        os.chmod(db, 0o600)
    pw_file = a.admin_password_file or CFG.get("admin_password_file") or ""
    try:
        made, pw = accounts.bootstrap_admin(pw_file)
    except ValueError as ex:
        sys.exit("first start stopped: " + str(ex))
    if made and pw:
        print("first start: administrator %s, temporary password %s (log in and change it under Account)" % (ADMIN, pw), flush=True)
    elif made:
        print("first start: administrator %s, password from %s" % (ADMIN, pw_file), flush=True)
    elif pw_file:
        print("administrator exists: %s not read" % pw_file, flush=True)
    try:
        error_notices()   # marks where the error check file ends now: later records become notices
    except Exception as ex:
        print("error_notices:", ex, flush=True)
    threading.Thread(target=scheduler, daemon=True).start()
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print("web UI http://%s:%d engines: %s" % (host, port, ", ".join(
        "%s=%s" % (e["id"], e["url"]) for e in CFG["engines"])), flush=True)
    monitor.start()
    # each engine's own samples of its machine (GET /v1/qml/monitor), asked as the administrator (role tenant)
    monitor.start_engines(CFG["engines"], lambda e: engine_json(e, ADMIN, "GET", "/v1/qml/monitor", timeout=4))
    srv.serve_forever()


if __name__ == "__main__":
    main()
