# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""qml_setup: asks how the engine is to be used, works out the options for this machine and keeps them; qml_setup start runs it.

  qml_setup          the questions, then the start; the answers go to ~/.qml/setup.json
  qml_setup start    the engine (and the web UI) with the kept answers, until Ctrl-C
  qml_setup show     the kept answers and the engine command
"""
import bz2
import hashlib
import json
import locale
import os
import platform
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from . import device, launch, model, plan

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.join(os.path.expanduser("~"), ".qml")
CONF = os.path.join(HOME, "setup.json")
HF = "https://huggingface.co/%s/resolve/main/%s"
EMBED = ("CompendiumLabs/bge-m3-gguf", "bge-m3-f16.gguf", 1.2)
# models offered for download: (repository, first file, GB); shown when they run on this machine
CATALOG = [("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q8_0.gguf", 8.7)]
TOOLS = ["weather", "news", "web", "papers", "document", "slide", "calc", "ocr"]
ENGINE_PORT, UI_PORT = 8080, 8120
NO_ENCODER = (90, 100)                            # GPU generations without NVENC (H100, H200, B200)
# Cisco's OpenH264 binary: address, file name the engine loads, sha256 of the unpacked file
H264 = ("https://ciscobinary.openh264.org/libopenh264-2.6.0-linux64.8.so.bz2", "libopenh264.so.8",
        "2f0cde7c6a6abcf5cae76942894ea42897fa677bce4ed6c91a24dd1b041d5f04")

KO = {
    "Use": "용도", "Personal, on this machine": "개인용 (이 컴퓨터에서만)", "Several people": "여러 사람용 (같은 네트워크에서 접속)",
    "Screen": "사용 화면", "Web UI": "웹 UI", "Command line": "명령줄", "API only": "API만",
    "Keep Chinese characters and Japanese kana out of answers": "답변에 한자·일본어가 섞이는 것 막기",
    "Keep other scripts out of answers (Cyrillic, Arabic, Thai ...)": "답변에 그 밖의 외국 문자가 섞이는 것 막기 (러시아어, 아랍어, 태국어 등)",
    "Automatic: allowed when the question uses them": "자동: 질문에 쓴 경우에만 허용", "Always": "항상 막기", "No": "막지 않음",
    "Model": "모델", "Another file or folder": "다른 파일이나 폴더", "Path of the model": "모델 경로", "download, {0} GB": "내려받기, {0} GB",
    "Memory search of long conversations (RIG)": "긴 대화 기억 검색 (RIG)", "On": "켜기", "Off": "끄기",
    "Tools the model may use (numbers with commas, 0 = none)": "모델이 쓸 도구 (번호를 쉼표로, 0 = 사용 안 함)",
    "weather": "날씨", "news": "뉴스 (RSS)", "web": "웹 검색", "papers": "논문 검색", "document": "문서 만들기 (PDF, Word)",
    "slide": "슬라이드 만들기", "calc": "계산", "ocr": "그림·스캔 문서의 글자 인식",
    "needs {0}": "{0} 필요", "Enter a number from 1 to {0}": "1부터 {0} 사이의 번호를 입력하십시오", "Enter numbers from 0 to {0}": "0부터 {0} 사이의 번호를 입력하십시오",
    "GPU": "GPU", "Host memory available": "쓸 수 있는 메모리",
    "all on the GPU": "모두 GPU에 둠", "split over the GPUs": "여러 GPU에 나눔",
    "experts in host memory, the recent ones on the GPU": "전문가(MoE) 가중치는 메모리에, 최근 쓴 것은 GPU에 둠",
    "experts in host memory and the model file": "전문가(MoE) 가중치를 GPU, 메모리, 디스크에 나눠 둠",
    "Placement": "모델 배치", "This model does not run here: {0}": "이 컴퓨터에서 쓸 수 없는 모델입니다: {0}",
    "No memory is left for RIG on this device: it is off": "이 장치에는 RIG에 쓸 메모리가 남지 않아 끕니다",
    "Files to download": "내려받을 파일", "Go on?": "계속할까요?", "yes": "예", "no": "아니요", "Stopped.": "중단했습니다.",
    "This GPU has no video encoder. Making videos (MP4) needs OpenH264, downloaded from Cisco (0.6 MB).":
        "이 GPU에는 영상 인코더가 없습니다. 동영상(MP4)을 만들려면 Cisco에서 내려받는 OpenH264가 필요합니다 (0.6 MB).",
    "Use OpenH264?": "OpenH264를 사용할까요?", "Start now?": "지금 시작할까요?",
    "Saved": "저장했습니다", "Start with": "시작 명령", "Engine command": "엔진 명령", "No answers kept yet: run qml_setup first": "저장된 설정이 없습니다. 먼저 qml_setup을 실행하십시오",
    "Starting the engine (log: {0})": "엔진을 시작합니다 (기록: {0})", "The engine ended while it started. The end of its log:": "엔진이 시작하다가 종료되었습니다. 기록의 끝부분:",
    "Ready": "준비되었습니다", "Stop with Ctrl-C": "끝내려면 Ctrl-C", "API key file": "API 키 파일", "Downloading {0}": "{0} 내려받는 중",
    "The download failed: {0}": "내려받지 못했습니다: {0}", "The web UI ended": "웹 UI가 종료되었습니다", "The engine ended": "엔진이 종료되었습니다",
    "The engine is running: stop it first (Ctrl-C where it was started)": "엔진이 실행 중입니다. 먼저 종료하십시오 (시작한 창에서 Ctrl-C)",
    "Port {0} is in use: stop that program, or run qml_setup again for another port": "{0}번 포트를 이미 사용 중입니다. 그 프로그램을 끝내거나 qml_setup을 다시 실행해 다른 포트를 고르십시오", "Other programs use {0} of the GPU's memory": "다른 프로그램이 GPU 메모리 {0}를 쓰고 있습니다",
    "Note: on this GPU the memory search takes room the model would use (answers about a third slower). Run qml_setup again to turn it off.":
        "참고: 이 GPU에서는 긴 대화 기억 검색이 모델이 쓸 메모리를 차지해 답변이 약 3분의 1 느려집니다. 끄려면 qml_setup을 다시 실행하십시오.",
    "Note: keeping characters out of answers turns off this model's drafter (answers about a third as fast). Choose No for both to have it.":
        "참고: 문자 차단을 켜면 이 모델의 답변 가속(드래프트 모델)이 꺼져 답변이 약 3분의 1 속도가 됩니다. 빠른 속도가 필요하면 두 항목 모두 '막지 않음'을 고르십시오.",
}
LANG = "en"


def t(text, *args):
    """in: the English text and its values. out: the text in the chosen language"""
    s = KO.get(text, text) if LANG == "ko" else text
    return s.format(*args) if args else s


def ask(title, choices, default=1):
    """in: a question, its choices, the default's number. out: the chosen number, from 1"""
    print("\n%s" % title)
    for i, c in enumerate(choices, 1):
        print("  [%d] %s" % (i, c))
    while True:
        s = input("(%d) > " % default).strip()
        if not s:
            return default
        if s.isdigit() and 1 <= int(s) <= len(choices):
            return int(s)
        print(t("Enter a number from 1 to {0}", len(choices)))


def ask_many(title, choices, default):
    """in: a question, its choices, the default numbers. out: the chosen numbers"""
    print("\n%s" % title)
    for i, c in enumerate(choices, 1):
        print("  [%d] %s" % (i, c))
    while True:
        s = input("(%s) > " % ",".join(map(str, default))).strip()
        if not s:
            return default
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if parts == ["0"]:
            return []
        if parts and all(p.isdigit() and 1 <= int(p) <= len(choices) for p in parts):
            return sorted({int(p) for p in parts})
        print(t("Enter numbers from 0 to {0}", len(choices)))


def tool_needs(name):
    """in: a tool server. out: the Python package it needs that is not here, or None"""
    import importlib.util
    pkg = {"document": "weasyprint", "slide": "weasyprint", "ocr": "rapidocr"}.get(name)
    return pkg if pkg and importlib.util.find_spec(pkg) is None else None


def size(b):
    return "%.1f GB" % (b / 1e9)


def pick_model(gpus, ram, users, rig):
    """in: the machine, the use, RIG wanted. out: (model.read() record or None, engine options, placement, rig, download or None)"""
    dirs = [os.path.join(HOME, "models"), os.path.join(os.getcwd(), "models"), os.getcwd()]
    here = []
    for p in model.find(dirs):
        try:
            m = model.read(p)
            here.append((m, plan.options(m, gpus, ram, users, rig)))
        except (model.ModelError, plan.PlanError, OSError):
            pass
    names = [os.path.basename(m["path"]) + "  " + size(m["total"]) for m, _ in here]
    room = gpus[0]["bytes"] / 1e9
    offer = [c for c in CATALOG if c[2] + 4 < room and not any(m["path"].endswith(c[1]) for m, _ in here)]
    names += ["%s  (%s)" % (c[1], t("download, {0} GB", c[2])) for c in offer] + [t("Another file or folder")]
    while True:
        i = ask(t("Model"), names) - 1
        if i < len(here):
            return (here[i][0],) + tuple(here[i][1]) + (None,)
        if i < len(here) + len(offer):
            return None, None, None, rig, offer[i - len(here)]
        path = os.path.abspath(os.path.expanduser(input(t("Path of the model") + " > ").strip()))
        try:
            m = model.read(path)
            return (m,) + tuple(plan.options(m, gpus, ram, users, rig)) + (None,)
        except (model.ModelError, plan.PlanError, OSError) as ex:
            print(t("This model does not run here: {0}", ex))


def download(repo, name):
    """in: a Hugging Face repository and file. out: the local path; a broken download goes on where it stopped"""
    d = os.path.join(HOME, "models")
    os.makedirs(d, exist_ok=True)
    path, part = os.path.join(d, name), os.path.join(d, name + ".part")
    if os.path.isfile(path):
        return path
    print(t("Downloading {0}", name))
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(HF % (repo, name), headers={"User-Agent": "qml-engine"})
    if have:
        req.add_header("Range", "bytes=%d-" % have)
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
            have = have if r.status == 206 else 0
            total, shown = have + int(r.headers.get("Content-Length") or 0), -1
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
                have += len(b)
                if total and have * 100 // total != shown:
                    shown = have * 100 // total
                    print("\r  %d %%" % shown, end="", flush=True)
        print()
        if total and have != total:
            raise OSError("%d of %d bytes" % (have, total))
    except OSError as ex:
        sys.exit(t("The download failed: {0}", ex))
    os.replace(part, path)
    return path


def openh264(gpus):
    """in: the GPUs. out: none; on a GPU without a video encoder asks for Cisco's OpenH264, which encodes generated videos on
    the CPU: downloaded on yes, removed on no (Cisco's conditions: licenses/third_party/OpenH264-Cisco.txt of this package)"""
    if gpus[0]["sm"] not in NO_ENCODER or platform.machine() != "x86_64":
        return
    path = os.path.join(launch.CODECS, H264[1])
    print("\n" + t("This GPU has no video encoder. Making videos (MP4) needs OpenH264, downloaded from Cisco (0.6 MB)."))
    print("OpenH264 Video Codec provided by Cisco Systems, Inc.  http://www.openh264.org/BINARY_LICENSE.txt")
    if ask(t("Use OpenH264?"), [t("yes"), t("no")]) == 2:
        if os.path.exists(path):
            os.remove(path)
        return
    if os.path.exists(path):
        return
    try:
        with urllib.request.urlopen(urllib.request.Request(H264[0], headers={"User-Agent": "qml-engine"}), timeout=60) as r:
            data = bz2.decompress(r.read())
        if hashlib.sha256(data).hexdigest() != H264[2]:
            raise OSError("sha256")
    except (OSError, ValueError, EOFError) as ex:      # everything but videos works without it
        print(t("The download failed: {0}", ex))
        return
    os.makedirs(launch.CODECS, exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def private_file(path, text):
    """in: a path and its text. out: none; the file only this user reads"""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(text)


def health(port):
    """in: a port of this machine. out: an engine answers there (asked directly: a proxy of the environment is not used)"""
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open("http://127.0.0.1:%d/health" % port, timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def taken(port):
    """in: a port. out: another program listens on it, or it cannot be listened on"""
    with socket.socket() as c:
        c.settimeout(2)
        if c.connect_ex(("127.0.0.1", port)) == 0:
            return True
    with socket.socket() as c:
        c.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            c.bind(("", port))
        except OSError:
            return True
    return False


def free_port(first):
    """in: the port wanted. out: it, or the next one no program uses"""
    for p in range(first, first + 100):
        if not taken(p):
            return p
    sys.exit("qml_setup: no free port from %d on" % first)


def questions():
    """in: none (the terminal). out: none; the answers in CONF and the files the engine and the web UI read"""
    global LANG
    try:
        gpus = device.gpus()
        launch.program("qml_serve")
    except device.DeviceError as ex:
        sys.exit("qml_setup: %s" % ex)
    code = (locale.getlocale()[0] or os.environ.get("LANG") or "").lower()
    LANG = "ko" if ask("언어 / Language", ["한국어", "English"], 1 if code.startswith("ko") else 2) == 1 else "en"
    try:
        with open(CONF, encoding="utf-8") as f:
            old = json.load(f)["port"]
    except (OSError, ValueError, KeyError):
        old = ENGINE_PORT
    if health(old):                          # its memory would count as taken
        sys.exit(t("The engine is running: stop it first (Ctrl-C where it was started)"))
    ram = device.ram_available()
    print("\n%s: %s, %s x %d" % (t("GPU"), gpus[0]["name"], size(gpus[0]["bytes"]), len(gpus)))
    if gpus[0]["free"] < 0.9 * gpus[0]["bytes"]:
        print(t("Other programs use {0} of the GPU's memory", size(gpus[0]["bytes"] - gpus[0]["free"])))
    print("%s: %s" % (t("Host memory available"), size(ram)))
    screen = ["ui", "cli", "api"][ask(t("Screen"), [t("Web UI"), t("Command line"), t("API only")]) - 1]
    users = "one"
    if screen != "cli" and ask(t("Use"), [t("Personal, on this machine"), t("Several people")]) == 2:
        users = "many"
    if screen == "cli":                      # qml_cli has no auto
        words, block = ["on", "off"], [t("Always"), t("No")]
    else:
        words, block = ["auto", "on", "off"], [t("Automatic: allowed when the question uses them"), t("Always"), t("No")]
    china = words[ask(t("Keep Chinese characters and Japanese kana out of answers"), block) - 1]
    other = words[ask(t("Keep other scripts out of answers (Cyrillic, Arabic, Thai ...)"), block) - 1]
    rig = ask(t("Memory search of long conversations (RIG)"), [t("On"), t("Off")]) == 1
    m, args, place, rig_fits, get = pick_model(gpus, ram, users, rig)
    tools = []
    if screen != "cli":
        names = [t(n) + ("  (%s)" % t("needs {0}", "pip install " + tool_needs(n)) if tool_needs(n) else "") for n in TOOLS]
        tools = [TOOLS[i - 1] for i in ask_many(t("Tools the model may use (numbers with commas, 0 = none)"), names, [1, 2])]
        openh264(gpus)
    fetch = [get] if get else []
    embed = None
    if rig and rig_fits:
        near = [os.path.dirname(m["path"])] if m else []
        embed = plan.embed_file(near + [os.path.join(HOME, "models"), os.path.join(os.getcwd(), "models")])
        if not embed:
            fetch.append(EMBED)
    print()
    if fetch:
        print("%s: %s" % (t("Files to download"), ", ".join("%s (%s, %.1f GB)" % (f[1], f[0], f[2]) for f in fetch)))
        if ask(t("Go on?"), [t("yes"), t("no")]) == 2:
            sys.exit(t("Stopped."))
        for f in fetch:
            p = download(f[0], f[1])
            if f is EMBED:
                embed = p
            else:
                m = model.read(p)
                try:
                    args, place, rig_fits = plan.options(m, gpus, ram, users, rig)
                except plan.PlanError as ex:
                    sys.exit(t("This model does not run here: {0}", ex))
    if rig and not rig_fits:
        print(t("No memory is left for RIG on this device: it is off"))
        embed = None
    port, ui_port = free_port(ENGINE_PORT), free_port(UI_PORT)
    os.makedirs(HOME, exist_ok=True)
    store = os.path.join(HOME, "store")
    os.makedirs(store, exist_ok=True)
    cmd = ["--model", m["path"], "--store", store, "--embed-model", embed or "none",
           "--block-char-china", china, "--block-char-other", other] + args
    if screen == "cli":                      # one conversation: the options of the server alone are left out
        for o in ("--slots", "--batch", "--prefill-batch", "--draft-model") + (("--mtp-tokens",) if "--draft-model" in cmd else ()):
            if o in cmd:
                del cmd[cmd.index(o):cmd.index(o) + 2]
        cmd += ["--temp", "0"]               # as the web UI
    else:
        cmd += ["--port", str(port), "--max-body-mb", "256"]
        if tools:
            mcp = os.path.join(HOME, "mcp.json")
            private_file(mcp, json.dumps({"servers": [
                {"name": n, "command": [sys.executable, os.path.join(HERE, "tools", n + ".py")], "timeout_s": 180 if n in ("ocr", "slide", "document") else 60}
                for n in tools]}, indent=1))
            cmd += ["--mcp-config", mcp]
    if screen == "ui":
        secret = os.path.join(HOME, "gw.secret")
        if not os.path.exists(secret):
            private_file(secret, secrets.token_hex(32) + "\n")
        cmd += ["--auth", "gateway", "--gateway-secret-file", secret]
        private_file(os.path.join(HOME, "ui.json"), json.dumps({
            "host": "127.0.0.1" if users == "one" else "0.0.0.0", "port": ui_port, "signup": "off" if users == "one" else "approve",
            "lang": LANG, "tools": tools, "var": os.path.join(HOME, "ui"),
            "engines": [{"id": "engine1", "title": "QML", "url": "http://127.0.0.1:%d" % port, "auth": "gateway",
                         "secret_file": secret}]}, indent=1))
    elif screen == "api" and users == "many":
        keys = os.path.join(HOME, "api-keys")
        if not os.path.exists(keys):
            private_file(keys, "sk-" + secrets.token_urlsafe(32) + "\n")
        cmd += ["--host", "0.0.0.0", "--api-key-file", keys]
    private_file(CONF, json.dumps({"lang": LANG, "use": users, "screen": screen, "port": port, "ui_port": ui_port, "tools": tools, "command": cmd}, ensure_ascii=False, indent=1))
    print("\n%s: %s" % (t("Placement"), t({"gpu": "all on the GPU", "gpus": "split over the GPUs",
                                           "host": "experts in host memory, the recent ones on the GPU",
                                           "disk": "experts in host memory and the model file"}[place])))
    if embed and "--expert-host" in cmd and gpus[0]["bytes"] < plan.SMALL:
        print(t("Note: on this GPU the memory search takes room the model would use (answers about a third slower). Run qml_setup again to turn it off."))
    if "--draft-model" in cmd and (china, other) != ("off", "off"):
        print(t("Note: keeping characters out of answers turns off this model's drafter (answers about a third as fast). Choose No for both to have it."))
    show(cmd, screen)
    print("%s: %s" % (t("Saved"), CONF))
    print("%s: qml_setup start" % t("Start with"))
    if sys.stdin.isatty() and ask(t("Start now?"), [t("yes"), t("no")]) == 1:
        start()


def show(cmd, screen):
    print("%s: %s" % (t("Engine command"), " ".join(map(shlex.quote, ["qml_cli" if screen == "cli" else "qml_serve"] + cmd))))


def kept():
    """in: none. out: the answers of CONF; the language is set"""
    global LANG
    try:
        with open(CONF, encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError):
        sys.exit(t("No answers kept yet: run qml_setup first"))
    LANG = c["lang"]
    return c


def start():
    """in: none. out: none; runs the engine and the web UI until Ctrl-C or until one of them ends"""
    c = kept()
    try:
        path, env = launch.program("qml_cli" if c["screen"] == "cli" else "qml_serve")
    except device.DeviceError as ex:
        sys.exit("qml_setup: %s" % ex)
    if c["screen"] == "cli":
        os.execve(path, ["qml_cli"] + c["command"], env)
    for p in [c["port"]] + ([c["ui_port"]] if c["screen"] == "ui" else []):
        if taken(p):
            sys.exit(t("Port {0} is in use: stop that program, or run qml_setup again for another port", p))
    log = os.path.join(HOME, "engine.log")
    print(t("Starting the engine (log: {0})", log), flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGINT, signal.default_int_handler)      # also when a script started this in the background
    procs, code = [], 0
    try:
        with open(log, "wb") as f:
            engine = subprocess.Popen([path] + c["command"], env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      start_new_session=True)
        procs.append(engine)
        while True:
            if engine.poll() is not None:
                with open(log, encoding="utf-8", errors="replace") as f:
                    print(t("The engine ended while it started. The end of its log:") + "\n" + "".join(f.readlines()[-12:]))
                sys.exit(1)
            if health(c["port"]):
                break
            time.sleep(1)
        ui = None
        if c["screen"] == "ui":
            ui = subprocess.Popen([sys.executable, os.path.join(HERE, "ui", "server", "app.py"), "--config", os.path.join(HOME, "ui.json")],
                                  stdin=subprocess.DEVNULL, start_new_session=True)
            procs.append(ui)
            time.sleep(1)
        print("%s: %s" % (t("Ready"), "http://127.0.0.1:%d" % c["ui_port"] if ui else "http://127.0.0.1:%d/v1" % c["port"]))
        if "--api-key-file" in c["command"]:
            print("%s: %s" % (t("API key file"), c["command"][c["command"].index("--api-key-file") + 1]))
        print(t("Stop with Ctrl-C"), flush=True)
        while engine.poll() is None and (ui is None or ui.poll() is None):
            time.sleep(1)
        print(t("The engine ended" if engine.poll() is not None else "The web UI ended"))
        code = 1
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
    sys.exit(code)


def main():
    a = sys.argv[1:]
    try:
        if not a:
            questions()
        elif a == ["start"]:
            start()
        elif a == ["show"]:
            c = kept()
            show(c["command"], c["screen"])
        else:
            sys.exit(__doc__.strip())
    except (KeyboardInterrupt, EOFError):
        sys.exit("\n" + t("Stopped."))
