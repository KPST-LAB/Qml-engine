# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc. All rights reserved.
"""ui/server/skills.py — Agent Skills of the web UI (the SKILL.md folder format of agentskills.io/specification):
an administrator registers tenant skills (seen by every account, on by default), each user registers their own.

Store: the account store of accounts.py (tables ui_skill, ui_skill_version) and the files under var/skills/<skill_id>/
<version>/. The same name registered again in the same scope (and, for a user skill, by the same owner) is a new
version of that skill; earlier versions stay. Files under scripts/ are kept, never run (the web UI has no isolated
place to run them). Used by the chat screen (the first request of a new chat) and scheduled tasks only: requests of
OpenAI clients with a qck_ key are relayed unchanged. Python standard library only."""
import base64
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import time
import zipfile

import accounts

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")   # 1-64 characters, no leading / trailing / double '-'
ZIP_MAX = 5 << 20             # an uploaded .zip
FILES_MAX = 100               # files in one skill
TOTAL_MAX = 20 << 20          # bytes of all files of one skill after unpacking
SKILL_MD_MAX = 256 << 10      # SKILL.md
BODY_MAX = 8 << 20            # request body of POST /api/skills (a base64 .zip of ZIP_MAX)
_DIR = ""                     # var/skills


def open_store(var):
    """in: the web UI's var folder. out: none; makes the tables (in the account store) and the files folder."""
    global _DIR
    _DIR = os.path.join(var, "skills")
    os.makedirs(_DIR, exist_ok=True)
    db = accounts._DB
    db.run("CREATE TABLE IF NOT EXISTS ui_skill (skill_id TEXT PRIMARY KEY, scope TEXT NOT NULL, owner TEXT NOT NULL,"
           " name TEXT NOT NULL, state TEXT NOT NULL, version INTEGER NOT NULL, created_at INTEGER NOT NULL,"
           " updated_at INTEGER NOT NULL)")
    db.run("CREATE TABLE IF NOT EXISTS ui_skill_version (skill_id TEXT NOT NULL, version INTEGER NOT NULL,"
           " description TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL, files TEXT NOT NULL,"
           " created_by TEXT NOT NULL, created_at INTEGER NOT NULL, PRIMARY KEY (skill_id, version))")


def _unquote(v):
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    return v


def parse(text):
    """in: SKILL.md text. out: (frontmatter dict, body, '') or ({}, '', error). The frontmatter is the YAML subset the
    specification uses: 'key: value' lines, '|' / '>' blocks, and one level of 'key: value' under metadata."""
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, "", "SKILL.md는 --- 줄로 시작하는 frontmatter가 있어야 합니다"
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
    if not end:
        return {}, "", "SKILL.md frontmatter의 끝 --- 줄이 없습니다"
    meta, key, block = {}, None, None
    for ln in lines[1:end]:
        if not ln.strip() or ln.lstrip().startswith("#"):
            if block is not None and key:
                block.append("")
            continue
        if ln[0] in " \t" and key:
            if block is not None:
                block.append(ln.strip())
            elif isinstance(meta.get(key), dict) and ":" in ln:
                k, _, v = ln.strip().partition(":")
                meta[key][k.strip()] = _unquote(v)
            elif isinstance(meta.get(key), str):
                meta[key] += " " + ln.strip()   # a plain value folded over lines
            continue
        if block is not None:
            meta[key] = ("\n" if bstyle == "|" else " ").join(block).strip()
            block = None
        k, sep, v = ln.partition(":")
        if not sep:
            return {}, "", "SKILL.md frontmatter의 줄을 읽지 못했습니다: %s" % ln[:60]
        key, v = k.strip(), v.strip()
        if v[:1] in ("|", ">"):
            block, bstyle = [], v[0]
        elif v == "":
            meta[key] = {}
        else:
            meta[key] = _unquote(v)
    if block is not None:
        meta[key] = ("\n" if bstyle == "|" else " ").join(block).strip()
    return meta, "\n".join(lines[end + 1:]).strip(), ""


def check_meta(meta, folder):
    """in: frontmatter, the folder name of the upload ('' for a pasted SKILL.md). out: '' or an error message."""
    name, desc = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not 1 <= len(name) <= 64 or not NAME_RE.match(name):
        return "name은 1~64자의 영문 소문자, 숫자, -이고 -로 시작하거나 끝나지 않으며 --가 없어야 합니다"
    if folder and folder != name:
        return "폴더 이름과 name이 같아야 합니다"
    if not isinstance(desc, str) or not 1 <= len(desc) <= 1024:
        return "description은 1~1024자여야 합니다"
    if "compatibility" in meta and (not isinstance(meta["compatibility"], str) or len(meta["compatibility"]) > 500):
        return "compatibility는 500자 이내여야 합니다"
    if "metadata" in meta and not isinstance(meta["metadata"], dict):
        return "metadata는 문자열 key: value 목록이어야 합니다"
    return ""


def unpack(zip_b64):
    """in: a .zip as base64. out: ({path: bytes}, folder name or '', '') or ({}, '', error). Paths with '..', absolute
    paths and symlinks are refused; one top folder (the skill's folder) is taken off; __MACOSX/ entries are skipped."""
    try:
        data = base64.b64decode(zip_b64, validate=True)
    except (ValueError, TypeError):
        return {}, "", ".zip 내용을 읽지 못했습니다"
    if len(data) > ZIP_MAX:
        return {}, "", ".zip은 5 MB 이내여야 합니다"
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        infos = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/")
                 and os.path.basename(i.filename) != ".DS_Store"]
    except zipfile.BadZipFile:
        return {}, "", ".zip 형식이 아닙니다"
    if len(infos) > FILES_MAX:
        return {}, "", "파일은 100개 이내여야 합니다"
    if sum(i.file_size for i in infos) > TOTAL_MAX:
        return {}, "", "풀었을 때 20 MB 이내여야 합니다"
    for i in infos:
        p = i.filename.replace("\\", "/")
        if p.startswith("/") or re.match(r"^[A-Za-z]:", p) or ".." in p.split("/"):
            return {}, "", "허용되지 않는 경로가 있습니다: %s" % p[:80]
        if (i.external_attr >> 16) & 0o170000 == 0o120000:
            return {}, "", "symlink는 허용되지 않습니다: %s" % p[:80]
    paths = [i.filename.replace("\\", "/") for i in infos]
    folder = ""
    tops = {p.split("/")[0] for p in paths}
    if "SKILL.md" not in paths and len(tops) == 1 and all("/" in p for p in paths):
        folder = tops.pop()
    files, total = {}, 0
    for i, p in zip(infos, paths):
        rel = p[len(folder) + 1:] if folder else p
        with z.open(i) as f:
            b = f.read(TOTAL_MAX + 1)
        total += len(b)
        if total > TOTAL_MAX:
            return {}, "", "풀었을 때 20 MB 이내여야 합니다"
        files[rel] = b
    if "SKILL.md" not in files:
        return {}, "", "SKILL.md가 스킬 폴더 맨 위에 있어야 합니다"
    return files, folder, ""


def _row(skill_id):
    rows = accounts._DB.run("SELECT * FROM ui_skill WHERE skill_id = ?", (skill_id,))
    return rows[0] if rows else None


def _version(skill_id, version):
    rows = accounts._DB.run("SELECT * FROM ui_skill_version WHERE skill_id = ? AND version = ?", (skill_id, version))
    return rows[0] if rows else None


def can_edit(row, user, admin):
    """in: skill row, account id, administrator or not. out: True when the account may replace, stop or delete it."""
    return admin if row["scope"] == "tenant" else (row["owner"] == user or admin)


def visible(row, user):
    """in: skill row, account id. out: True when the account sees it (tenant skills, and its own user skills)."""
    return row["scope"] == "tenant" or row["owner"] == user


def register(user, admin, scope, files, folder, uploads_open):
    """in: account, administrator or not, 'tenant' | 'user', {path: bytes}, folder name, config user_skills.
    out: (public dict, '') or (None, error message). The same name again is a new version of that skill."""
    if scope not in ("tenant", "user"):
        return None, "scope는 tenant 또는 user입니다"
    if scope == "tenant" and not admin:
        return None, "tenant 스킬은 관리자만 등록합니다"
    if scope == "user" and not (uploads_open or admin):
        return None, "이 서버에서는 관리자만 스킬을 등록합니다"
    md = files.get("SKILL.md", b"")
    if len(md) > SKILL_MD_MAX:
        return None, "SKILL.md는 256 KB 이내여야 합니다"
    try:
        text = md.decode("utf-8")
    except UnicodeDecodeError:
        return None, "SKILL.md는 UTF-8이어야 합니다"
    meta, _, why = parse(text)
    why = why or check_meta(meta, folder)
    if why:
        return None, why
    name = meta["name"]
    owner = "" if scope == "tenant" else user
    db = accounts._DB
    with accounts._LOCK:
        old = db.run("SELECT * FROM ui_skill WHERE scope = ? AND owner = ? AND name = ?", (scope, owner, name))
        now = int(time.time())
        if old:
            row = old[0]
            if not can_edit(row, user, admin):
                return None, "이 스킬을 바꿀 권한이 없습니다"
            sid, ver = row["skill_id"], row["version"] + 1
        else:
            sid, ver = "sk_" + secrets.token_hex(8), 1
        d = os.path.join(_DIR, sid, str(ver))
        tmp = d + ".tmp-" + secrets.token_hex(4)
        listing, h = [], hashlib.sha256()
        for p in sorted(files):
            out = os.path.join(tmp, *p.split("/"))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "wb") as f:
                f.write(files[p])
            fh = hashlib.sha256(files[p]).hexdigest()
            listing.append({"path": p, "size": len(files[p]), "sha256": fh})
            h.update(("%s\0%s\n" % (p, fh)).encode())
        os.replace(tmp, d)
        size = sum(x["size"] for x in listing)
        db.run("INSERT INTO ui_skill_version (skill_id, version, description, sha256, size, files, created_by, created_at)"
               " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (sid, ver, meta["description"], h.hexdigest(), size,
                                                   json.dumps(listing), user, now))
        if old:
            db.run("UPDATE ui_skill SET version = ?, updated_at = ? WHERE skill_id = ?", (ver, now, sid))
        else:
            db.run("INSERT INTO ui_skill (skill_id, scope, owner, name, state, version, created_at, updated_at)"
                   " VALUES (?, ?, ?, ?, 'active', ?, ?, ?)", (sid, scope, owner, name, ver, now, now))
    return public(_row(sid), user, admin, []), ""


def public(row, user, admin, off):
    """in: skill row, account, administrator or not, the account's prefs skills_off. out: what the API shows."""
    v = _version(row["skill_id"], row["version"]) or {}
    files = json.loads(v.get("files") or "[]")
    return {"id": row["skill_id"], "scope": row["scope"], "owner": row["owner"], "name": row["name"],
            "description": v.get("description", ""), "version": row["version"], "state": row["state"],
            "enabled": row["state"] == "active" and row["skill_id"] not in off, "size": v.get("size", 0),
            "sha256": v.get("sha256", ""), "files": len(files),
            "scripts": any(f["path"].startswith("scripts/") for f in files),
            "updated_at": row["updated_at"], "can_edit": can_edit(row, user, admin)}


def _order(rows):
    # tenant skills first, then the user's, each by name: the same accounts get the same system text
    return sorted(rows, key=lambda r: (r["scope"] != "tenant", r["name"]))


def listing(user, admin, off):
    """in: account, administrator or not, prefs skills_off. out: [public dict] of the skills the account sees."""
    rows = accounts._DB.run("SELECT * FROM ui_skill WHERE scope = 'tenant' OR owner = ?", (user,))
    return [public(r, user, admin, off) for r in _order(rows)]


def get(skill_id, user):
    """in: skill id, account (the caller checks visible / can_edit). out: the row, or None."""
    return _row(skill_id)


def detail(row, user, admin, off):
    """in: skill row, account, administrator or not, prefs skills_off. out: public dict with files, SKILL.md, its body
    (without the frontmatter) and every version."""
    d = public(row, user, admin, off)
    v = _version(row["skill_id"], row["version"])
    d["file_list"] = json.loads(v["files"]) if v else []
    d["skill_md"] = _read(row, "SKILL.md").decode("utf-8", "replace")
    d["body"] = parse(d["skill_md"])[1]
    d["versions"] = [{"version": x["version"], "description": x["description"], "size": x["size"], "sha256": x["sha256"],
                      "created_by": x["created_by"], "created_at": x["created_at"]}
                     for x in accounts._DB.run("SELECT * FROM ui_skill_version WHERE skill_id = ? ORDER BY version DESC",
                                               (row["skill_id"],))]
    return d


def _read(row, path):
    p = os.path.join(_DIR, row["skill_id"], str(row["version"]), *path.split("/"))
    try:
        with open(p, "rb") as f:
            return f.read()
    except OSError:
        return b""


def export(row):
    """in: skill row. out: .zip bytes of the current version, files under a folder named as the skill."""
    v = _version(row["skill_id"], row["version"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in json.loads(v["files"]) if v else []:
            z.writestr(row["name"] + "/" + f["path"], _read(row, f["path"]))
    return buf.getvalue()


def set_state(row, state):
    """in: skill row, 'active' | 'disabled'. out: '' or an error message (the caller checked the right)."""
    if state not in ("active", "disabled"):
        return "state는 active 또는 disabled입니다"
    accounts._DB.run("UPDATE ui_skill SET state = ?, updated_at = ? WHERE skill_id = ?",
                     (state, int(time.time()), row["skill_id"]))
    return ""


def delete(row):
    """in: skill row. out: none; its rows and files go."""
    accounts._DB.run("DELETE FROM ui_skill_version WHERE skill_id = ?", (row["skill_id"],))
    accounts._DB.run("DELETE FROM ui_skill WHERE skill_id = ?", (row["skill_id"],))
    shutil.rmtree(os.path.join(_DIR, row["skill_id"]), ignore_errors=True)


def delete_owner(user):
    """in: account id. out: none; the account's own user skills go (called when the account is removed)."""
    for r in accounts._DB.run("SELECT * FROM ui_skill WHERE scope = 'user' AND owner = ?", (user,)):
        delete(r)


def system_text(user, off, chosen=()):
    """in: account, prefs skills_off, ids whose SKILL.md body goes in. out: (system message text or '', [[id, version]])
    of the skills on for the account; ('', []) when none is on, so the request stays as it was. web/js/chat.js
    (skillText) writes the same text for the chat screen."""
    on = [r for r in listing(user, False, off) if r["enabled"]]
    if not on:
        return "", []
    parts = ["You can use the following skills (Agent Skills). Each line is a skill's name and when to use it.",
             *["- %s: %s" % (s["name"], s["description"]) for s in on],
             "Files in the scripts/ folder of a skill cannot be run here."]
    for s in on:
        if s["id"] in chosen:
            row = _row(s["id"])
            parts += ["", "# Skill: %s" % s["name"], parse(_read(row, "SKILL.md").decode("utf-8", "replace"))[1]]
    return "\n".join(parts), [[s["id"], s["version"]] for s in on]
