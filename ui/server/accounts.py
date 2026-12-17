# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
"""ui/server/accounts.py — accounts of the web UI: sign-up (approve / open / off), password login, login tokens,
personal API keys (qck_...) for OpenAI clients, and the administrator's account list.

Store: SQLite (the default, a file under var/) or PostgreSQL when config "db" is a postgresql:// DSN (psycopg2 needed
then only). The DSN carries no password: libpq reads it from ~/.pgpass (mode 600) or the file PGPASSFILE names, so it is
neither in config.json nor on a command line. Passwords are PBKDF2-SHA256 hashes with their own salt, API keys SHA-256
hashes; neither is kept in clear. Login tokens live in memory (a restart logs everyone out) with the password salt
of their login: a token ends when the account's password is set again, from any process.
Python standard library only, apart from psycopg2 for PostgreSQL. The account layout follows qml-os
(server/services/accounts.py, server/store/db.py)."""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time

PBKDF2_ITERS = 240_000        # as qml-os: tens of ms a login
TOKEN_TTL_S = 12 * 3600       # a login token's life
FAIL_LIMIT = 5                # failed logins in a row before the account waits
FAIL_WAIT_S = 15 * 60         # how long it waits
KEY_PREFIX = "qck_"
ADMIN = "admin"               # the first administrator, made at the first start; a reserved id for sign-up
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
SIGNUP_MODES = ("approve", "open", "off")

_LOCK = threading.RLock()
_TOKENS = {}                  # token -> (user, expires_at, pw_salt at login); a new password has a new salt
_DB = None


class _Db:
    """One connection under a lock. in: dsn (a file path or postgresql://...). out: run(sql, args) -> list of dict rows."""

    def __init__(self, dsn):
        self.pg = dsn.startswith("postgresql://") or dsn.startswith("postgres://")
        if self.pg:
            try:
                import psycopg2
                import psycopg2.extras
            except ImportError:
                raise RuntimeError("config db is PostgreSQL but psycopg2 is not installed (pip install psycopg2-binary)")
            self.con = psycopg2.connect(dsn, cursor_factory=psycopg2.extras.RealDictCursor)
            self.con.autocommit = True
        else:
            self.con = sqlite3.connect(dsn, check_same_thread=False, timeout=10)
            self.con.row_factory = sqlite3.Row
            self.con.execute("PRAGMA journal_mode=WAL")

    def run(self, sql, args=()):
        """in: SQL with ? placeholders, arguments. out: rows as dicts (empty for statements without rows)."""
        if self.pg:
            sql = sql.replace("?", "%s").replace("INTEGER", "BIGINT")
        with _LOCK:
            cur = self.con.cursor()
            cur.execute(sql, args)
            rows = [dict(r) for r in cur.fetchall()] if cur.description else []
            if not self.pg:
                self.con.commit()
            return rows


def open_db(dsn):
    """in: config db (file path or DSN). out: none; opens the store and makes its tables."""
    global _DB
    _DB = _Db(dsn)
    _DB.run("CREATE TABLE IF NOT EXISTS ui_user (user_id TEXT PRIMARY KEY, pw_hash TEXT NOT NULL, pw_salt TEXT NOT NULL,"
            " role TEXT NOT NULL, state TEXT NOT NULL, fails INTEGER NOT NULL DEFAULT 0, wait_until INTEGER NOT NULL DEFAULT 0,"
            " created_at INTEGER NOT NULL, approved_at INTEGER NOT NULL DEFAULT 0, last_login INTEGER NOT NULL DEFAULT 0)")
    _DB.run("CREATE TABLE IF NOT EXISTS ui_key (key_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, key_hash TEXT NOT NULL,"
            " name TEXT NOT NULL, created_at INTEGER NOT NULL, revoked_at INTEGER NOT NULL DEFAULT 0,"
            " last_used INTEGER NOT NULL DEFAULT 0)")


def hash_password(password, salt=None):
    """in: password, salt hex (None: a new one). out: (hash hex, salt hex)."""
    salt = salt or secrets.token_hex(16)
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ITERS).hex(), salt


def _user(user_id):
    rows = _DB.run("SELECT * FROM ui_user WHERE user_id = ?", (user_id,))
    return rows[0] if rows else None


def public(u):
    """in: account row. out: what the API shows of it (no hashes)."""
    return {"user": u["user_id"], "role": u["role"], "state": u["state"], "created_at": u["created_at"],
            "approved_at": u["approved_at"], "last_login": u["last_login"]}


def _password_file(path):
    """in: file path ('~' allowed; relative to the start folder, ui/ under run.sh). out: its first line without spaces
    around it. Raises ValueError with the reason when the file cannot be read or the line breaks the password rule."""
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as f:
            pw = f.readline().strip()
    except (OSError, UnicodeDecodeError) as ex:
        raise ValueError("password file %s: %s" % (path, ex))
    if check_password(pw):
        raise ValueError("password file %s: the first line must be 8 to 256 characters (it has %d)" % (path, len(pw)))
    return pw


def bootstrap_admin(password_file=""):
    """in: file whose first line is the first administrator's password ('' = a random temporary one).
    out: (made, temporary password): made False when an administrator exists, and then the file is not read; the
    temporary password is '' when it came from the file. Raises ValueError from _password_file."""
    if _DB.run("SELECT user_id FROM ui_user WHERE role = 'admin'"):
        return False, ""
    pw = _password_file(password_file) if password_file else secrets.token_urlsafe(12)
    h, s = hash_password(pw)
    now = int(time.time())
    _DB.run("INSERT INTO ui_user (user_id, pw_hash, pw_salt, role, state, created_at, approved_at) VALUES (?, ?, ?, 'admin', "
            "'active', ?, ?)", (ADMIN, h, s, now, now))
    return True, "" if password_file else pw


def reset_password(user_id, password_file=""):
    """in: id, file whose first line is the new password ('' = a random temporary one). out: (temporary password or
    '', '') or ('', error message). Clears the failed-login wait. Run from the command line, also beside a running
    server: the new salt ends that server's earlier logins at their next request (token_user). Raises ValueError
    from _password_file."""
    if not _user(user_id):
        return "", "no account %r in the account store" % user_id
    pw = _password_file(password_file) if password_file else secrets.token_urlsafe(12)
    h, s = hash_password(pw)
    _DB.run("UPDATE ui_user SET pw_hash = ?, pw_salt = ?, fails = 0, wait_until = 0 WHERE user_id = ?", (h, s, user_id))
    _drop_tokens(user_id)
    return "" if password_file else pw, ""


def check_password(password):
    """in: password. out: an error message, or '' when it is long enough."""
    return "" if isinstance(password, str) and 8 <= len(password) <= 256 else "비밀번호는 8자 이상이어야 합니다"


def signup(user_id, password, mode):
    """in: id, password, config signup mode. out: (account row, '') or (None, error message)."""
    if mode not in ("approve", "open"):
        return None, "가입을 받지 않는 서버입니다. 관리자에게 계정을 요청하십시오"
    if not isinstance(user_id, str) or not ID_RE.match(user_id) or user_id == ADMIN:
        return None, "아이디는 영문 소문자, 숫자, _ . - 로 3~32자이고 소문자나 숫자로 시작합니다 (admin 제외)"
    bad = check_password(password)
    if bad:
        return None, bad
    h, s = hash_password(password)
    now = int(time.time())
    with _LOCK:
        if _user(user_id):
            return None, "이미 있는 아이디입니다"
        state = "active" if mode == "open" else "pending"
        _DB.run("INSERT INTO ui_user (user_id, pw_hash, pw_salt, role, state, created_at, approved_at) VALUES (?, ?, ?, 'user', "
                "?, ?, ?)", (user_id, h, s, state, now, now if state == "active" else 0))
    return _user(user_id), ""


def login(user_id, password):
    """in: id, password. out: (token, account row, '') or (None, None, error message). Five failures in a row make
    the account wait 15 minutes; the reply does not say whether the id exists."""
    u = _user(user_id) if isinstance(user_id, str) else None
    now = int(time.time())
    if not u or not isinstance(password, str):
        return None, None, "아이디나 비밀번호가 맞지 않습니다"
    if u["wait_until"] > now:
        return None, None, "로그인 실패가 많아 %d분 뒤에 다시 시도하십시오" % ((u["wait_until"] - now + 59) // 60)
    h, _ = hash_password(password, u["pw_salt"])
    if not hmac.compare_digest(h, u["pw_hash"]):
        fails = u["fails"] + 1
        _DB.run("UPDATE ui_user SET fails = ?, wait_until = ? WHERE user_id = ?",
                (0 if fails >= FAIL_LIMIT else fails, now + FAIL_WAIT_S if fails >= FAIL_LIMIT else 0, user_id))
        return None, None, "아이디나 비밀번호가 맞지 않습니다"
    if u["state"] == "pending":
        return None, None, "관리자 승인을 기다리는 계정입니다"
    if u["state"] != "active":
        return None, None, "사용이 정지된 계정입니다"
    _DB.run("UPDATE ui_user SET fails = 0, wait_until = 0, last_login = ? WHERE user_id = ?", (now, user_id))
    tok = secrets.token_hex(24)
    with _LOCK:
        _TOKENS[tok] = (user_id, now + TOKEN_TTL_S, u["pw_salt"])
    return tok, u, ""


def token_user(token):
    """in: login token. out: the active account's id, or None."""
    with _LOCK:
        t = _TOKENS.get(token)
        if not t:
            return None
        if t[1] < time.time():
            _TOKENS.pop(token, None)
            return None
    u = _user(t[0])
    if not u or u["pw_salt"] != t[2]:
        # account removed, or its password set since this login (here or by --reset-password in another process)
        with _LOCK:
            _TOKENS.pop(token, None)
        return None
    return t[0] if u["state"] == "active" else None


def logout(token):
    """in: login token. out: none."""
    with _LOCK:
        _TOKENS.pop(token, None)


def _drop_tokens(user_id):
    with _LOCK:
        for k in [k for k, v in _TOKENS.items() if v[0] == user_id]:
            _TOKENS.pop(k, None)


def change_password(user_id, old, new):
    """in: id, current password, new password. out: '' or an error message. Other logins of the account end."""
    u = _user(user_id)
    if not u or not isinstance(old, str) or not hmac.compare_digest(hash_password(old, u["pw_salt"])[0], u["pw_hash"]):
        return "지금 비밀번호가 맞지 않습니다"
    bad = check_password(new)
    if bad:
        return bad
    h, s = hash_password(new)
    _DB.run("UPDATE ui_user SET pw_hash = ?, pw_salt = ? WHERE user_id = ?", (h, s, user_id))
    _drop_tokens(user_id)
    return ""


def is_admin(user_id):
    """in: id. out: True for an active administrator."""
    u = _user(user_id) if user_id else None
    return bool(u and u["role"] == "admin" and u["state"] == "active")


def active_users():
    """in: none. out: ids of the active accounts (the scheduler runs their tasks)."""
    return [r["user_id"] for r in _DB.run("SELECT user_id FROM ui_user WHERE state = 'active' ORDER BY user_id")]


def list_users():
    """in: none. out: every account (administrator view), with its live key count."""
    keys = {r["user_id"]: r["n"] for r in _DB.run("SELECT user_id, COUNT(*) AS n FROM ui_key WHERE revoked_at = 0 GROUP BY user_id")}
    out = []
    for u in _DB.run("SELECT * FROM ui_user ORDER BY created_at"):
        p = public(u)
        p["keys"] = int(keys.get(u["user_id"], 0))
        out.append(p)
    return out


def admin_update(actor, user_id, fields):
    """in: acting administrator, target id, {state?: active|disabled, role?: admin|user, password?}. out: '' or an error.
    An administrator does not disable or demote itself (an account stays that can manage the rest)."""
    u = _user(user_id)
    if not u:
        return "없는 계정입니다"
    state, role, pw = fields.get("state"), fields.get("role"), fields.get("password")
    if state is not None and state not in ("active", "disabled"):
        return "state는 active 또는 disabled입니다"
    if role is not None and role not in ("admin", "user"):
        return "role은 admin 또는 user입니다"
    if user_id == actor and (state == "disabled" or role == "user"):
        return "자기 계정은 정지하거나 일반 사용자로 바꿀 수 없습니다"
    now = int(time.time())
    if state:
        _DB.run("UPDATE ui_user SET state = ?, approved_at = CASE WHEN approved_at = 0 THEN ? ELSE approved_at END,"
                " fails = 0, wait_until = 0 WHERE user_id = ?", (state, now, user_id))
        if state == "disabled":
            _drop_tokens(user_id)
    if role:
        _DB.run("UPDATE ui_user SET role = ? WHERE user_id = ?", (role, user_id))
    if pw is not None:
        bad = check_password(pw)
        if bad:
            return bad
        h, s = hash_password(pw)
        _DB.run("UPDATE ui_user SET pw_hash = ?, pw_salt = ? WHERE user_id = ?", (h, s, user_id))
        _drop_tokens(user_id)
    return ""


def delete_user(actor, user_id):
    """in: acting administrator, target id. out: '' or an error. The account and its keys go; its chats stay in the
    engine (the administrator deletes them there if wanted)."""
    if user_id == actor:
        return "자기 계정은 지울 수 없습니다"
    if not _user(user_id):
        return "없는 계정입니다"
    _DB.run("DELETE FROM ui_key WHERE user_id = ?", (user_id,))
    _DB.run("DELETE FROM ui_user WHERE user_id = ?", (user_id,))
    _drop_tokens(user_id)
    return ""


def create_key(user_id, name):
    """in: owner, a name for the list. out: (key text, shown this once; its public row)."""
    raw = KEY_PREFIX + secrets.token_urlsafe(32)
    kid = secrets.token_hex(6)
    now = int(time.time())
    _DB.run("INSERT INTO ui_key (key_id, user_id, key_hash, name, created_at) VALUES (?, ?, ?, ?, ?)",
            (kid, user_id, hashlib.sha256(raw.encode()).hexdigest(), (name or "")[:64], now))
    return raw, {"id": kid, "name": (name or "")[:64], "prefix": raw[:8], "created_at": now, "last_used": 0}


def list_keys(user_id):
    """in: owner. out: the owner's live keys (no key text)."""
    return [{"id": r["key_id"], "name": r["name"], "created_at": r["created_at"], "last_used": r["last_used"]}
            for r in _DB.run("SELECT * FROM ui_key WHERE user_id = ? AND revoked_at = 0 ORDER BY created_at", (user_id,))]


def revoke_key(user_id, key_id):
    """in: owner, key id. out: True when a live key of the owner was revoked."""
    if not _DB.run("SELECT key_id FROM ui_key WHERE key_id = ? AND user_id = ? AND revoked_at = 0", (key_id, user_id)):
        return False
    _DB.run("UPDATE ui_key SET revoked_at = ? WHERE key_id = ?", (int(time.time()), key_id))
    return True


def key_user(raw):
    """in: Authorization bearer text. out: the active owner's id of a live qck_ key, or None (last use kept per minute)."""
    if not raw.startswith(KEY_PREFIX):
        return None
    rows = _DB.run("SELECT * FROM ui_key WHERE key_hash = ? AND revoked_at = 0", (hashlib.sha256(raw.encode()).hexdigest(),))
    if not rows:
        return None
    k = rows[0]
    u = _user(k["user_id"])
    if not u or u["state"] != "active":
        return None
    now = int(time.time())
    if now - k["last_used"] >= 60:
        _DB.run("UPDATE ui_key SET last_used = ? WHERE key_id = ?", (now, k["key_id"]))
    return k["user_id"]
