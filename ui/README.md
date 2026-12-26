# ui — the web UI of qml-engine

Chat web UI with accounts for a server that many people use: sign-up, password login, an administrator's account
list, and personal API keys so that any OpenAI client works through it. Python standard library server + plain
ES-module JavaScript: no build step, no packages (psycopg2 only when the accounts are kept in PostgreSQL).

## Two ways to run qml-engine

| | one person on one machine | a server for many people |
|---|---|---|
| what runs | `qml_serve` alone | `qml_serve` + this web UI |
| engine address | `--host 127.0.0.1` | `--host 127.0.0.1` (only the web UI reaches it) |
| login, keys | none (any API key text) | sign-up / login here, personal keys `qck_...` |
| users | one | an account each; chats and memory kept per account |
| tools (RSS weather, news) | every server of `--mcp-config` works without a tool policy | allowed by the tenant tool policy; this server puts a default one (weather, news, the request's own tools, the engine's own tools) where none is stored |
| OpenAI client | `base_url=http://127.0.0.1:PORT/v1` | `base_url=http://WEB-UI/v1`, `api_key=qck_...` |

One person:

```
qml_serve --model M.gguf --store DIR --mcp-config mcp.json
```

A server for many people (the engine trusts only this web UI's signed identity):

```
qml_serve --model M.gguf --store DIR --mcp-config mcp.json --auth gateway --gateway-secret-file gw.secret
./run.sh --host 0.0.0.0 --port 8120
```

The first start prints the administrator `admin` and a temporary password once in the log; log in and change it
under **Account · API key**. `--admin-password-file FILE` (or config `admin_password_file`) takes the first password from the first
line of FILE instead, only when there is no administrator yet. A forgotten password: `./run.sh --reset-password USER
[--password-file FILE]` sets it in the account store and exits (a random temporary password without the file); it may
run beside the server, and USER's earlier logins end at their next request. See docs/manual/web-ui.md section 4. Put the web UI behind HTTPS (a reverse proxy) when it is reached over a network.

## config.json

```json
{"host": "127.0.0.1", "port": 8120, "tenant": "default", "signup": "approve",
 "engines": [{"id": "engine1", "title": "QML", "url": "http://127.0.0.1:8080", "auth": "gateway", "secret_file": "gw.secret"}]}
```

| key | meaning |
|---|---|
| `host`, `port` | listen address |
| `tenant` | tenant name sent to the engine for every account (default `default`) |
| `signup` | `approve` (default: an account works after an administrator approves it), `open` (at once), `off` (administrators make accounts) |
| `db` | accounts store: a file path (default `var/accounts.db`, SQLite) or a PostgreSQL DSN without a password, `postgresql://user@host:5432/qml_ui`; the password is read by libpq from `~/.pgpass` (mode 600) or the file `PGPASSFILE` names, never from this file or the command line |
| `user_skills` | `true` (default): every account may register its own skills; `false`: only administrators |
| `month_token_limit` | monthly token limit shown on the usage screen (0 = not shown) |
| `var` | folder for this server's own data (default `var`) |
| `engines[]` | `id`, `title`, `url`, `auth` (`none`: development engines with `--trust-identity-headers`; `key`; `gateway`), `secret_file` (key or gateway secret; keep it out of version control) |

## What is stored where

| data | place |
|---|---|
| accounts: id, role, state, times, PBKDF2-SHA256 password hash; API keys as SHA-256 hashes | `db` (SQLite file mode 600, or PostgreSQL) |
| chats, messages, attachments, made files, knowledge DBs, conversation memory | the engine (per account; encrypted per chat when the user picks it and the engine has `--kek-file`) |
| schedules, run records, notices, default engine, ids of made files, skills turned off (`prefs.skills_off`), the skills a chat started with | `var/users/<user>.json` |
| skills (SKILL.md folders): `ui_skill`, `ui_skill_version`; their files | `db`; `var/skills/<skill id>/<version>/` |
| token and processing-time counts of relayed answers | `var/usage.json` |
| sampling of the chat requests (`temperature` 0 by default, `top_p`, `top_k`, `max_tokens`; an empty value is left out, so the engine uses the model file's value): the chat's "temp" button or `/temp`, `/max` | the browser (`localStorage` `qml.sampling`) |

The engine screen counts an engine as up when `GET /v1/qml/props` answers, or, for a server of a generation model (video,
image, music) that answers 404 there, when `GET /v1/models` lists its model.

Login tokens are kept in memory (a restart logs everyone out). Five failed logins in a row make an account wait 15
minutes.

## API of this server

| path | who | what |
|---|---|---|
| `GET /api/config` | anyone | `{signup}` |
| `POST /api/signup` `{user, password}` | anyone (not with `signup` off) | 201 `{user, state}` (`pending` until approved) |
| `POST /api/login` `{user, password}` | anyone | `{token, user, role}` |
| `POST /api/logout`, `GET /api/me`, `POST /api/password` `{old, new}` | a login | |
| `GET /api/keys`, `POST /api/keys` `{name}`, `DELETE /api/keys/{id}` | a login | the key text only in the POST reply |
| `GET /api/monitor` | a login | the screen "Monitor": `engines` (state, model, busy / queued), `series` (150 samples, one every 2 s, of this server machine: `gpu` %, `vram` GB, `temp`, `power` W, `cpu` %, `ram` GB, `disk_r` / `disk_w` MB/s, `decode` / `prefill` t/s of the last answer), `host`, `has_gpu`, `speed`, `requests` (the last 80 relayed answers with the engine's own times: an administrator every account's, else the caller's), `total`, `engine_mon` (administrators: each engine's own `GET /v1/qml/monitor` answer, asked every 5 s, for engine builds that have that path; the screen then draws the engine machine's GPU / CPU / memory / disk, the engine process's memory and its warnings in place of this machine's) |
| `GET /api/admin/users`, `PATCH /api/admin/users/{id}` `{state, role, password}`, `DELETE /api/admin/users/{id}` | an administrator | |
| `GET /api/chats/{engine:session}` | a login | this server's record of the caller's chat: `{chat_id, skills, answers}`; `answers` = `{message id: {at, sec, ttft_ms, decode_ms, output}}`, written when an answer ends (`at`: seconds since 1970, `sec`: the whole request, `output`: tokens) |
| `GET /api/skills`, `POST /api/skills` `{scope, zip \| text}`, `GET` / `PATCH` `{enabled \| state}` / `DELETE /api/skills/{id}`, `GET /api/skills/{id}/export` | a login (tenant skills: an administrator registers, stops, deletes) | the skills screen; see docs/manual/web-ui.md section 14 |
| `/v1/qml/mcp-connections` (relayed) | an administrator | the screen "MCP connections": remote MCP servers of an engine in OpenAI's MCP tool form, who may use them, check (docs/manual/tools.md; a key needs the engine's `--kek-file`) |
| `/v1/*` | a login or a `qck_` key | relayed to the engine with the account's identity |

Screen language: English (default) or Korean, switched on the login screen and at the bottom of the left menu; the
choice is kept in the browser (`localStorage` `qc.lang`: `en` / `ko`). The screens send it as the header
`X-QML-UI-Lang: en|ko`; with `en` the error messages of this server are in English, without the header they stay Korean.

## Layout

- `server/app.py` — static files, the API above, relay of `/v1/*` to the chosen engine with the account's identity, the loop that runs schedules and puts the default tool policy.
- `server/accounts.py` — accounts, login tokens, API keys, SQLite / PostgreSQL.
- `server/skills.py` — skills (Agent Skills SKILL.md folders): checks, versions, files, export, the system message of a new chat's first request and of scheduled tasks.
- `server/monitor.py` — samples of this machine, each engine's own samples (`GET /v1/qml/monitor`, every 5 s) and the last relayed answers for the monitor screen.
- `web/` — `index.html`, `app.css`, `js/` (`app` shell and router, `account` login / account / administrator screens, `chat`, `library`, `tasks`, `skills`, `usage`, `engines`, `api`, `ui`, `lang` screen language: `t()` and the English text of every Korean screen text).

## Not connected yet

- Schedules run inside this server, so they run only while it is up.
- Usage counts cover only requests that went through this server; GPU time is not reported by the engine.
