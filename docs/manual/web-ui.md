<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# The web UI

qml-engine ships its own web UI in the folder `ui/`. It is a chat UI with accounts, for a server that many people
use. It gives:

- sign-up and password login,
- an administrator's list of accounts (approve, disable, reset a password, delete),
- personal API keys, so that any OpenAI client works through the web UI,
- the administrator screen for remote MCP servers ([tools.md](tools.md)).

The server is a Python standard library program with plain JavaScript pages. There is no build step and there are
no packages to install. The one exception is `psycopg2`, needed only when the accounts are kept in PostgreSQL.

## 1. Two ways to run qml-engine

| | One person on one machine | A server for many people |
|---|---|---|
| What runs | `qml_serve` alone | `qml_serve` and the web UI |
| Engine address | `--host 127.0.0.1` | `--host 127.0.0.1` (only the web UI reaches it) |
| Login and keys | None (any API key text) | Sign-up and login in the web UI, personal keys `qck_...` |
| Users | One | One account each; chats and memory are kept per account |
| Tools | Every server of `--mcp-config` works without a tool policy | Allowed by the tenant tool policy (section 9) |
| OpenAI client | `base_url=http://127.0.0.1:PORT/v1` | `base_url=https://WEB-UI/v1`, `api_key=qck_...` |

One person:

```
qml_serve --model M.gguf --store /data/store --mcp-config mcp.json --embed-model bge-m3-f16.gguf
```

A server for many people. The engine trusts only the web UI's signed identity (gateway authentication,
[accounts.md](accounts.md)):

```
qml_serve --model M.gguf --store /data/store --mcp-config mcp.json --embed-model bge-m3-f16.gguf \
          --auth gateway --gateway-secret-file gw.secret
ui/run.sh --host 0.0.0.0 --port 8120     # run.sh works in the ui folder: paths of ui/config.json are read from there
```

Step by step (keys, secret, first login): [install.md](install.md) section 1, step 8. All `qml_serve` options: [install.md](install.md) section 8.

## 2. Install and start

1. Make a gateway secret file. Only `qml_serve` and the web UI may read it. Keep it out of version control.
2. Start `qml_serve` with `--auth gateway --gateway-secret-file FILE` on `127.0.0.1`.
3. Write `ui/config.json` (section 3). The web UI reads `config.json` in the `ui/` folder unless `--config` names
   another file. There is no default file: you must write one.
4. Start the web UI with `ui/run.sh`. It runs in the foreground.

`ui/run.sh` options:

| Option | Meaning |
|---|---|
| `--host H` | Listen address (overrides `host` in the config) |
| `--port N` | Listen port (overrides `port` in the config) |
| `--config FILE` | Config file (default `ui/config.json`) |
| `--verbose` | Log every request |
| `--admin-password-file FILE` | The first line of FILE is the password of the first administrator `admin` (section 4). Overrides `admin_password_file` in the config |
| `--reset-password USER` | Sets USER's password in the account store and exits without starting the server (section 4) |
| `--password-file FILE` | With `--reset-password`: the first line of FILE is the new password. Without it a random temporary password is made |

At start the log shows the listen address and the engines, for example
`web UI http://0.0.0.0:8120 engines: engine1=http://127.0.0.1:8080`.

## 3. config.json

```json
{"host": "127.0.0.1", "port": 8120, "tenant": "default", "signup": "approve",
 "engines": [{"id": "engine1", "title": "QML", "url": "http://127.0.0.1:8080",
              "auth": "gateway", "secret_file": "../gw.secret"}]}
```

| Key | Meaning | Default |
|---|---|---|
| `host`, `port` | Listen address | `127.0.0.1`, `8120` |
| `tenant` | Tenant name sent to the engine for every account | `default` |
| `lang` | Screen language until the user picks one: `en` or `ko` (section 10) | `en` |
| `tools` | Tool servers of the default tool policy (section 9) | `["weather", "news"]` |
| `signup` | `approve`: an account works after an administrator approves it. `open`: it works at once. `off`: only administrators make accounts | `approve` |
| `db` | Account store: a file path (SQLite) or a PostgreSQL DSN without a password | `var/accounts.db` |
| `admin_password_file` | File whose first line is the first administrator's password (section 4) | a random temporary password |
| `user_skills` | `true`: every account may register its own skills (section 14). `false`: only administrators register skills | `true` |
| `month_token_limit` | Monthly token limit shown on the usage screen; `0` = not shown | not shown |
| `var` | Folder for the web UI's own data | `var` |
| `detached_limit_s` | A request still running this many seconds after its browser left is stopped | `1800` |
| `engines[]` | The engines the web UI relays to (below) | required |

Each entry of `engines[]`:

| Key | Meaning |
|---|---|
| `id` | Engine id used by the web UI |
| `title` | Name shown on the screens |
| `url` | Engine address (`http://` or `https://`) |
| `auth` | `none`: development engines started with `--trust-identity-headers`. `key`: the engine's API key. `gateway`: signed identity headers |
| `secret_file` | The API key (`key`) or the gateway secret (`gateway`). Keep it out of version control |

Other values of `signup` stop the start with an error.

### PostgreSQL

Set `db` to a DSN without a password, for example `postgresql://qml@localhost:5432/qml_ui`. libpq reads the
password from `~/.pgpass` (mode 600) or from the file that `PGPASSFILE` names. The password is never in
`config.json` or on a command line. Install `psycopg2` for the Python that runs the web UI
(`pip install psycopg2-binary`). The tables are made at the first start.

## 4. First start

When the account store has no administrator, the web UI makes the administrator `admin` and prints a temporary
password once in the log:

```
first start: administrator admin, temporary password ... (log in and change it under Account)
```

1. Open the web UI and log in as `admin` with that password.
2. Open **Account · API key** and change the password at once.
3. The password is printed only this one time. Keep the log private.

To choose the first password yourself, put it on the first line of a file that only the web UI's user can read, and
name the file with `--admin-password-file FILE` or the config key `admin_password_file`. When both are given, the
command line wins.

```
ui/run.sh --admin-password-file /etc/qml/ui-admin.pw
```

- The file is read only when the account store has no administrator. Spaces around the first line are removed;
  the line must be 8 to 256 characters.
- The log shows `first start: administrator admin, password from FILE`, never the password.
- When the file cannot be read or the line breaks the rule, the web UI stops at once and prints the reason.
- When an administrator already exists, the file is not read and the log shows
  `administrator exists: FILE not read`. Remove the file or the option after the first start.
- A relative path is read from the `ui/` folder, because `ui/run.sh` starts there. Use an absolute path.

### When the password is forgotten

`--reset-password USER` changes USER's password directly in the account store named by the config (SQLite or
PostgreSQL) and exits. It does not start the server.

```
ui/run.sh --config /etc/qml/ui.json --reset-password admin
ui/run.sh --config /etc/qml/ui.json --reset-password admin --password-file /etc/qml/new.pw
```

- Without `--password-file` it makes a random temporary password and prints it once:
  `password of admin reset: temporary password ... (log in and change it under Account)`.
  Log in and change it under **Account · API key**.
- With `--password-file` the first line of the file is the new password (8 to 256 characters). The output names
  only the file.
- It also clears the 15-minute wait after five failed logins.
- An unknown USER, an account store that does not exist yet, or a password that breaks the rule ends with an error
  and a non-zero exit code. Nothing is changed then.
- It may run while the web UI server is running. The new password works at the next login, without a restart.
  Every login of USER made before the reset ends at its next request (the screen returns to the login page):
  each login keeps the password salt of its time, and a new password has a new salt. Changing a password under
  **Account · API key** or by an administrator ends the earlier logins the same way.

## 5. Sign-up and approval

| `signup` | What a new user does |
|---|---|
| `approve` | Fills in the sign-up form. The account is `pending` until an administrator approves it on **Users** |
| `open` | Fills in the sign-up form and can log in at once |
| `off` | Cannot sign up; asks an administrator, who makes the account |

Rules:

| Item | Rule |
|---|---|
| User id | 3 to 32 characters of lowercase letters, digits, `_`, `.`, `-`; starts with a lowercase letter or a digit; `admin` is reserved |
| Password | 8 to 256 characters |
| Failed logins | After 5 failed logins in a row the account waits 15 minutes |
| Login session | A login token lives 12 hours. Tokens are kept in memory, so a restart of the web UI logs everyone out |

Passwords are stored as PBKDF2-SHA256 hashes with their own salt.

## 6. Personal API keys

Any OpenAI client (Python `openai`, VS Code extensions, Open WebUI) can use the server through the web UI.

1. Open **Account · API key**.
2. Type a name for the key (for example the program that will use it) and press the button to make it.
3. The key starts with `qck_`. It is shown **once**. Copy it now; the server keeps only a SHA-256 hash.
4. Set the client: `base_url = https://WEB-UI/v1`, `api_key = qck_...`.

```python
from openai import OpenAI
client = OpenAI(base_url="https://ui.example.com/v1", api_key="qck_...")
```

- Requests to `/v1/*` are relayed to the engine with the account's identity. Chats and memory are kept under that
  account, as in the browser.
- The engine used is the account's default engine (set on **Engines**), else the first engine of `engines[]`.
- A `qck_` key works only on `/v1/*`, not on the web UI's own `/api/*` paths.
- Revoking a key on **Account · API key** refuses it at once.

The request format of `/v1` is described in [api.md](api.md).

## 7. Screens

| Screen | Who | What it does |
|---|---|---|
| **New chat** and the chat list | Everyone | Chat with the engine; attach files; turn tools on or off for a chat. Under each answer: when it ended, time to first token, tokens, speed and total time. **Characters** (where the image tool offers them, [tools.md](tools.md) section 3): make a person from a name and a look, choose who appears in the next picture; **Draw again** under a made picture |
| **My files** | Everyone | Attachments and files made by tools |
| **Scheduled tasks** | Everyone | Questions run at set times; results arrive as notices |
| **Skills** | Everyone | Skills in the SKILL.md folder format: register, turn on or off, export, delete (section 14) |
| **Usage** | Everyone | Tokens and processing time per day; administrators see all accounts |
| **Account · API key** | Everyone | Personal API keys, password change |
| **Engines** | Everyone | State and model of each engine; the default engine per feature (chat, scheduled tasks) |
| **Users** | Administrators | Account list (section 8) |
| **MCP connections** | Administrators | Remote MCP servers of an engine (section 8) |

| Chat | Monitor (administrator) |
|---|---|
| ![Web UI chat](../../media/qml-web-ui-chat.png) | ![Web UI monitor](../../media/qml-web-ui-monitor.png) |

## 8. Administrator screens

### Users

The list shows each account's id, state, role, sign-up time and last login, and the sign-up mode of `config.json`.

| Action | Effect |
|---|---|
| Approve | A `pending` account becomes `active` |
| Disable / enable | A disabled account cannot log in, and its keys are refused |
| Make administrator / make user | Changes the role |
| Password | Sets a new password (8 characters or more) |
| Delete | Deletes the account and its keys. Its chats stay in the engine; delete them there if wanted |

An administrator cannot disable, demote or delete itself, so one account that can manage the rest always remains.
Administrators reach the engine with the engine's tenant administrator role.

### MCP connections

Remote MCP servers (Streamable HTTP) that the users of an engine may use. The screen calls the engine's
`/v1/qml/mcp-connections` API with the administrator's identity.

| Field | Meaning |
|---|---|
| Name (`server_label`) | Connection id. The model sees the tools as `<server_label>__<tool>`. Cannot be changed later |
| MCP server address (`server_url`) | The server's `http://` or `https://` address |
| Description (`server_description`) | Tells the model when to use the server |
| Authentication key (`authorization`) | Bearer key. Stored sealed; leave it empty to keep the stored key. Needs the engine's `--kek-file` |
| Tools to use (`allowed_tools`) | Comma-separated tool names; empty = all tools |
| Who may use it (`access`) | All users, or the listed user ids |
| Call approval (`require_approval`) | Not needed, or always needed. The web UI has no approval screen: with "always needed" set `"approval": "wait"` in the tenant's tool policy and approve with `POST /v1/qml/approvals/{id}/approve` through the web UI's `/v1` with an administrator's personal key ([tools.md](tools.md)) |

**Check connection** connects now and shows how many tools the server offers. With several engines, pick the engine
at the top of the screen. Details of the API, approvals and policy are in [tools.md](tools.md).

## 9. Default tool policy

On start, and again while an engine does not answer, the web UI checks the engine's tool policy for its tenant.
When the tenant has **no stored policy**, the web UI puts one that allows the tool servers `weather` and `news` (or those
of the config key `tools`) and turns them on for requests that name no tools. It also allows the tools a request brings in its OpenAI `tools` field
(provider `client`, run by the client) and the engine's own tools (provider `qml`: read an attached file, search the
user's earlier chats); without these rules an OpenAI client through the web UI's `/v1` gets its tool calls refused.
A stored policy is never changed: a policy the web UI put before 2026-12-23 lacks the two rules, add them on the
engine ([tools.md](tools.md), section 5). This needs `auth` `gateway` (or
`none` with `--trust-identity-headers` in development), because the policy is written as the administrator.

To allow more tools, change the policy on the engine ([tools.md](tools.md), section 5).

- The chat screen has one switch, tools on or off. With tools on, a request names no tools, so the policy's
  `server_tools` decide which tools the model gets. A tool that is allowed but not in `server_tools` is not used from
  the chat screen: take a tool out of `server_tools` only when the web UI's users should not have it.
- `web` search adds the search site's time to every answer that searches: where one search takes 4 to 6 seconds, an
  answer that searches three or four times starts 15 to 20 seconds later. Set a search API key file
  (`QML_WEB_NAVER_KEY_FILE` or `QML_WEB_BRAVE_KEY_FILE`, [tools.md](tools.md)) where the free search pages are slow.
- A chat that searches and makes pictures uses many calls. When the call budget of a chat is used up, the model is told
  so and the answer shows the reason; a new chat starts a new count (`budget`, [tools.md](tools.md), section 5).

## 10. Screen language

The screens are in English by default, or in Korean (config key `lang`). Switch on the login screen or at the bottom of the left menu.
The choice is kept in the browser (`localStorage` key `qc.lang`: `en` or `ko`). The screens send it in the header
`X-QML-UI-Lang`; with `en` the web UI's error messages are in English.

## 11. What is stored where

| Data | Place |
|---|---|
| Accounts: id, role, state, times, password hash; API keys as SHA-256 hashes | `db` (SQLite file with mode 600, or PostgreSQL) |
| Chats, messages, attachments, made files, knowledge collections, conversation memory | The engine, per account (encrypted per chat when the user picks it and the engine has `--kek-file`) |
| Schedules, run records, notices, default engine, ids of made files; skills an account turned off (`prefs.skills_off`); the skills a chat started with; time and speed of a chat's last 1,000 answers (`answers`) | `var/users/<user>.json` |
| Skills: one row per skill (`ui_skill`) and per version (`ui_skill_version`) | `db` |
| Skill files, per version | `var/skills/<skill id>/<version>/` |
| Token and processing-time counts of relayed answers | `var/usage.json` |
| Login tokens | Memory only |

Back up `db` and `var/` together. What the engine stores is described in [storage.md](storage.md).

## 12. Behind HTTPS

The web UI itself speaks plain HTTP. When it is reached over a network, put it behind a reverse proxy that ends
HTTPS, and let the web UI listen on `127.0.0.1`:

| Part | Listens on | Reached by |
|---|---|---|
| Reverse proxy (HTTPS) | `0.0.0.0:443` | Browsers and OpenAI clients |
| Web UI | `127.0.0.1:8120` | The proxy only |
| `qml_serve` | `127.0.0.1:8080` | The web UI only |

- Pass the whole request and response through, without buffering, so that streamed answers (`text/event-stream`)
  arrive as they are made.
- Allow long requests: an answer with tools or a generated file can take minutes.
- Give clients the HTTPS address: `base_url = https://ui.example.com/v1`.
- A temporary tunnel address (one a tunnel tool gives without an account) changes whenever the tunnel process starts
  again. For an address that users keep, use your own domain or a named tunnel.

## 13. Limits

- Scheduled tasks run inside the web UI server, so they run only while it is up.
- Usage counts cover only requests that went through the web UI; GPU time is not reported by the engine.

## 14. Skills

A skill is a folder with a `SKILL.md` file in the Agent Skills format
([agentskills.io/specification](https://agentskills.io/specification)): a YAML frontmatter with `name` and
`description`, then Markdown instructions. A skill may also hold `scripts/`, `references/` and `assets/` folders.
Skills belong to the web UI, not to the engine: the engine receives them as an ordinary system message.

| Kind | Registered by | Seen by |
|---|---|---|
| Tenant skill | An administrator | Every account; on by default, each account may turn it off for itself |
| My skill | Any account (only administrators when `user_skills` is `false`) | Only that account |

**Register.** Open **Skills** and choose **Register a skill**. Give a `.zip` of the skill folder (5 MB at most) or
paste the text of a `SKILL.md`. The web UI checks:

- `name`: 1 to 64 lowercase letters, digits and `-`, without a leading or trailing `-` and without `--`. It must be
  the same as the folder name in the `.zip`.
- `description`: 1 to 1,024 characters. `compatibility`, when given: 500 characters at most. `metadata`: a list of
  `key: value` strings.
- The `.zip`: at most 100 files and 20 MB unpacked; `SKILL.md` at the top of the skill folder, 256 KB at most.
  Paths with `..`, absolute paths and symbolic links are refused. `__MACOSX/` entries are skipped.

Registering the same `name` again in the same place (the tenant, or the same account) makes a new version of that
skill. Earlier versions are kept and listed on the skill's page with their time, account and SHA-256.

**Scripts are not run.** Files under `scripts/` are stored and exported but never run: the web UI has no isolated
place to run them. The skill list marks such skills with **Scripts not run**, and the system message says so.

**What a chat receives.** When a new chat sends its first request, the web UI puts one system message in front:

```
You can use the following skills (Agent Skills). Each line is a skill's name and when to use it.
- report-style: Use when writing reports.
- pdf-notes: Use for notes from PDF files.
Files in the scripts/ folder of a skill cannot be run here.

# Skill: pdf-notes
(the SKILL.md text without its frontmatter)
```

- The list holds every skill that is on for the account: tenant skills first, then the account's own, each in
  name order.
- The **Skills N** button of a new chat opens the list. A skill ticked there goes in with its whole `SKILL.md` text.
- The engine keeps this system message for the whole session. Skills turned on or off later apply from the next new
  chat. The chat keeps the skill ids and versions it started with, and its **Skills N** button shows how many.
- Scheduled tasks receive the same list, without the `SKILL.md` texts.
- With no skill on, the request is exactly as without this feature.
- Requests of OpenAI clients with a `qck_` key are relayed unchanged: skills are not added to them.

**Other actions.** On a skill's page: **Export .zip** (the current version, under a folder named as the skill).
The owner or an administrator may **Suspend** a skill (off for every account until **Use again**) or **Delete** it
with every version. Removing an account removes its own skills; tenant skills stay.

API of these screens (login token):

| Call | What it does |
|---|---|
| `GET /api/skills` | `{skills, admin, upload}`: the skills the caller sees, each with `id`, `scope` (`tenant` or `user`), `name`, `description`, `version`, `state` (`active` or `disabled`), `enabled` (on for the caller), `files`, `scripts`, `size`, `sha256`, `can_edit` |
| `POST /api/skills` | `{scope, zip}` (a base64 `.zip`) or `{scope, text}` (the `SKILL.md` text); `scope` `tenant` (administrators) or `user` |
| `GET /api/skills/{id}` | The fields above, `file_list`, `skill_md`, `body` (without the frontmatter) and `versions` |
| `PATCH /api/skills/{id}` | `{enabled}`: on or off for the caller. `{state}`: owner or administrator |
| `DELETE /api/skills/{id}` | Owner or administrator |
| `GET /api/skills/{id}/export` | The `.zip` |

