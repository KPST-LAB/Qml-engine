<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Identities and access

How `qml_serve` decides who sends a request and what that caller may do. The engine has no login screen and stores no
passwords. It only checks the identity that comes with each request. Accounts with passwords live in the web UI
([web-ui.md](web-ui.md)). The full reference is
[../qml-openapi.yaml](../qml-openapi.yaml).

## 1. Identity of a request

Every request carries an identity of four parts.

| Part | Meaning | When not given |
|---|---|---|
| tenant | An organisation or customer. Policies and limits are per tenant | The server's `--tenant` (default `default`) |
| user | A person or account inside the tenant. Chats, memory, files and costs are kept per user | `anonymous` |
| agent | An agent working for that user (optional) | None |
| role | `user`, `tenant`, `service` or `root` (section 5) | `user` |

`GET /v1/qml/me` returns the identity the server saw (`tenant`, `user`, `agent`, `role`), the mode that checked it
(`auth_used`) and what the caller may do (`can`).

## 2. Authentication modes

`--auth` picks one mode or a comma-separated list. The default is `key`.

| Mode | Request carries | File option | Use |
|---|---|---|---|
| `key` | `Authorization: Bearer <key>` | `--api-key-file` | One trusted backend, or development |
| `gateway` | `X-QML-*` identity headers signed with HMAC-SHA256 | `--gateway-secret-file` (or `--auth-file`) | A backend that manages user logins (for example the web UI) |
| `jwt` | `Authorization: Bearer <JWT>` | `--jwks-file` (or `--auth-file`), with `--jwt-issuer`, `--jwt-audience` | An identity provider that issues JWTs |

`--auth-file` names the file of the one non-key mode. When two non-key modes are on together, each needs its own file
option, or the server does not start.

### 2.1 Several modes together

Example: `--auth key,gateway --api-key-file keys.txt --gateway-secret-file gw.secret`.

The server picks one mode from the shape of each request. If that mode fails, it answers 401 and does not try another.

| Request shape | Mode tried |
|---|---|
| Has `X-QML-Signature` | gateway (`Authorization` is ignored) |
| `Authorization: Bearer` value that looks like a JWT | jwt |
| Any other `Authorization: Bearer` value | key |
| No credentials | None: 401 |

`/health`, `/health_generate`, `/openapi.yaml`, `/openapi.json` and `/docs` need no credentials.
`GET /v1/qml/props` lists the modes that are on in `auth_modes`.

## 3. Key mode: the API key file

```
qml_serve --model M.gguf --api-key-file keys.txt
```

Each line of the file is one key. `#` starts a comment line.

| Line form | Meaning |
|---|---|
| `KEY` | A user key. Tenant from `X-QML-Tenant`, or the default tenant |
| `TENANT KEY` | A user key bound to `TENANT` |
| `TENANT KEY ROLE` | A key fixed to `ROLE` (`user`, `tenant`, `service`, `root`) in `TENANT` |
| `* KEY service` / `* KEY root` | A `service` or `root` key not bound to a tenant |

Optional words anywhere on the line:

| Word | Meaning |
|---|---|
| `id=NAME` | A name for logs and error messages instead of the key |
| `expires=YYYY-MM-DD` | Refused from 00:00 UTC of that day |
| `expires=<unix seconds>` | Refused from that time |

Example:

```
# keys.txt — "#" starts a comment only at the start of a line
# user key, tenant from the header or the default
sk-example
# user key of tenant acme
acme sk-acme-user-example id=app1
# administrator of tenant acme
acme sk-acme-admin-example tenant id=adm1
* sk-ops-example root id=ops expires=2027-06-30
```

### 3.1 Creating and hashing keys

The engine has no endpoint that creates keys. The operator writes the file.

- Use a long random text as a key.
- The file may hold the SHA-256 of a key instead of the key: `sha256:<64 hex digits>`. Compute it with
  `printf %s "$KEY" | sha256sum | cut -d' ' -f1`. Clients still send the key itself.
- The server compares the SHA-256 of the received key with every line in constant time.
- Give the file to the server process only: owned by the service user, mode 600 (`chmod 600`). The engine does
  not check file modes of any key file; this is the operator's duty.

### 3.2 Expiry, revocation and rotation

| Action | How |
|---|---|
| Expire | Add `expires=` to the line. An expired key gets 401 `API key expired (id NAME)` |
| Revoke | Delete the line |
| Rotate | Add the new key line; add `expires=` to the old line for a change-over period |
| Apply | The server reads the file again within 10 seconds of a change. No restart |

At start a file with a format error, or a file that cannot be read, stops the server with the line number. While the
server runs, a file with a format error is not used: the previous keys stay in force and the error goes to the log.
Deleting the whole file also keeps the last keys; empty it instead to refuse every key.

### 3.3 What key mode trusts

- A key bound to a tenant fixes that tenant. A different `X-QML-Tenant` gets 403.
- `X-QML-User` and `X-QML-Agent` are **not verified**. The key holder can name any user. Keep keys on a backend, never
  in a browser or a mobile app.
- A role header above `user` gets 403, unless the key line fixes that role. A role key accepts only its own role in
  `X-QML-Role`.
- Key mode with no `--api-key-file` accepts every request. The server then refuses to start on an address other than
  loopback (`127.0.0.0/8`, `::1`, `localhost`).

### 3.4 `--trust-identity-headers` (development only)

**Development only. Do not use in production.** In key mode it takes the role from `X-QML-Role` without checks, so any
caller (any key holder, when a key file is set) can claim `root`. On an address other than loopback the server logs a warning at start.

## 4. Gateway mode

The backend that knows the user signs the identity for each request. Only the backend and the engine hold the secret.

```
qml_serve --model M.gguf --auth gateway --gateway-secret-file gw.secret
```

The secret file holds at least 32 bytes (spaces and line ends trimmed), for example `openssl rand -hex 32 > gw.secret
&& chmod 600 gw.secret`; a shorter or missing file stops the start. The engine reads it at start only: to change it,
replace the file and restart `qml_serve` (the web UI reads the new file at once, so its requests fail until the restart).

| Header | Value |
|---|---|
| `X-QML-Tenant`, `X-QML-User`, `X-QML-Agent`, `X-QML-Role` | The identity. Agent and role may be empty (role then `user`) |
| `X-QML-Auth-Time` | Unix seconds. Must be within 60 seconds of the server clock |
| `X-QML-Signature` | Lower-case hex HMAC-SHA256(secret, text) |

The signed text is seven lines joined by one `\n`, with no `\n` at the end:
`method`, `uri`, `tenant`, `user`, `agent`, `role`, `time`. The `uri` is the request target exactly as sent, path and
query (for example `/v1/qml/sessions?limit=20`).

```python
import hmac, hashlib, time, requests

SECRET = open("gw.secret", "rb").read().strip()

def call(method, uri, tenant, user, body=None, agent="", role=""):
    t = str(int(time.time()))
    text = "\n".join([method, uri, tenant, user, agent, role, t]).encode()
    h = {"X-QML-Tenant": tenant, "X-QML-User": user, "X-QML-Agent": agent, "X-QML-Role": role,
         "X-QML-Auth-Time": t, "X-QML-Signature": hmac.new(SECRET, text, hashlib.sha256).hexdigest()}
    return requests.request(method, "http://localhost:8080" + uri, headers=h, json=body)

print(call("GET", "/v1/qml/me", "acme", "alice").json())
```

## 5. JWT mode

| Item | Rule |
|---|---|
| Header | `Authorization: Bearer <JWT>` |
| Keys | A JWKS file (`--jwks-file`, or `--auth-file` when jwt is the only non-key mode). Replace the file and restart to update |
| Algorithms | RS256, ES256, EdDSA (Ed25519), HS256. `none` is refused |
| Time | `exp` required, `nbf` checked when present, 60 seconds of clock skew |
| Issuer, audience | Checked when `--jwt-issuer` / `--jwt-audience` are given |
| Claims | `tenant` (required), `sub` = user (required), `agent` (optional), `role` (default `user`) |

In JWT mode identity headers such as `X-QML-Tenant` are ignored. This is the only mode a browser may use directly
(with `--cors-origin`).

## 6. Roles

| Role | Scope | May do |
|---|---|---|
| `user` | Own user | Chat, own sessions, files, memory, tools the policy allows |
| `tenant` | One tenant | Tenant administrator: tenant policy, tool policy, reference data, remote MCP connections, approvals; read, export and delete other users' sessions of the tenant |
| `service` | Per key or token | Programs: operations, load and logs; may continue a session on a user's behalf |
| `root` | All tenants | Operator: everything a tenant administrator may do, in every tenant, and server operations |

- Administrators may read, export and delete another user's session but may not add a turn to it (403). Reading
  someone else's chat needs `?reason=` and leaves an audit record.
- `can` in `GET /v1/qml/me` (`manage_tenant`, `manage_all`, `knowledge_system`, `knowledge_task`, `operations`) tells
  an app which menus to show.

### 6.1 Tenant administration endpoints

| Path | Use |
|---|---|
| `GET`/`PUT /v1/qml/tenants/{tenant}/policy` | Limits and options of the tenant: `max_sessions`, `max_resident_slots`, `max_ctx`, `max_rps`, `max_tokens`, `max_n`, `max_store_bytes`, `share_scope`, and others. `PUT` changes only the fields sent. 0 = no limit |
| `GET /v1/qml/tenants/{tenant}/telemetry` | Tenant counters |
| `GET`/`PUT`/`DELETE /v1/qml/tenants/{tenant}/tools` | Tool policy (allow, approve, deny). See [tools.md](tools.md) |
| `/v1/qml/approvals` | Tool calls waiting for approval |
| `/v1/qml/mcp-connections` | Remote MCP servers of the tenant (`?tenant=` for root) |

Allowed for the administrator of that tenant and for `root`. Global sharing (`share_scope: global`) needs `root`.

## 7. Choosing a setup

| Situation | Setup |
|---|---|
| One person on one machine | `qml_serve` alone on `127.0.0.1`, key mode; any key text works without a key file |
| One trusted backend program | `--api-key-file` with one key; the backend sends `X-QML-User` |
| Many users through the web UI | `--auth gateway --gateway-secret-file F` on `127.0.0.1`; the web UI signs each user's identity |
| A company identity provider | `--auth jwt --jwks-file F --jwt-issuer ISS --jwt-audience AUD` |
| Gateway users plus test or operator tools | `--auth key,gateway` with both files |

## 8. The web UI

The web UI (`ui/`) holds the accounts. See [web-ui.md](web-ui.md) for installation and screens.

| Item | How it works |
|---|---|
| Accounts | Sign-up and password login in the web UI. Passwords are kept as PBKDF2-SHA256 hashes in the web UI's database, never in the engine |
| Sign-up | `signup` in its `config.json`: `approve` (default, an administrator approves), `open`, or `off` |
| Administrators | Web UI role `admin`. The first start creates the account `admin` with a temporary password printed once in the log |
| Personal API keys | `qck_...` keys made on the web UI's key screen (`POST /api/keys`). The key text is shown once; the web UI keeps only its SHA-256. `DELETE /api/keys/{id}` revokes it |
| Use with OpenAI clients | `base_url=http://WEB-UI/v1`, `api_key=qck_...`. The web UI relays `/v1/*` to the engine as that account |
| Identity to the engine | With engine `auth` `gateway`, the web UI signs `X-QML-Tenant`, `X-QML-User`, `X-QML-Role` per request (section 4). Its tenant is `tenant` in `config.json`. Its administrators reach the engine as role `tenant`, other accounts as `user` |
| Engine access | Run the engine on `127.0.0.1` so that only the web UI reaches it, and keep the gateway secret out of version control |

The engine setting `auth: none` in the web UI's `config.json` is for development engines started with
`--trust-identity-headers` only.

## 9. Encryption keys

Session encryption keys (`--kek-file` and related options) are covered in [security.md](security.md).
