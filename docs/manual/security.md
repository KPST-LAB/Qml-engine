<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Security

What the engine protects, the options that turn each function on, and how the functions were checked. Identities, keys
and roles are in [accounts.md](accounts.md); where the stored data lives is in [storage.md](storage.md).

## 1. Session state is user data

Stored KV is user data, not a performance cache. The owner (tenant, user, session) is part of the address of every
piece of session state. The token log is the record of a conversation; KV is a verified copy derived from it, and a
segment is used only when its owner, model fingerprint, geometry, token digest and session version match. A user reads
and continues only their own sessions; a tenant administrator may read a session of the tenant (a read of someone
else's chat needs `?reason=` and leaves an audit record) but cannot add a turn to it.

## 2. Access control

| Check | Result |
|---|---|
| No key, or a wrong key | 401 |
| Another user's session (read, continue, delete, list) | 403 |
| A session of another tenant, also for a tenant administrator | 403 |
| A role header above the caller's own role, a key bound to one tenant used with another tenant's header | 403 |
| Policy reads and writes by a user, key rotation by a tenant administrator | 403 |
| `GET /v1/qml/monitor` by a user | 403 (tenant administrator, service and root: 200) |

A refusal names its reason (`QML_ERR_DENIED: a session of another user`, `... of another tenant`) and never the
details of another request. Authentication modes (`--auth key`, `gateway`, `jwt`) are in [accounts.md](accounts.md).

## 3. Encryption of stored sessions

| Item | What the engine does |
|---|---|
| Turning it on | Per session: the header `X-QML-Encrypt: 1` on the request that creates the session; per tenant for attachments: the tenant policy `encrypt_at_rest` |
| Key of the server | `--kek-file F` (32 bytes or 64 hex digits; make it with `openssl rand -hex 32 > /etc/qml/kek && chmod 600 /etc/qml/kek`, keep it outside the store and back it up: losing it loses the encrypted sessions and the MCP connection keys), or a PKCS#11 HSM (`--kek-pkcs11-module`, `--kek-pkcs11-token`, `--kek-pkcs11-pin-file`, `--kek-pkcs11-key`, `--kek-wrapped-file`) |
| Data keys | Each encrypted session has its own data key (DEK), stored only wrapped by the server key (AES-256-GCM, the owner as associated data) |
| Payload | AES-256-GCM chunks; the associated data binds each chunk to its owner, session version, segment and position |
| Wrong or missing server key | A server started with another key answers 403 for the encrypted sessions; a server without a key answers 409; plain sessions work in both |
| Deleting | Deleting an encrypted session deletes its wrapped data key: the stored chunks can no longer be opened (crypto-erasure) |
| Key rotation | With a PKCS#11 HSM: `POST /v1/qml/kek/rewrap` (root) wraps every data key again with the current server key; the stored data is not rewritten. A `--kek-file` holds one key and cannot be rotated in place: replacing the file makes the earlier encrypted sessions answer 403 and the sealed MCP keys unreadable. With an HSM, put the new wrapped line first and keep the old lines (a removed line makes every session of that key unreadable) |
| Remote MCP connection keys | Sealed with the server key in the store; the API shows only `"set"`; a server without a key refuses a connection that carries a key |

Encrypted sessions are not copied into the host-memory KV tier, and their images are kept out of core dumps.

## 4. Integrity and rollback

| Function | Option | What it detects |
|---|---|---|
| Segment MAC of plain sessions | with `--kek-file` (AES-256 GMAC per 4 MiB chunk, the key derived from the server key); without a key only CRC-32C | a changed byte or a swapped chunk in a stored segment (the segment is not used; the session is recomputed from the token log) |
| State anchor | with `--kek-file` (`--anchor-file F` to keep it on another volume) | a store rolled back to an older copy: the anchor is kept as `.bad`, an error and an audit record are written |
| Audit chain | always | a changed or removed audit record (hash chain) |
| Logits check | always | NaN or +inf in the logits: the token is not drawn, the request fails and the session continues from its token log |

## 5. Deleting data

| Store | After a session is deleted |
|---|---|
| LMDB payload | The session's file is removed |
| SQLite meta | Rows are removed with `PRAGMA secure_delete = ON`: the bytes are overwritten |
| PostgreSQL meta | Rows are removed, but PostgreSQL keeps the old row versions in its heap files until `VACUUM` and in `pg_wal` until the WAL segment is reused |

With PostgreSQL, use encrypted sessions for data that must not stay on disk after deletion, or run `VACUUM` and
`CHECKPOINT` after deletions and size the WAL retention accordingly. Encrypted sessions leave no readable text in any
of the stores.

## 6. Tools

Server tools run only under a tenant tool policy (without a policy, `server_tools` is refused with 403), except in the
one-user local mode ([tools.md](tools.md) section 4). Requests that
name their own MCP server are refused unless the policy sets `request_mcp` to `allow`, and then only for `https://`
public hosts. Capability tokens of tool calls are single-use, also across restarts. See [tools.md](tools.md).

## 7. How it was checked (2026-12-16)

The same scripts ran on every device with the SQLite + LMDB and PostgreSQL + LMDB stores:

| Device | Checks |
|---|---|
| NVIDIA B200, NVIDIA H200, RTX A6000 | encryption flow (restart with the key, another key, no key, deletion), stored files searched for the session text (LMDB, SQLite with its WAL, the PostgreSQL data directory and `pg_wal`), wrapped data keys opened by an independent AES-GCM implementation, access-control requests, rollback and MAC tests, account checks (33 of 33) |
| RTX 4090, RTX 4070 Laptop, Jetson AGX Orin | encryption flow and AEAD tests on the SQLite store |
| RTX 4090 host (CPU) | parser fuzzing: JSON, authentication, extraction, QSF, QKVF, GGUF, grammar: no crash, leak or timeout |

No encrypted session text was found in any file at any step.
