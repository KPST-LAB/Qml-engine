<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Session store

What `qml_serve` keeps on disk, where it keeps it, and how to size, back up, move and clean it. Every conversation is a
server-side session: its token log and its computed KV state are stored, so a session continues after a restart without
the client sending the history again.

Starting the server: [install.md](install.md). The session and control API: [api.md](api.md). Conversation memory (TAWT, RIG):
[memory.md](memory.md). A video model server keeps no store ([generation.md](generation.md)).

## 1. Choosing the store

| Option | Default | Meaning |
|---|---|---|
| `--store DIR` | required (not for a video model) | The store directory. Session metadata in SQLite, KV payload in LMDB |
| `--store-pg SOCKET_DIR:DATABASE` | SQLite | Session metadata in PostgreSQL (Unix socket directory and database name). The KV payload stays in LMDB under `--store`. Questions by SQL: [db-interface.md](db-interface.md) section 5 |

| Store kind | Metadata | KV payload | Library |
|---|---|---|---|
| Local (default) | SQLite (`qml.db`, WAL mode, durable commits) | LMDB under `blob/` | `libqml_store_sqlite.so`, `libqml_store_lmdb.so` |
| PostgreSQL | PostgreSQL schema `qml_` + a hash of the store directory path | LMDB under `blob/` | `libqml_store_pg.so` (built only when CMake finds PostgreSQL) |

- Put the store directory on a local disk. SQLite and LMDB on a network file system take a file lock over the network
  for every read, and requests slow down by orders of magnitude.
- With `--store-pg`, each store directory has its own schema in the database. Several stores can share one database
  without mixing. Because the schema name comes from the directory path, a store moved to another path finds a new,
  empty schema (section 7).

## 2. Files in the store directory

| Path | Content |
|---|---|
| `qml.db` (+ `qml.db-wal`, `qml.db-shm`) | Metadata (section 3). Not used with `--store-pg` |
| `blob/<16 hex>.mdb` (+ `-lock`) | One LMDB file per session: its stored KV segments. The name is a hash of the session identity |
| `attachments/`, `attachments.db` | Files attached to chats (uploads, images and files in messages, files made by tools) and their extracted text |
| `knowledge.db` | Reference data: collections and records (knowledge API) |
| `shared_sessions.db` | Shared sessions: members and posted records |
| `tool_cap.key`, `tool_cap.key.nonces` | Key of the tool gateway's capability tokens and the used ones (mode 600, made at the first start). Kept so call ids stay valid across restarts; deleting them makes outstanding call ids invalid. If the store folder cannot be written at start, the tool gateway is off (a warning in the log) and requests with tools are refused |
| `qsf/<16 hex>.qsf` | Session snapshots made by the control command `export_qsf` (section 6) |
| `state.anchor` | Only with `--kek-file` (its place can be set with `--anchor-file`) |

Work records of `--train-expert-dir` are kept in that folder (`train_expert.db`), not in the store.

## 3. What is kept per session

A session is identified by tenant, user, agent and session id.

| Kept | Where | Notes |
|---|---|---|
| Session record | `qml.db` | Owner, version, context state, tokenizer fingerprint, RIG policy |
| Token log | `qml.db` | Every token with its turn number and role. This is the source of truth: all other state can be computed again from it |
| Archive | `qml.db` | Turns moved out of the context by TAWT, verbatim |
| Memory index | `qml.db` | RIG embedding vectors of the session's turns and archived turns |
| Image rows | `qml.db` | Places of images and video frames in the session's rows |
| Chat title | `qml.db` | Set by the client or taken from the first question |
| Conversation key | `qml.db` | Maps a standard client's message history to its session, so clients that send the whole history continue the same session |
| Usage and cost | `qml.db` | Token counts and GPU seconds (`GET /v1/qml/sessions/{id}/cost`) |
| KV segments | `blob/` | The computed KV in 256-position blocks: checkpoint and delta segments of a chain |
| Attachments | `attachments/` | Per user and chat, see [api.md](api.md) |

Tenant records are kept too: tenant policies (limits, sharing, encryption option), tenant documents such as the tool
policy, the audit chain and control commands.

Stored KV is checked when it is read: it must belong to the requesting session and version, and match the model and the
token log. A piece that does not match is not used. The state is then computed again from the token log.

## 4. Stored KV precision

| Option | Default | Meaning |
|---|---|---|
| `--kv-store raw\|int8` | `raw` | `raw`: stored as computed; a restore gives the same bits. `int8`: int8 with a scale per head, about half the bytes; restored values differ slightly |
| `--kv-dtype f16\|int8` | `f16` | KV rows on the GPU. `int8`: one byte per value and a scale per head, about 0.56 of the KV memory; values differ slightly from f16, so check the answers of the model in use |

`--kv-dtype int8` has conditions. It needs an sm90 GPU, a model with head width 128, at most 8 KV heads and plain
attention layers, `--batch-invariant off` and `--kv-store raw`. Other combinations are refused at start.

## 5. Restart and restore

- After a restart, sessions continue from the store. The client sends the next turn with the same session (or, for a
  standard client, the same message history). The server restores the session on its first request.
- A restore reads the stored KV segments, or computes the state again from the token log.

| Option | Default | Meaning |
|---|---|---|
| `--restore-cost on\|off` | `on` | When reading the stored KV would be slower than the measured prefill, the session is computed from the token log instead |
| `--restore-min-ms N` | `150` | A session the measured prefill computes within N ms keeps no KV in the store (only its token log). `0`: every session keeps its KV |
| `--store-budget-mb N` | `0` | The stored KV of all sessions together at most N MiB (section 6). `0`: no limit |

- A different model with the same tokenizer: stored KV does not match and is not used. Sessions are computed again from
  their token logs.
- A different tokenizer: the session is refused (`session ... was written under another tokenizer`). Its token log is not
  read under another vocabulary.
- A session longer than the server's `--ctx` is refused.
- The token log is written with a durable commit. If the KV payload cannot be written (disk or file full), the new
  segment is dropped and the session falls back to its token log. No conversation state is lost.

## 6. Disk space

| What grows | Guidance |
|---|---|
| KV segments | With `--kv-store raw`, as large as the session's KV on the GPU. `--kv-store int8` halves it |
| One session file | Its LMDB map starts at 64 MiB and doubles as needed, up to 64 GiB |
| Short sessions | With `--restore-min-ms` (default 150 ms) they keep no KV, only the token log |
| Token log, archive, memory index | Small compared with the KV: token ids and one vector per indexed turn |
| Attachments | The files as uploaded, plus their extracted text |

- When the KV store is full, the KV chains of idle sessions are evicted first, least recently used first. Evicted
  sessions are computed from their token logs on the next request.
- `--store-budget-mb N` sets that limit in advance: when a new KV segment would take the stored KV past N MiB, the KV
  of the sessions used least recently (never one with a request running) is removed and their session files deleted. Their
  token log, archive, memory index and keys (encrypted sessions) stay, so no conversation is lost; such a session's next
  request computes its state again from the token log (a slower first reply, as with `--restore-cost`). Without the option
  (`0`) the stored KV grows with the sessions kept (B200, Mistral 5 Flash, 150 new sessions an hour: about 7 GB an hour).
- The tenant policy's `max_store_bytes` counts the same stored KV per tenant and refuses new sessions of a tenant past it
  (429). The budget is for the whole store and removes old KV instead of refusing; a tenant past `max_store_bytes` is
  below it again once its old sessions' KV is removed. The budget picks the least recently used sessions of any tenant.
- Per-tenant limits are set in the tenant policy (`PUT /v1/qml/tenants/{t}/policy`): `max_store_bytes`,
  `max_sessions`, `max_attach_bytes`, `max_attach_bytes_user`. `0` means no limit. Requests beyond a limit answer 429.
- Control commands help keep the store small (`POST /v1/qml/control`, see section 8):

| Command | Effect |
|---|---|
| `compact` | Turns the session's segment chain into one checkpoint. The older segments become stale |
| `sweep_blobs` | Frees stale segments (service or root caller) |
| `purge_cache` | Moves the session out of GPU memory; its state is written to the store first |

## 7. Backup and moving a store

Whole store:

- Stop the server (SIGINT or SIGTERM), then copy the whole store directory, including the `-wal` and `-shm` files of
  `qml.db`, `blob/`, the attachment and other database files, and `tool_cap.key`.
- With `--store-pg`, back up the PostgreSQL schema of the store as well.
- Start the server on the copy with the same model. Sessions continue (section 5).
- Moving with `--store-pg`: the schema name comes from the store directory path. Keep the same path, or the server
  starts on a new, empty schema.

One session:

| Way | How |
|---|---|
| Conversation record | `GET /v1/qml/sessions/{id}/export` (format `qml-turns-1`). Load it into a new session with `POST /v1/qml/import` (no generation; the state is computed when the session is used) |
| Snapshot | Control command `export_qsf` writes `qsf/<hash>.qsf` with the KV. `import_qsf` loads it (into `dest_session_id` when given). `restore` returns the session to its snapshot. Snapshots are tied to the model and tokenizer they were made with |
| Persist now | `backup_now` writes every token not yet in a segment |
| Copy | `copy_session` with `dest_session_id` |
| Hand over | `migrate` writes the session and releases it, so another server process on the same store takes it |

## 8. Deleting a user's data

| Data | How |
|---|---|
| A whole conversation | `DELETE /v1/qml/sessions/{id}`: KV, segments, token log, memory rows and keys. Answers 202 with `cmd_id`; poll `GET /v1/qml/control/{cmd_id}` until `done` |
| Some turns | `POST /v1/qml/sessions/{id}/forget` with `{"turns": [...]}` or `{"messages": ["t12.0", ...]}`. The exchanges leave the token log, the archive and the memory rows; the KV is computed again from that point |
| Attachments | `DELETE /v1/qml/attachments/{id}`. Attachments are not removed with a session |
| Reference data | Knowledge API: remove records or collections ([api.md](api.md)) |
| Shared session records | `DELETE /v1/qml/shared-sessions/{id}`, or remove a member |

- A user may delete their own sessions. A tenant administrator lists a user's sessions with
  `GET /v1/qml/sessions?user=...` and deletes them one by one. Root uses `?tenant=`.
- There is no single call that removes every record of a user.
- Usage and cost records stay after a session is deleted.
- The same deletion is available as the control command `delete` with `session_id`.

Control command example:

```bash
curl -s -X POST $URL/v1/qml/control -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"command": "delete", "session_id": "17"}'
curl -s $URL/v1/qml/control/42 -H "Authorization: Bearer $KEY"
```

The status is `pending`, `claimed`, `done` or `failed` (with `error`). A user may run only `delete` on their own
sessions. The other commands need a tenant administrator of the session's tenant; `sweep_blobs` needs a service or root
caller.

## 9. Encryption

Optional per-session encryption with a key-encryption key file (`--kek-file`) or a PKCS#11 HSM: see
[security.md](security.md), which also says what each store keeps after a deletion.
