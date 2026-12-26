<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Database interface

Programs reach the engine in two ways. Both use the same sessions, the same conversation memory (TAWT, RIG) and the same
stored KV state, so a session begun by one goes on by the other.

| Interface | How a program asks | Option |
|---|---|---|
| REST | HTTP, OpenAI-compatible ([api.md](api.md)) | `--interface rest` (default) |
| Database | A row in the store's own database: SQLite (`<store>/qml.db`), from SQL with the functions of `qml_udf.so`, or PostgreSQL (`--store-pg`), with `CALL qml_chat` | `--interface db` |
| Both | Either | `--interface rest,db` |

With `--interface db` the server opens no port. A video model has the HTTP interface only. Sections 1 to 4 are for the SQLite
store, section 5 for PostgreSQL.

## 1. Start

```bash
qml_serve --model M.gguf --store /data/st --interface rest,db
```

`qml_udf.so` is made by the same build (`ninja qml_serve qml_udf`). Put `qml_udf.conf` in its folder:

```
database = /data/st/qml.db
max_tokens = 1024
timeout_ms = 300000
think = off
```

| Name | Default | Meaning |
|---|---|---|
| `database` | required | The engine's `qml.db` |
| `tenant`, `user` | `local`, the OS account | Whose sessions these are. To go on with a session made over HTTP, name the same tenant and user |
| `max_tokens` | 1024 | Longest answer |
| `timeout_ms` | 300000 | How long a question waits, with `qml_chat_stream` for each next piece; its answer is then cancelled |
| `think` | the model's default | `on` or `off`: reasoning before the answer |

## 2. SQL functions

```sql
.load ./qml_udf
CREATE TEMP TABLE s AS SELECT qml_session_open() AS h;
SELECT qml_chat(h, 'My name is Kim. Remember it.') FROM s;
SELECT qml_chat(h, 'What is my name?', 50) FROM s;
SELECT qml_session_id(h) FROM s;
```

| Function | Result |
|---|---|
| `qml_session_open([session_id])` | A handle. With a session number, that session goes on |
| `qml_chat(handle, text [, max_tokens])` | The answer. The first one makes the session |
| `qml_chat_stream(handle, text [, max_tokens])` | A table: the answer in rows while it is made, column `text` |
| `qml_session_id(handle)` | The session number, to open it again later |
| `qml_session_close(handle)` | Closes the handle; the conversation stays in the store |
| `qml_session_delete(handle)` | Deletes the conversation |

`qml_chat` returns the whole answer. To show it while it is made, read `qml_chat_stream` row by row:

```sql
SELECT text FROM qml_chat_stream((SELECT h FROM s), 'Tell me about the sea.');
```

```python
for (text,) in db.execute("SELECT text FROM qml_chat_stream(?, ?)", (h, question)):
    print(text, end="", flush=True)
```

A row comes about every 50 ms and has the text made since the last one; together the rows are the answer, without its
reasoning. A statement that sorts or groups gets them only at the end. Python's `sqlite3` module hands over a row
when the next one has come, so its text is one row late. Closing the statement before the end cancels the answer. Until the end, other questions on the same handle
are refused.

Use the REST interface for images, tools and administration.

## 3. Without the functions

Any program that can write to `qml.db` can ask. In one transaction, insert a command and its question with the same number:

```sql
BEGIN IMMEDIATE;
INSERT INTO qml_control_cmd (target_pid, cmd_type, created_at) VALUES (0, 12, strftime('%s','now'));
INSERT INTO qml_request (cmd_id, tenant_id, user_id, session_id, text, max_tokens)
  VALUES (last_insert_rowid(), 'local', 'kim', '', 'Hello', 100);
COMMIT;
```

`qml_control_cmd.status` becomes 2 (done) or 3 (failed). Then read `session_id`, `reply` and `error` from `qml_request` and
delete the row. Deleting it earlier cancels the answer. Other columns: `temperature` (0), `think` (0 the model's default,
1 off, 2 on), `rig_off` (1 = this question without RIG), and the counts `n_prompt`, `n_generated`, `n_restored`,
`n_archived`, `n_injected`.

With `stream` = 1 the answer also comes in pieces while it is made: rows of `qml_request_part` (`cmd_id`, `seq` 1, 2, ..,
`text`). Read `status` first and then the rows after the last `seq` you have; when `status` was 2 or 3, those are the last
ones. The pieces go when the row of `qml_request` is deleted.

## 4. Access

The database interface has no key: whoever can write to `qml.db` can ask as any user named in the row. Give the file and its
folder to the accounts that may do so, and use the REST interface with authentication ([accounts.md](accounts.md)) for others.

## 5. PostgreSQL

```bash
qml_serve --model M.gguf --store /data/st --store-pg /run/postgresql:qml --interface rest,db
```

The database is on the engine's host (`SOCKET_DIR:DATABASE`, PostgreSQL 12 or later). Nothing is installed in the PostgreSQL
server: the engine makes the tables and procedures in the store's own schema. Its name is in the line the server prints:

```
qml_serve: M on the database qml (PostgreSQL), schema qml_0123456789abcdef (4 slots, ctx 32768)
```

Give each login that may ask these rights, once, as the account the engine connects with:

```sql
GRANT USAGE ON SCHEMA qml_0123456789abcdef TO kim;
SET search_path = qml_0123456789abcdef;
GRANT SELECT, DELETE, INSERT (session_id, text, max_tokens, temperature, think, rig_off, stream, kind) ON qml_request TO kim;
GRANT SELECT ON qml_request_part TO kim;
ALTER ROLE kim SET search_path = qml_0123456789abcdef;      -- as a superuser or a role that may change kim
```

Then, as `kim`:

```sql
CALL qml_chat('', 'My name is Kim. Remember it.');        -- one row: session, reply
CALL qml_chat('the session number', 'What is my name?', max_tokens => 50, think => false);
CALL qml_session_delete('the session number');
```

| Argument of `qml_chat` | Default | Meaning |
|---|---|---|
| `session` | | `''` = a new session; the result names it |
| `text` | | The question |
| `max_tokens` | 1024 | Longest answer |
| `think` | the model's default | `true` or `false`: reasoning before the answer |
| `timeout_ms` | 300000 | How long the call waits; the answer is then cancelled |

- The user is the PostgreSQL role (`current_user`), the tenant `local`. A role sees its own rows only and cannot ask as another
  one. To go on with a session made over HTTP, the HTTP user has the role's name and the tenant `local`.
- `CALL` commits, so it is refused inside an open transaction: set the driver to autocommit. A function (`SELECT qml_chat(..)`)
  is not possible for the same reason.
- A `CALL` that is cancelled, runs into `statement_timeout` or loses its connection cancels its answer.
- The question and the answer are deleted from `qml_request` when the call ends; the conversation is in the session.

To show an answer while it is made, insert the question with `stream` = 1 and read its pieces. The channel `qml_request` tells
when there is something new:

```python
import select, psycopg2
db = psycopg2.connect("dbname=qml"); db.autocommit = True; c = db.cursor()
c.execute("LISTEN qml_request")
c.execute("INSERT INTO qml_request (session_id, text, stream) VALUES ('', 'Tell me about the sea.', 1) RETURNING cmd_id")
n = c.fetchone()[0]; seq = 0; end = False
while not end:
    select.select([db], [], [], 1); db.poll(); db.notifies.clear()
    c.execute("SELECT session_id, reply IS NOT NULL OR error <> '', error FROM qml_request WHERE cmd_id = %s", (n,))
    session, end, error = c.fetchone()
    c.execute("SELECT seq, text FROM qml_request_part WHERE cmd_id = %s AND seq > %s ORDER BY seq", (n, seq))
    for seq, text in c.fetchall(): print(text, end="", flush=True)
c.execute("DELETE FROM qml_request WHERE cmd_id = %s", (n,))      # before the end: cancels the answer
```

A row put this way stays until the program deletes it. `cmd_id`, the user and the tenant are filled in; the other columns are
those of section 3.

## 6. Checks

`test/db_interface/run.py QML_SERVE QML_UDF_SO MODEL PORT [options]` runs both interfaces on one engine; with
`--store-pg SOCKET_DIR:DATABASE` among the options (an empty database), the PostgreSQL procedures.
