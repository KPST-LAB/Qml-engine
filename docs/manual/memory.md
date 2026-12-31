<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Conversation memory

How `qml_serve` keeps conversations: every conversation is a session owned by a user, its KV is stored, a conversation
longer than the context keeps going (TAWT), and turns that left the context can come back when a later question needs
them (RIG). All of this is on by default and needs no change in OpenAI clients.

The session store itself (folders, PostgreSQL metadata, encryption) is in [storage.md](storage.md). The request and
session API are in [api.md](api.md). The basic use and every option are in [install.md](install.md) (sections 5 and 8).

## 1. Parts

| Part | What it does | Main options |
|---|---|---|
| Sessions | One conversation = one session, owned by a tenant, a user and an agent | `--store`, `--slots` |
| Stored KV | A session's KV is written to the store; a session that left the GPU is restored from it | `--kv-store`, `--restore-cost`, `--restore-min-ms` |
| TAWT | When a conversation would pass the context, the front of its history is moved to the archive and the conversation goes on | `--ctx`, `--window`, `--tawt-*` |
| RIG | Every finished turn is indexed; for a new question, matching archived turns are put back in front of it | `--embed-model`, `--rig-*` |

## 2. Sessions

### 2.1 Owner

Each session belongs to `tenant :: user :: agent`. Conversation lists, memory and reference data are kept apart by user.

| Header | Default | Meaning |
|---|---|---|
| `X-QML-User` | `anonymous` | the application's user id |
| `X-QML-Tenant` | `default` (or `--tenant`) | tenant; a key bound to a tenant fixes it |
| `X-QML-Agent` | none | separates agents of one user |

With `--auth jwt` or `--auth gateway` the identity comes from the token or the signed headers instead
(see [api.md](api.md)).

### 2.2 How a request finds its session

| Client style | What it sends | How the session is found |
|---|---|---|
| Standard OpenAI client | the whole message list every time | by a hash of the earlier messages: the session that holds that conversation goes on, and only the new turn is computed. Clients with several chats should send `chat_id` (or `X-QML-Chat-Id`), so that two chats that start the same way stay apart |
| QML client | `session_id` (or `X-QML-Session`) and only the new message | that session goes on |

Every reply carries the session number in the `X-QML-Session` response header and in the `qml` object of the body.

`--conv-branch on` (default `off`) handles standard clients that send a helper request whose messages are where a
session stood earlier: that request reads the stored KV up to that point into a new session instead of computing the
history again.

### 2.3 Session API

| Method and path | Purpose |
|---|---|
| `GET /v1/qml/sessions` | the caller's conversations, latest first |
| `GET /v1/qml/sessions/{id}` | one session's information |
| `PUT /v1/qml/sessions/{id}` | title, and the session's RIG policy (section 5.3) |
| `GET /v1/qml/sessions/{id}/export` | the conversation (`qml-turns-1`) |
| `POST /v1/qml/sessions/{id}/forget` | remove exchanges from the token log, the archive and the RIG index; the KV is recomputed from there |
| `DELETE /v1/qml/sessions/{id}` | delete the session: KV, segments, token log, RIG rows, keys |

## 3. Stored KV

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--store` | `DIR` | required | the session store (SQLite metadata and LMDB payload) |
| `--slots` | `N` | `4` | sessions resident on the GPU at once |
| `--kv-store` | `raw` / `int8` | `raw` | stored session KV: `raw` = as computed (restores bit-identical); `int8` = int8 with a scale per head, about half the bytes, restored values differ slightly |
| `--restore-cost` | `on` / `off` | `on` | a restore that would read stored KV slower than the measured prefill computes the session from the token log instead |
| `--restore-min-ms` | `N` | `150` | no stored KV for a session the measured prefill computes within N ms; `0` = every session keeps its KV |
| `--store-budget-mb` | `N` | `0` | stored session KV at most N MiB (the oldest unused sessions' KV is removed first, their token log kept); `0` = no limit |

When the GPU needs room, a session without a running request leaves the KV pool. Its next request restores it from the
store (or recomputes it from the token log, as above). The `qml` object of the reply shows `resident`,
`restored_tokens` and `restore_ms`.

## 4. Long conversations: TAWT

### 4.1 When the history is archived

The context of a session is `--ctx`, by default the model's trained length. TAWT moves the front of the history to the
archive when:

1. a new turn would pass the window (`--window`, by default the context), or
2. the KV pool cannot hold the turn even after idle sessions were moved out of the pool.

### 4.2 What is cut

- The system prefix stays.
- A tail of recent history stays. It starts at a turn boundary and is at most `--tawt-keep` tokens (default: half the
  window), leaving room for the new turn and the answer. When the last exchange alone is longer than that, it stays
  whole if it fits the window beside the new turn and 128 tokens: an answer that needs more goes on (below), and the
  exchange leaves then. A last answer that fills most of the window is therefore in the context for the next question,
  and in the archive for the ones after it.
- Everything between the prefix and the tail goes to the archive. It stays in the store: the RIG index and the
  `export` API still have it.
- On the GPU the tail moves down to the end of the prefix, with its positions shifted, so the session does not restart.

Repair (`--tawt-repair-first 1`, default): the kept tail still carries what it read from the cut middle. The engine
recomputes the tail in place before the next turn, so the turn answers from a repaired tail.

Archive first (`--tawt-archive-first 1`, default): a session that is about to cross the window is archived right after
its turn, before the next request comes, so the next request does not wait for the cut. The reasoning of the last answer,
which leaves the context at the next turn anyway, is not counted. When no exchange could stay, nothing is cut yet: the
next turn decides with its real length.

Answer ahead: the next turn takes the reasoning off the last answer, and the rows of the answer after it are computed again.
When that would take more than half a second at the measured prefill speed, the engine computes them while no request is
running, in passes of about one second (at least 256 rows), so that a request that comes meanwhile waits for one pass. The
next turn uses them when it writes the same rows, otherwise it computes its own. The stored session does not change.

An answer that reaches the end of the context goes on. The engine makes room while the answer is written, without a
request from the client:

1. When the answer proper has begun, its finished reasoning leaves the context. The client has received it already, and it
   leaves at the next turn anyway.
2. When that is not enough, the turns before the question go to the archive, the older ones first. The exchange right before
   the question goes only when nothing else is left, because the question may be about it. The question itself stays.
3. A reasoning that comes within an eighth of the window of the end is closed when no turn before that last exchange is left to
   archive, so that the rest of the context holds an answer. A model that was still working the answer out can then
   give a wrong or partial answer with `finish_reason` `stop`: give reasoning models and pictures a larger `--ctx`.

An answer that starts near the end of the context is left alone until it has used most of its room: a short answer ends by
itself and nothing moves.

The rows that moved are computed again beside the other requests: the stream pauses once (seconds on a large model) and
continues where it stopped. An answer still ends with `finish_reason` `length` when it does not fit the context by
itself, when the request's own `max_tokens` is reached, or with `--window 0`. Requests with `n` above 1 and requests without a
session are not extended.

The reply's `qml.archived_tokens` gives the tokens moved to the archive before that turn. Log lines:

| Log line | Meaning |
|---|---|
| `TAWT: KV pool holds N tokens for <session> (…): history archived` | archived because the pool was short |
| `TAWT archive first: session <id> A -> B rows, repair before its next turn` | archive-first step done |
| `session <id>: room made for its answer: A -> B rows (…), C computed again` | an answer reached the end of the context and goes on |
| `session <id>: reasoning closed N tokens before the end of the context` | a reasoning that would have filled the context was closed |
| `session <id>: N rows of its last answer computed ahead of the next turn` | the next question of this session does not wait for them |
| `TAWT: new session <id> from N rows of history: A archived, K kept with the last message` | a long history sent at once was archived on arrival |

With `--window 0`, TAWT is off: a conversation that outgrows the context gets an error (`context_length_exceeded`).

### 4.3 TAWT options

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--ctx` | `N` | the model's trained length | context length of a session |
| `--window` | `N` | at `--ctx`, and when KV memory runs short | archive past N tokens; `0` = TAWT off |
| `--tawt-keep` | `N` | `0` (half the window) | tokens of history kept in the context after archiving |
| `--tawt-repair-first` | `0` / `1` | `1` | repair the kept tail before the turn |
| `--tawt-archive-first` | `0` / `1` | `1` | archive a session about to cross the window after its turn, before the next one (needs `--tawt-repair-first 1`) |

The `--tawt-*` options do nothing with `--window 0`; the server prints a warning.

## 5. Recalling archived turns: RIG

### 5.1 Index

Every finished turn becomes one row of the RIG index: the user text and the answer, with an embedding vector from the
embedding model and a word form for BM25. Turns of encrypted sessions are not indexed. Copies of turns that RIG put
back in are not indexed again.

The embedding model is `bge-m3-f16.gguf` in the model's folder, or the file named by `--embed-model`. Without it, RIG is
off and the start-up log says so:

```
qml_serve: no embedding model (bge-m3-f16.gguf next to the model or --embed-model): RIG (conversation memory search) is off
```

### 5.2 Search for a new question

1. Candidates: rows of the same chat (`--rig-scope chat`, default) or of all the user's chats (`--rig-scope user`).
   With `chat`, the model can still search the user's other chats with the server tool `qml__search_chats`.
   Each row it finds starts with its place, `[chat ID turn N]`. The server tool `qml__read_chat` reads the full text of
   the turns there and around them. A request gets it only by its own name:
   `"server_tools": ["qml__search_chats", "qml__read_chat"]`.
2. Rows still in the session's context are not candidates: the model has them already. One exception
   (`--rig-live-fact on`, default): when the question has an identifier (a word with a digit, such as `P-107`) and its best
   match is a turn still in the context, that turn alone goes in again in front of the question, unless it is the last
   exchange. In a long context with many similar facts, a model otherwise often answers with another one's value.
3. Two ranks: cosine similarity of the embeddings, and BM25 of the question's words. They are fused by reciprocal rank.
4. Identifier filter: when the question has identifiers (words with a digit, such as `P-107`) and some rows have them,
   rows without them are left out.
5. Relevance threshold: each user's threshold is measured against unrelated questions; rows below it are left out.
6. A row whose user text is the new question's text is skipped. Rows put in a few turns ago are skipped, except the
   best match.
7. At most `--rig-k` rows (default 3) and `--rig-budget` tokens (default 1024) are taken, in rank order.

### 5.3 What goes in

The chosen turns go in as they were, user and assistant, oldest first, between the history and the new
question. No header, mark or instruction is added. A recalled turn longer than `--rig-budget` follows `--rig-long-turn`:
left out (`skip`), its budget-sized part that shares the most with the question (`part`, default), or whole when the
window has room (`whole`).

The reply's `qml.injected_tokens` gives the tokens RIG put in.

### 5.4 When RIG runs

By default RIG searches on every turn. It can be limited at four levels:

| Level | How | Effect |
|---|---|---|
| Request | `"rig": false` in the chat request | no recall for this turn |
| Chat | `PUT /v1/qml/knowledge/settings` with `chat_id` and `"rig": false` | no recall in that chat |
| Session | `PUT /v1/qml/sessions/{id}` with `{"rig": {"mode": …, "match": […]}}` | `server` (default: the server setting), `every_turn`, `on_match` (only turns whose user text contains one of up to 16 words, case ignored), `off` |
| Tenant | tenant policy `retrieval_enabled: false` (`/v1/qml/tenants/{tenant}/policy`) | no recall and no index for the tenant |

`recall_range` in a request (`{from_ms, to_ms, budget?}`, with a `session_id`) puts in the exchanges of that session
from a time range, oldest first, before RIG. It needs the embedding model and does not apply to encrypted sessions.

### 5.5 RIG options

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--embed-model` | `F` / `none` | `bge-m3-f16.gguf` next to the model | embedding model of RIG; `none` = RIG off |
| `--rig-k` | `N` (1..32) | `3` | recalled turns per turn at most |
| `--rig-budget` | `N` | `1024` | tokens of recalled turns per turn at most |
| `--rig-long-turn` | `skip` / `part` / `whole` | `part` | a recalled turn longer than `--rig-budget` (section 5.3) |
| `--rig-scope` | `chat` / `user` | `chat` | candidates from the chat's own earlier turns, or from every chat of the user |
| `--rig-live-fact` | `on` / `off` | `on` | a fact asked about that is still in the context goes in again, alone, in front of the question (section 5.2); `off` = nothing goes in then |
| `--rig-cache-mb` | `N` | `1024` | RIG vectors kept in memory (MiB) |

With `--embed-model none` or no embedding model, any `--rig-*` option given is listed in a log line as doing nothing.

Options that are not deployment settings. The server lists them at start in the line
`options that are not deployment settings:`; `qml_serve --options` prints every option with its kind.

| Option | Kind | Default | Meaning |
|---|---|---|---|
| `--rig-trigger TEXT` | reproduction | every turn | search only turns whose user text contains TEXT (a session RIG policy wins) |
| `--rig-filter on\|off` | reproduction | `on` | `off` = no identifier filter and no relevance threshold, rank alone |
| `--rig-select fused\|lexical` | reproduction | `fused` | `lexical` = BM25 of every question word only |
| `--rig-blocks turn\|keep` | compatibility | `turn` | `keep` = old behaviour: records as one text block |
| `--rig-same-text skip\|keep` | compatibility | `skip` | `keep` = old behaviour for rows with the same user text |
| `--rig-gates on\|off` | compatibility | `on` | old name of `--rig-filter` |
| `--rig-decide DIR`, `--rig-decide-min P`, `--rig-decide-k N` | experiment | none, `0.5`, `10` | a decision model picks one of the filtered rows, or none |
| `--rig-segments on\|off` | experiment | `off` | recall by numbered segments of a conversation |
| `--rig-entities on\|off` | experiment | `off` | archived turns with a question's entity go in before any ranking |

## 6. Turning memory off

| To turn off | Do |
|---|---|
| RIG for the whole server | `--embed-model none` |
| TAWT (archiving) | `--window 0` |
| RIG for one request, chat, session or tenant | section 5.4 |
| Stored KV for short sessions | `--restore-min-ms N` (sessions computed within N ms keep no KV) |
| One exchange, or a whole conversation | `POST /v1/qml/sessions/{id}/forget`, `DELETE /v1/qml/sessions/{id}` |

## 7. What a client sees

- OpenAI requests and responses are unchanged. TAWT and RIG need no request field.
- Send `X-QML-User` so that each user's conversations and memory stay apart; without it every request is `anonymous`.
- Send `chat_id` when one client holds several chats, or use `session_id` with only the new message.
- Each response has the `X-QML-Session` header and a `qml` object:

| Field | Meaning |
|---|---|
| `session_id`, `session_key` | the session |
| `context_tokens` | tokens in the context for this turn |
| `restored_tokens`, `restore_ms` | tokens restored from the store, and the time |
| `prefill_tokens` | tokens computed for this turn |
| `archived_tokens` | tokens moved to the archive before this turn (TAWT) |
| `injected_tokens` | tokens put in by RIG |
| `recall_turns` | exchanges put in by `recall_range` |
| `resident` | whether the session was on the GPU already |
| `client_ext` | QML-only request extensions applied (TAWT and default RIG are not listed: they are engine behaviour) |

## 8. Example

```
qml_serve --model /data/models/qwen3-30b-a3b.gguf --store /data/qml/store \
          --embed-model /data/models/bge-m3-f16.gguf --ctx 32768 --rig-k 3 --rig-budget 1024
```

```
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Authorization: Bearer <key>' -H 'X-QML-User: user-1' -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-30b-a3b", "chat_id": "c-17", "messages": [{"role": "user", "content": "What was the room code I gave you?"}]}'
```

## 9. Long-term memory test (our own run, in progress)

Questions about long records of earlier web and enterprise work, from the public benchmark LongMemEval-V2 (small tier, all 451
questions). Measured on 2026-12-31 with a development build.

| Step | How |
|---|---|
| Records | stored on the engine as chats |
| Find the evidence | Qwen4-35B-A3B on QML Engine searches and reads the stored chats |
| Answer | Qwen3.5-9B on QML Engine answers from that evidence and up to 10 of the stored screenshots, with the benchmark's prompts and settings |
| Judge | the benchmark's rules for 295 questions; gpt-oss-120b for 156, three times, the majority counts |
| Hardware | 2 x B200, one of the two question sets on each, 4 questions at once on a GPU |

| Result | |
|---|---|
| Accuracy | **359 of 451 (79.6 %)** |
| Time to find the evidence, a question | mean **47.1 s**, median 30.4 s, longest 306 s |

This is not an official score: the benchmark asks for GPT-5.2 as the judge, and nothing has been submitted. The time does not
include the answer and the judge. A run judged by GPT-5.2 is planned.
