<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Using the API

How to call `qml_serve` from OpenAI-compatible clients and from your own code. This page is a guide. The full
reference is the OpenAPI file [../qml-openapi.yaml](../qml-openapi.yaml). Identities, keys
and roles are in [accounts.md](accounts.md).

## 1. Base URL and API key

| Item | Value |
|---|---|
| Base URL | `http://HOST:PORT/v1`. `--host` defaults to `127.0.0.1`, `--port` to `8080` |
| API key | `Authorization: Bearer <key>`: a key from `--api-key-file`, a JWT, or a personal `qck_` key of the web UI |
| User | `X-QML-User: <user id>` in key mode. Without it every request belongs to the user `anonymous` |
| API version | Every answer carries `X-QML-API-Version` (now `1`) |

The examples use `http://localhost:8080` and the key `sk-example`.

The server also gives its own documentation without a key:

| Path | Content |
|---|---|
| `GET /openapi.yaml`, `GET /openapi.json` | The OpenAPI file |
| `GET /docs` | The engine's API page. It loads nothing from outside, so it works on a closed network |
| `GET /health` | HTTP layer check |
| `GET /health_generate` | Generates one token to check the model |

Check the connection:

```bash
curl -s http://localhost:8080/v1/models -H "Authorization: Bearer sk-example" -H "X-QML-User: alice"
```

```json
{"object":"list","data":[{"id":"model.gguf","object":"model","owned_by":"qml","max_model_len":32768}]}
```

`max_model_len` is the context limit of one session in tokens. It is the model's trained length unless `--ctx` lowers it.

## 2. Chat completions

`POST /v1/chat/completions` takes the standard OpenAI request.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-example",
                default_headers={"X-QML-User": "alice"})
model = client.models.list().data[0].id
r = client.chat.completions.create(model=model,
        messages=[{"role": "user", "content": "What is 2 + 2?"}])
print(r.choices[0].message.content)
```

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-example" -H "X-QML-User: alice" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is 2 + 2?"}]}'
```

### 2.1 Request fields that are honoured

| Field | Rule |
|---|---|
| `messages` | Roles `system`, `developer`, `user`, `assistant`, `tool`. `reasoning_content` on assistant messages is passed to the chat template |
| `max_tokens`, `max_completion_tokens` | Without them the server's `--n-predict` applies (default `0` = until the end of the turn or the context) |
| `temperature` | 0 to 2. 0 = greedy |
| `top_p`, `min_p` | 0 to 1 |
| `top_k` | Whole number |
| `frequency_penalty`, `presence_penalty` | -2 to 2 |
| `repeat_penalty` | llama.cpp name, 0 or more |
| `seed` | Fixed seed. Without it a random seed |
| `stop` | A string or up to 16 strings |
| `n` | 1 to 8 choices |
| `logprobs`, `top_logprobs` | `top_logprobs` 0 to 20, needs `logprobs: true` |
| `ignore_eos` | vLLM / llama.cpp name |
| `stream`, `stream_options.include_usage` | Section 2.2 |
| `tools`, `tool_choice` | Section 2.3 |
| `response_format` | Section 2.4 |
| `reasoning_effort` | `low`, `medium`, `high`, for models whose chat template reads it (gpt-oss, Qwen4). A level the model does not have (Qwen4: `medium`) gives the model's default. On models other than gpt-oss it is set when the session starts |
| `chat_template_kwargs.enable_thinking` | Turns reasoning on or off where the template reads it. Default `true` |
| `priority` | `"foreground"` (default) or `"background"`. A number above 0 counts as background (vLLM style) |

When a request does not send `temperature`, `top_p`, `top_k` or `min_p`, the server uses the values recommended in the
model file. If the model file has none, OpenAI defaults apply. The start log shows the values in use.

### 2.2 Streaming

With `stream: true` the answer is server-sent events: `data: <chunk>` lines, then `data: [DONE]`.

- Reasoning text comes in `delta.reasoning_content`, the answer in `delta.content`.
- `usage` comes once. With `stream_options: {"include_usage": true}` it is in a last chunk with empty `choices`.
  Otherwise it is in the last chunk with choices.
- When no chunk was sent for 10 seconds, the server sends a wait chunk with empty `choices` and
  `qml.wait.state` = `engine` (queue or long prompt) or `tool` (a server tool is running, `qml.wait.tool` names it).
- Closing the connection stops the generation.

```python
stream = client.chat.completions.create(model=model, stream=True,
            stream_options={"include_usage": True},
            messages=[{"role": "user", "content": "Write a haiku about rain."}])
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

`usage` follows OpenAI: `prompt_tokens` is all input the model saw, `prompt_tokens_details.cached_tokens` the part that
was not computed again, `completion_tokens` all generated tokens.

### 2.3 Tools (function calling)

`tools` and `tool_choice` work as in OpenAI. `tool_choice` takes `"auto"` (default), `"none"`, `"required"` or
`{"type": "function", "function": {"name": ...}}`. Calls come back in `message.tool_calls`. Send the results as
`role: "tool"` messages with the same `tool_call_id`.

- In a stream, text before the first call streams as it is made. `tool_calls` come in one chunk at the end.
- When the tenant has a tool policy, `tool_calls[].id` is a token issued by the server. Send it back unchanged as
  `tool_call_id`, or the request gets 403.

The server can also run tools itself (MCP servers of `--mcp-config` and the engine's own `qml__` tools). Pick them with
`server_tools` in the body or the header `X-QML-Server-Tools`. The server runs these calls and continues the answer; the
client receives only the final answer, with the run record in `qml.tool_runs`. `GET /v1/qml/me` lists the server tools
you may use. See [tools.md](tools.md).

### 2.4 Structured output

| Field | Effect |
|---|---|
| `response_format: {"type": "text"}` | Plain text (default) |
| `response_format: {"type": "json_object"}` | A JSON object |
| `response_format: {"type": "json_schema", "json_schema": {"schema": {...}}}` | JSON that matches the schema. `json_schema.schema` is required |
| `json_schema` (object), `grammar` (GBNF text) | llama.cpp extensions. `grammar` cannot be combined with a schema |

For reasoning models the constraint starts after the reasoning part.

### 2.5 Images and video

Image input needs a server started with `--vision` (the model's vision file). `GET /v1/qml/props` shows `modalities`
(`vision`, `video`, `audio`).

```python
import base64
b64 = base64.b64encode(open("photo.png", "rb").read()).decode()
r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": [
        {"type": "text", "text": "What is in this picture?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}])
```

- Only `data:` URLs are accepted. The server does not fetch remote URLs.
- Video uses a `video_url` part with a `data:video/mp4;base64,...` URL, on models that take video.
- A part the model cannot take is refused with 400.
- Without `--vision`, images and files are stored as attachments and read through a server tool.

## 3. Text completions and embeddings

`POST /v1/completions` completes a raw `prompt` (string, array of strings, or array of token ids). Nothing is stored.
`max_tokens` defaults to 16. `temperature`, `top_p`, `stop`, `stream` work as in chat. `logprobs` is a whole number 0 to 5.

```bash
curl -s http://localhost:8080/v1/completions -H "Authorization: Bearer sk-example" \
  -H "Content-Type: application/json" -d '{"prompt": "Once upon a time", "max_tokens": 32}'
```

`POST /v1/embeddings` takes `input` (a string or up to 2048 strings) and `encoding_format` (`float` or `base64`). It
uses the server's embedding model and answers 501 when there is none (`--embed-model none`).

```python
e = client.embeddings.create(model=model, input=["first text", "second text"])
print(len(e.data[0].embedding))
```

## 4. Generation endpoints (summary)

| Kind | How | Details |
|---|---|---|
| Video | OpenAI Videos API on a server started with a video model folder: `POST /v1/videos` (job), `GET /v1/videos`, `GET /v1/videos/{id}` (poll `status`), `GET /v1/videos/{id}/content` (MP4), `DELETE /v1/videos/{id}` | [generation.md](generation.md) |
| Picture (image model folder) | `POST /v1/images/generations` on a video server started with `--image-model` (Qwen-Image): OpenAI's Images API form, PNG as `b64_json` | [generation.md](generation.md) section 7 |
| Music | `POST /v1/audio/music` (job), `GET /v1/audio/music/{id}`, `GET .../content` (WAV), `DELETE` on a video or language model server started with `--music-model` (ACE-Step 1.5; `lyrics` for a song) | [generation.md](generation.md) section 8 |
| Image | The server tool `image__create` (tool server of `--mcp-config`), called in a chat or directly by `POST /v1/qml/tools/image__create/call` | [generation.md](generation.md), [tools.md](tools.md) |

A video server answers only `/health`, `/v1/models`, the documentation, `/v1/videos` and, with their model folders,
`/v1/images/generations` and `/v1/audio/music`. Other paths are 404.
Files made by tools are returned in `qml.outputs` as `[{id, name, mime, bytes, url}]` and downloaded from
`GET /v1/qml/attachments/{id}/content`.

## 5. Engine-specific extensions

All extensions are optional. Standard clients work without them.

### 5.1 Headers

| Header | Direction | Meaning |
|---|---|---|
| `X-QML-User`, `X-QML-Tenant`, `X-QML-Agent`, `X-QML-Role` | Request | Identity in key mode ([accounts.md](accounts.md)) |
| `X-QML-Session` | Request / answer | Continue this session / the session number of this chat |
| `X-QML-Chat-Id` (also `X-OpenWebUI-Chat-Id`) | Request | Your chat id. Separates chats and selects per-chat settings |
| `X-QML-Knowledge` | Request | Reference-data collections for this request (comma-separated) |
| `X-QML-Server-Tools` | Request | Server tools for this request |
| `X-QML-Encrypt: 1` | Request | New session with the encryption option (see [storage.md](storage.md)) |
| `X-Request-Id` | Request | Your request id, usable for abort |
| `Retry-After` | Answer | Seconds to wait after 429 |

### 5.2 Continuing a conversation

| Client style | What to send |
|---|---|
| Standard client (whole history each time) | The full `messages`. The server finds the session that holds that history and computes only the new turn. Send `chat_id` if the client has several chats |
| QML app style | `session_id` (from the answer header `X-QML-Session`) and only the new message |

With the openai package, engine fields go in `extra_body`, engine headers in `extra_headers`, and the answer's `qml`
object is in `model_extra`:

```python
r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "And 3 + 3?"}],
        extra_body={"session_id": "17"}, extra_headers={"X-Request-Id": "req-001"})
print(r.model_extra["qml"])
```

Other body fields: `chat_id`, `knowledge`, `server_tools`, `rig` (`false` = no conversation-memory search this turn),
and the `qml` object that groups engine fields ([../qml-openapi.yaml](../qml-openapi.yaml)). Conversation memory is described in
[memory.md](memory.md).

### 5.3 `/v1/qml/...` endpoints a client may use

| Path | Use |
|---|---|
| `GET /v1/qml/me` | Who am I: `tenant`, `user`, `role`, `auth_used`, `can`, and the server tools I may use (`?schema=1` adds argument schemas) |
| `GET /v1/qml/props` | Server properties: model, context, `modalities`, `auth_modes`, features |
| `GET /v1/qml/sessions`, `GET`/`PUT`/`DELETE /v1/qml/sessions/{id}` | List, read, rename, delete my chats |
| `GET /v1/qml/sessions/{id}/messages`, `.../export` | Read a chat page by page, or whole |
| `GET /v1/qml/sessions/{id}/cost` | Tokens and cost of a session |
| `/v1/qml/attachments` | Upload, list, download files |
| `GET /v1/qml/requests`, `POST /v1/qml/requests/{id}/abort` | Running requests; stop one (`finish_reason` `cancelled`) |
| `POST /v1/qml/tools/{name}/call` | Call one server tool directly |
| `GET /v1/qml/approvals`, `POST /v1/qml/approvals/{id}/approve`, `.../reject` | Server tool calls waiting for a person (tool policy `approval: "wait"`) |
| `/v1/qml/mcp-connections` | Remote MCP servers of the tenant (tenant administrator, root; on a one-user local server, the user) |

Permissions for each path are in [../qml-openapi.yaml](../qml-openapi.yaml) and [security.md](security.md).

## 6. Errors and limits

Errors use the OpenAI shape: `{"error": {"message": "...", "type": "...", "code": ...}}`.

| Code | Meaning | What to do |
|---|---|---|
| 400 | Bad request, unsupported input, prompt too long for the context | Fix the request |
| 401 | Missing, wrong or expired key or token | Check `Authorization` |
| 403 | Not allowed (role, tool policy) | Check `GET /v1/qml/me` |
| 404 | Not found, or not visible to you | Refresh the list |
| 409 | Already exists, or the object is busy | Retry later or use another id |
| 413 / 415 | Upload too large / unreadable format | See `--max-body-mb` |
| 429 | Limit reached | Wait `Retry-After` seconds |
| 501 | Feature not enabled on this server | Check `GET /v1/qml/props` |
| 503 | Server shutting down or unavailable | Retry |

| Limit | Default | Set by |
|---|---|---|
| Request body, uploads included | 4 MiB | `--max-body-mb` (1 to 1024) |
| Queued requests per tenant | 64 | `--max-queued` (0 = no limit) |
| Sessions resident on the GPU at once | 4 | `--slots` |
| Context of one session | Model's trained length | `--ctx` |
| Stalled stream stop | Off | `--stall-ms` |
| Embeddings | 4 computed per tenant at once; above 256 waiting, 429 | Fixed |
| Per-tenant limits (`max_tokens`, `max_n`, `max_ctx`, `max_sessions`, `max_rps`) | None | Tenant policy ([accounts.md](accounts.md)) |

Browsers calling from another origin need `--cors-origin`. Never put an API key in a browser page; see
[accounts.md](accounts.md).
