<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Tools

How the model calls tools that run on the server: the tool servers shipped in `tools/mcp`, the `--mcp-config` file,
the tenant tool policy, approvals, and remote MCP servers. Client tools (the OpenAI `tools` field, run by the client)
are described in [api.md](api.md).

## 1. Server-side tool loop

A tool server is an MCP server that `qml_serve` runs or connects to. Its tools are shown to the model as
`<server>__<tool>`, for example `weather__forecast`. The engine's own tools use the name `qml`, for example
`qml__read_attachment`.

1. The request asks for server tools, or the tenant policy turns them on by default (section 5).
2. The model answers with tool calls.
3. When **every** call of the answer goes to a server tool, `qml_serve` runs the calls and adds the results to the
   same session. The model goes on answering without computing the conversation again.
4. This repeats at most 4 times. An answer that mixes server tools and client tools is not run by the server.

| Item | Behaviour |
|---|---|
| What the client gets | The final answer only. The runs are listed in `qml.tool_runs`; a streamed answer gets one `qml.tool_runs` chunk per round |
| Wrong arguments or an unknown tool name | Not run. The model gets the reason (for a name, the list of tool names) as the tool result and may call again |
| Files made by a tool | Kept as the caller's attachment of the chat and listed in `qml.outputs` (`id`, `name`, `mime`, `bytes`, `url`). Download with `GET /v1/qml/attachments/{id}/content` |
| Pictures made by a tool | With `--vision` and `--tool-images on`, PNG / JPEG results also go to the model as images in the next round |
| Records | Tool results are kept in the session as tool turns |

Choosing tools in a request:

| Request | Tools shown |
|---|---|
| `"server_tools": ["weather"]` (or the header `X-QML-Server-Tools`) | Those servers or tools, when the policy allows them. Entries are a server name, a tool name or `*` |
| No `server_tools` | The `server_tools` list of the tenant policy (for clients that send only OpenAI fields) |
| `"server_tools": []` | No server tools at all |

`GET /v1/qml/me` lists the server tools the caller may use (`?schema=1` adds each tool's argument schema).

## 2. Tool servers shipped in tools/mcp

Each file is an MCP server over stdio (JSON-RPC 2.0, one message per line), built on `qml_mcp_base.py` from the
Python standard library.

| Server | Tool | What it does |
|---|---|---|
| `weather.py` | `forecast(place)` | Current conditions and 3 days, no key. Places in Korea from the Korea Meteorological Administration's forecast RSS, other places from Open-Meteo |
| `news.py` | `headlines(category, keywords, count)` | Headlines from public RSS feeds by category; Google News keyword RSS when no feed matches |
| `web.py` | `search(query, count)`, `fetch(url)` | Web search with the result pages' text; title and main text of one https page |
| `papers.py` | `search(query, count)` | arXiv search, newest first |
| `calc.py` | `compute(op, ...)` | Primitive calculations on given values (sums, counts, sorting, tables); no expression is evaluated |
| `ocr.py` | `read(data, mime, name)` | Text of an image or a scanned PDF. Used by `qml__read_attachment` when the server entry is named `ocr` |
| `document.py` | `create(markdown, format, title)` | A PDF or Word (`docx`) file from markdown |
| `diagram.py` | `create(source, format, title)` | A diagram from Graphviz DOT, PNG or SVG |
| `slide.py` | `create(markdown, template, format, title, html)` | A slide deck as PDF, editable PPTX, or one slide as PNG |
| `image.py` | `create(prompt, width, height)` | A PNG from a text description by a diffusion model on the GPU |
| `video.py` | `create(...)` | A short video with sound, made by another `qml_serve` that serves a text-to-video model |
| `music.py` | `create(title, style, language, seconds, verse1, chorus, ...)` | A song with a singing voice or an instrumental piece (MP3), made by a `qml_serve` started with `--music-model`: `QML_MUSIC_REMOTE_URL`, `QML_MUSIC_REMOTE_KEY_FILE` |
| | `edit(song, title, repainting_start, repainting_end, style, verse1, chorus, ...)` | A song made with `create`, longer or with some of its seconds new; the rest is kept ([generation.md](generation.md) section 8.3) |

Network rules of every server that fetches (`qml_mcp_base.http_get`): https only (RSS feeds may use http); the host
must resolve to public addresses only (no private, loopback or link-local addresses); redirects only to addresses
that pass the same check; a time limit and a size cap per request. `document`, `diagram` and `slide` read nothing
from the network or the server's files.

### Requirements of each server

| Server | Programs and Python packages | Environment variables |
|---|---|---|
| `weather`, `news`, `papers`, `calc` | Python standard library only | `news`: `QML_NEWS_FEEDS` (a JSON file `{"category": [urls]}` that replaces all built-in feeds; category names in lower case; RSS 2.0 and Atom are read; a file that does not parse stops the news server and its tool is not shown). Built-in categories (Korean names, default `종합`): 종합, it, 경제 and others, 해외, 해외it, from Korean and English news sites' public RSS. Without network access the tool answers "no headlines"; behind a proxy give `HTTPS_PROXY` in `env`. Set these variables in the entry's `env` |
| `web` | Standard library. Optional: the `ddgs` package (several search backends); without it DuckDuckGo's result pages are read, which sometimes answer with a challenge page | `QML_WEB_BACKENDS` (order, default `naver,brave,yahoo,auto`); `QML_WEB_NAVER_KEY_FILE` ("CLIENT_ID CLIENT_SECRET"), `QML_WEB_BRAVE_KEY_FILE` (token). The commercial search APIs are used only when their key file is set |
| `ocr` | `paddleocr` with `paddle` (`paddlepaddle-gpu` for the GPU), or else `tesseract` with Korean and English data (`kor+eng`). PDFs: poppler-utils (`pdftotext`, `pdftoppm`, `pdfinfo`), or else the `pymupdf` package (older PyMuPDF as `fitz`) | `QML_OCR_DEVICE=cpu` hides the GPU; `FLAGS_gpu_memory_limit_mb` limits PaddleOCR's GPU memory |
| `document` | `pandoc` 2.19 or later (the tool uses `--embed-resources` and `--sandbox`); the `weasyprint` Python package for PDF; Nanum fonts (NanumSquare, NanumGothic) for Korean text; D2Coding or NanumGothicCoding for code (optional) | none |
| `diagram` | Graphviz (`dot`); the NanumSquare font | none |
| `slide` | The `weasyprint` package; poppler-utils (`pdftoppm`) for PNG and for the layout checks; `pandoc` for PPTX; Nanum fonts (NanumSquare, NanumGothic). Optional: Pillow (`PIL`) for the readability checks, skipped without it | none |
| `image` | A GPU, `torch` and `diffusers`; a model folder in diffusers layout (first one used: Tongyi-MAI/Z-Image-Turbo) | `QML_IMAGE_MODEL` (model folder); `QML_IMAGE_CHARACTERS` (folder for characters, section 3; needs the `opencv-python-headless` package; unset: no characters). Remote mode instead: `QML_IMAGE_REMOTE_URL`, `QML_IMAGE_REMOTE_SECRET_FILE` (the remote server's gateway secret; that server needs `--auth gateway` and a tool policy of tenant `default` that allows `image`) |
| `video` | Python standard library; a second `qml_serve` serving a video model (Videos API) | `QML_VIDEO_REMOTE_URL`, `QML_VIDEO_REMOTE_KEY_FILE` (one key of the video server's `--api-key-file`) |
| `music` | Python standard library; `ffmpeg` for MP3 (without it the piece is a WAV); a `qml_serve` started with `--music-model` | `QML_MUSIC_REMOTE_URL`, `QML_MUSIC_REMOTE_KEY_FILE` (one key of the music server's `--api-key-file`) |

Notes:

- Use Python 3.10 or later with `weasyprint` 66 or later (tested with 70). With `weasyprint` 61 on Python 3.8 `slide.py` made no
  deck, and `document.py` needed `pydyf` below 0.11 for PDF.
- The `image` model loads when the server starts; a call made before that waits.
- Pictures in documents and slides: the model names a picture as `/v1/qml/attachments/ID/content` (ID: the label
  FILE-n of an attached picture, or the id of a picture `image__create` made). Before calling a tool server of
  the server's own configuration, `qml_serve` puts each such picture the caller may read (PNG, JPEG, WebP or GIF,
  at most 8 MB, 16 MB in one call) into the arguments as a `data:` URL; `document` and `slide` accept only these
  `data:` pictures and still fetch nothing else. An MP3 or WAV file of the caller goes the same way when its link is the
  whole value of an argument (16 MB in one call), for `music`. A tenant's remote MCP connection never gets the pictures.
- `pip install --target` into a separate folder and `PYTHONPATH` in the server's `env` (section 3) keeps tool
  packages apart from the system Python.

## 3. The --mcp-config file

`qml_serve --mcp-config FILE` names the tool servers of this engine ([install.md](install.md) section 8.6; step by step: section 1, steps 6 and 7).

```json
{"servers": [
  {"name": "weather", "command": ["python3", "/opt/qml/tools/mcp/weather.py"], "timeout_s": 30},
  {"name": "web", "command": ["python3", "/opt/qml/tools/mcp/web.py"], "timeout_s": 60, "max_result_bytes": 24000,
   "env": {"PYTHONPATH": "/opt/qml/pylib"}},
  {"name": "news", "command": ["python3", "/opt/qml/tools/mcp/news.py"], "timeout_s": 30},
  {"name": "ocr", "command": ["python3", "/opt/qml/tools/mcp/ocr.py"], "timeout_s": 180},
  {"name": "wiki", "kind": "mcp-http", "url": "https://mcp.example.com/mcp", "key_file": "/data/keys/wiki.key"}
]}
```

Keys of every entry:

| Key | Meaning | Default |
|---|---|---|
| `name` | Server name, 1 to 32 characters of `A-Z a-z 0-9 -`; unique; the first part of the tool names | required |
| `timeout_s` | Time limit of one call, 1 to 3600 | 60 |
| `max_result_bytes` | Result size limit, 256 to 16777216 (cut at a UTF-8 boundary) | 32768 |

### stdio servers (no `kind`)

| Key | Meaning |
|---|---|
| `command` | Program and arguments, an array of strings |
| `env` | Extra environment variables. The child process gets only `PATH`, `HOME`, `LANG`, `LC_ALL`, `TZ` and these: variables set in the shell that starts `qml_serve` (`QML_NEWS_FEEDS`, `QML_WEB_*_KEY_FILE`, `QML_IMAGE_*`, `QML_VIDEO_*`, `HTTPS_PROXY`) reach a tool only through its `env`, for example `"env": {"QML_NEWS_FEEDS": "/etc/qml/feeds.json"}` |

A server that stops is started again at the next call (at most every 5 seconds). To sandbox a server, put the
wrapper first in `command`, for example `["bwrap", "--ro-bind", "/", "/", ..., "python3", ".../web.py"]`.

### Example: the image server (`image.py`)

This connects a separate picture model (Z-Image-Turbo, PyTorch) to a chat server. Pictures made by the engine itself need no
tool server: see [generation.md](generation.md) sections 6 and 7.

1. A Python environment of its own (Linux x86_64; the versions are the tested ones, with Python 3.12):

   ```bash
   python3 -m venv /opt/qml/image-venv
   /opt/qml/image-venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   /opt/qml/image-venv/bin/pip install diffusers==0.42.1 transformers==5.22.2 accelerate==1.15.0
   ```

2. The model (about 31 GB on disk):

   ```bash
   /opt/qml/image-venv/bin/hf download Tongyi-MAI/Z-Image-Turbo --local-dir /opt/qml/models/Z-Image-Turbo
   ```

3. The entry in `mcp.json`, beside the other servers:

   ```json
   {"servers": [
     {"name": "image", "command": ["/opt/qml/image-venv/bin/python", "/opt/qml/tools/mcp/image.py"], "timeout_s": 900,
      "env": {"QML_IMAGE_MODEL": "/opt/qml/models/Z-Image-Turbo", "CUDA_VISIBLE_DEVICES": "1"}}
   ]}
   ```

   - `command`: the Python of step 1, not the system's `python3`.
   - `timeout_s`: a call made while the model still loads waits for it, so give more than the default 60.
   - `CUDA_VISIBLE_DEVICES`: the GPU of the picture model, here the second one. It must be in `env`: the value set for
     `qml_serve` does not reach the tool. On a machine with one GPU leave it out; the GPU must hold both models.
   - GPU memory: about 21 GB while loaded, about 5 GB more while a 1024 x 1024 picture is made.

4. Start `qml_serve` with `--mcp-config mcp.json`. On a server with keys or users the tenant tool policy must allow `image`
   (section 5).

5. Make one picture without the chat model:

   ```bash
   curl -s -X POST $URL/v1/qml/tools/image__create/call -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
     -d '{"arguments": {"prompt": "A red bicycle against a white wall, photo", "width": 1024, "height": 768}}'
   ```

   A good answer has `"is_error": false` and the picture's address in `outputs[0].url`. When the model could not be
   loaded, every call answers with the reason (`image model: ...`).

A result names the seed of the picture. The same prompt, size and seed give the same picture again; a small change of the
prompt with the same seed keeps most of it.

#### Characters: the same person in several pictures

With `QML_IMAGE_CHARACTERS` in `env` the image server has two more tools, and `image__create` takes `characters`:

| Tool | Arguments | Result |
|---|---|---|
| `image__create_character` | `name`, `look` (English: age, hair, face, clothes), `seed` (optional) | A character picture: six close-ups of one invented person on a 1536 x 1024 PNG, kept as the caller's attachment `character-NAME-HHMMSS.png` |
| `image__list_characters` | `pictures` (optional: also a sheet of the faces) | The example characters of the folder: `number`, `name`, `look` |
| `image__create` | also `characters`: numbers of examples and links `/v1/qml/attachments/ID/content` of the caller's character pictures. In `prompt`, `{3}` or `{NAME}` stands for the person, once each | The scene, 1536 x 1024 when no size is given |

- The scene is drawn from words. Each head is then drawn again from the character picture and kept only when it is one face
  at the same angle and closer to the character; the result names the characters whose head stayed as first drawn.
  Heads turned to the side stay more often, and a smile can come out weaker than written.
- A character picture belongs to the user who made it. The tool gets it only through the engine, which passes on files the caller may read,
  and keeps nothing after the call. Any other picture, a photo included, is refused.
- All pictures of one call together may have 16 MB: about seven own characters in a scene.
- The folder holds `yunet.onnx` and `sface.onnx` (the face detector and the face recognizer of the OpenCV model zoo) and
  `characters.json`. Without examples that file is `{"characters": []}`; the form of an example stands in `image.py`.
- GPU memory: about 37 GB at the peak of a scene with characters. The attention code follows Z-Image's transformer in diffusers;
  other picture models work without characters only.

### kind http: a REST service as a tool

`"kind": "http"` declares tools that `qml_serve` runs itself, without a child process.

| Key | Meaning |
|---|---|
| `base_url` | `http://` address of the service (put TLS in front of it) |
| `key_file` | Its first line is sent as `Authorization: Bearer`. Not checked at start: a missing or unreadable file sends no key and calls fail with 401. Replacing the file rotates the key without a restart. Use an absolute path, mode 600 |
| `tools[]` | Each tool: `name`, `description`, `input_schema`, `request`, and optional `poll`, `result`, `cleanup` |
| `request` | `{method, path, body, map}`; `body` is `multipart` or `json`; `map` maps fields to templates such as `"{prompt}"` |
| `poll` | `{path, status, done, failed, every_s}`: repeated with the answer's `id` until the status is done or failed |
| `result` | `{path, mime, save}`: the result bytes are kept as the caller's attachment |
| `cleanup` | `{method, path}`: deletes the finished job on the service |

### kind mcp-http: a remote MCP server

`"kind": "mcp-http"` connects to a remote MCP server over Streamable HTTP.

| Key | Meaning |
|---|---|
| `url` | `http://` or `https://` address. https checks the certificate and host name, TLS 1.2 or later. Use `https://` with a `key_file`: over `http://` the key is sent in clear |
| `key_file` | Its first line is sent as `Authorization: Bearer` (read again on every new connection). Not checked at start: a missing or unreadable file sends no key and calls fail with 401 |
| `headers` | Extra headers: names of `A-Z a-z 0-9 - _`, values without line breaks |

When the server cannot be reached its tools are not shown; the next call tries again. Tool definitions are fixed by
hash at the first listing; a tool whose definition changes is hidden.

## 4. One local user without a policy

A server is in one-user local mode when all of these hold: key authentication alone, no API key file, listening on
loopback (`127.0.0.1`), and no `--trust-identity-headers`:

```
qml_serve --model M.gguf --store /data/store --mcp-config mcp.json
```

Then a tenant without a stored policy gets every server of `--mcp-config` allowed and on by default, so a client that
sends only OpenAI fields gets them. A request that brings its own `tools` runs as without a policy (no server tools).
A stored policy wins. In this mode the user may also manage MCP connections (section 7), and request-carried MCP
servers (section 8) are allowed to any address.

Every other server (API keys, gateway, JWT, trusted identity headers) needs a tenant tool policy.

## 5. Tenant tool policy

`GET`, `PUT` and `DELETE /v1/qml/tenants/{t}/tools` read, store and remove the policy of tenant `t` (tenant
administrator or root; [accounts.md](accounts.md)). A change applies on every server within 10 seconds. `GET` also gives
`providers`: the names of the connected tool servers of `--mcp-config`, those that no rule names too.

```json
{"rules": [{"effect": "allow", "provider": "weather"}, {"effect": "allow", "provider": "news"},
           {"effect": "allow", "provider": "web", "tool": "fetch"}],
 "server_tools": ["weather", "news"],
 "tools": [{"provider": "web", "name": "fetch", "risk": 1, "egress": true,
            "args": {"url": {"kind": "url", "allow": ["*.example.com", "en.wikipedia.org"]}}}]}
```

| Field | Meaning | Default |
|---|---|---|
| `rules[]` | `effect` (`allow`, `approve`, `deny`) for `role`, `agent`, `provider`, `tool` (each `*` when left out), up to `max_risk` (0 to 3) | none |
| `server_tools` | Tools on for requests that name none: provider names, tool names or `*` | none |
| `tools[]` | Per tool: `provider`, `name`, `risk` (0 to 3), `egress`, `sensitive`, `idempotent`, and `args` limits (`kind` `path` or `url` with an `allow` list) | |
| `budget` | `per_turn` (calls in one model output), `per_session` (calls in one chat session while the server runs; a new chat starts a new count). A refused call is answered to the model with the reason, so it can tell the user | 8, 256 |
| `default_risk` | Risk of a tool without an entry, 0 to 3 | 1 |
| `enforce`, `require_token` | Apply the policy; require the capability token in `tool_call_id` | `true`, `true` |
| `token_ttl_s` | Life of a call's capability token, at least 60 | 3600 |
| `approval`, `approver`, `approval_ttl_s` | Section 6 | `hide`, `admin`, 3600 |
| `request_mcp`, `request_mcp_hosts` | Section 8 | `off`, none |

How a tool is decided:

- `deny` wins over `approve`, which wins over `allow`. A tool no rule matches is denied and not shown.
- Without a stored policy (outside local mode), MCP tools cannot be asked for (403); the engine's own `qml__` tools
  still can. Client tools then behave as in llama.cpp.
- A stored policy that does not parse denies every tool.
- With a policy, `tool_calls[].id` is a capability token (`call_q1_...`). Return it unchanged as `tool_call_id`.
- Refused calls and calls that need approval are listed in `qml.tool_gate` of the answer.

**Default policy of the web UI.** When the web UI's tenant has no stored policy, the web UI puts one that allows the
`weather` and `news` servers and turns them on by default. It never changes a stored policy
([web-ui.md](web-ui.md)).

## 6. Approvals

With `"approval": "wait"` in the policy, server tools whose decision is `approve` are shown to the model. An answer
that calls one is not run: it comes back with the calls, and each call gets a pending approval. The approval id is in
`qml.tool_gate[].approval_id`. Allowed calls of the same answer run at once.

| Endpoint | Use |
|---|---|
| `GET /v1/qml/approvals?state=&session_id=` | List approvals; `state` is `pending`, `approved`, `rejected` or `expired` |
| `GET /v1/qml/approvals/{id}` | One approval |
| `POST /v1/qml/approvals/{id}/approve` `{note?}` | Runs the tool and answers with the result. Then send the next request of the session with that call's tool message (`tool_call_id` = the call id); the server puts the recorded result in |
| `POST /v1/qml/approvals/{id}/reject` `{reason?}` | The model gets "Not run: ..." as the tool result |

| Policy field | Meaning |
|---|---|
| `approver` | `admin` (default): tenant administrator, service or root. `user`: also the session's owner. An agent cannot approve its own calls |
| `approval_ttl_s` | Time before a pending approval becomes `expired` (60 to 604800, default 3600) |

Pending approvals are kept in server memory only; a restart drops them. With the default `"approval": "hide"`,
tools that need approval are not shown.

A remote MCP connection with `"require_approval": "always"` uses the same flow and needs `"approval": "wait"`.

## 7. Administrator-registered remote MCP connections

A tenant administrator keeps remote MCP servers (Streamable HTTP) for the tenant's users. The web UI's
**MCP connections** screen uses this API.

| Method and path | Use |
|---|---|
| `GET`, `POST /v1/qml/mcp-connections` | List (`{object: "list", data}`) / add one (201) |
| `GET`, `PATCH`, `DELETE /v1/qml/mcp-connections/{server_label}` | Read / change the given fields / delete |
| `POST /v1/qml/mcp-connections/{server_label}/verify` | Connect now: `{ok, tools: [{name, exposed, description, allowed}], error?}` |

Each connection is OpenAI's MCP tool object plus `access`:

```json
{"type": "mcp", "server_label": "wiki", "server_url": "https://mcp.example.com/mcp",
 "server_description": "Company wiki search", "allowed_tools": ["search"],
 "require_approval": "never", "authorization": "<key>", "access": "tenant"}
```

| Field | Meaning |
|---|---|
| `server_label` | 1 to 32 characters of `A-Z a-z 0-9 _ -`, without `__`; unique in the tenant; may not match an `--mcp-config` name |
| `server_url` | `http://` or `https://` address |
| `allowed_tools` | Tool names to use; left out = all |
| `require_approval` | `"never"` (default for connections), `"always"`, or `{"never": {"tool_names": [...]}}` / `{"always": {"tool_names": [...]}}` |
| `headers` | Extra headers |
| `authorization` | Bearer key. Stored sealed by the engine's KEK and never returned (shown as `"set"`). A server without `--kek-file` refuses a connection with a key |
| `access` | `"tenant"` (all users) or an array of user ids |

The tools of a connection are on for the users in `access` when a request names no `server_tools`.

## 8. MCP servers carried in a request

A chat request may bring OpenAI's MCP tool object in `tools[]`:

```json
{"model": "m", "messages": [{"role": "user", "content": "Search the wiki for the release notes"}],
 "tools": [{"type": "mcp", "server_label": "wiki", "server_url": "https://mcp.example.com/mcp",
            "authorization": "<token>", "allowed_tools": ["search"], "require_approval": "never"}]}
```

- Allowed only when the tenant policy has `"request_mcp": "allow"` (default `off`; 403 otherwise). In local mode it
  is always allowed.
- `server_url` must be `https://` and resolve to public addresses, unless the host is in `request_mcp_hosts`.
- `authorization` is used for that request only and kept in memory only.
- `require_approval` defaults to `"always"`, as in OpenAI; such tools need `"approval": "wait"` (section 6).

## 9. Check that each tool works after install

1. Programs: `pandoc --version` (2.19 or later), `dot -V`, `pdftoppm -v`, `tesseract --list-langs` (shows `kor`),
   `fc-list | grep -i nanum`.
2. Python packages, with the Python that runs the servers: `python3 -c "import weasyprint"`, and as needed
   `import ddgs`, `import paddleocr`, `import torch, diffusers`.
3. One server alone, without the engine (one JSON-RPC message per line):

   ```
   printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
     '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"create","arguments":{"source":"digraph G { a -> b }","format":"svg"}}}' \
     | python3 tools/mcp/diagram.py
   ```

   A good result has `"isError": false`.
4. Through the engine: start `qml_serve` with `--mcp-config`, then `GET /v1/qml/me` must list the tools.
5. Call one tool directly: `POST /v1/qml/tools/weather__forecast/call` with `{"arguments": {"place": "Seoul"}}`.
   The answer is `{name, content, is_error, ms, outputs?}`; 403 means the tool policy does not allow it.
6. Remote connections: press **Check connection** on the web UI's **MCP connections** screen, or call
   `POST /v1/qml/mcp-connections/{server_label}/verify`.
