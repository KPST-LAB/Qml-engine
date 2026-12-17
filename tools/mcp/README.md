# tools/mcp — tool modules as MCP servers (2026-10-06)

Each module is an MCP server over stdio (JSON-RPC 2.0, one message per line). They use the Python
standard library (`qml_mcp_base.py`; web search also `ddgs` when installed). They come from qml-router's connector scripts
(qml-router `router/qml_*.py`).

| server | tool | what it does | source |
|---|---|---|---|
| `weather.py` | `forecast(place)` | current conditions and 3 days (no key): places in Korea from the Korea Meteorological Administration hourly forecast RSS (region, city, district or dong name), other places from Open-Meteo | `qml_weather.py` |
| `web.py` | `search(query, count)` | web search with the `ddgs` package (several backends, as qml-router; `pip install ddgs`), without it DuckDuckGo's result pages; the text of the first pages | `qml_websearch.py` |
| `web.py` (search APIs) | `search` | optional connectors used first when their key file is set (`QML_WEB_BACKENDS` order, default `naver,brave,yahoo,auto`): `naver` = Naver Search API web documents (`QML_WEB_NAVER_KEY_FILE`: "CLIENT_ID CLIENT_SECRET"), `brave` = Brave Search API (`QML_WEB_BRAVE_KEY_FILE`: the subscription token). External commercial APIs: off unless a key is given (on-prem rule) | 2026-11-10 |
| `web.py` | `fetch(url)` | title and main text of one https page | `qml_article.py` |
| `news.py` | `headlines(category, keywords)` | public RSS feeds by category, Google News keyword RSS when no feed matches | `qml_newsfeed.py` |
| `ocr.py` | `read(data, mime, name)` | text of an image (PaddleOCR korean as qml-router; tesseract kor+eng otherwise) or a PDF (pdftotext; pages without text rendered with pdftoppm and recognized); used by qml_serve's `qml__read_attachment` | `qml_ocr.py` |
| `papers.py` | `search(query, count)` | arXiv, newest first; Korean technical terms mapped to English, empty AND searches widened | `qml_papers.py` |
| `document.py` | `create(markdown, format, title)` | a PDF (pandoc + weasyprint, Nanum fonts) or docx (pandoc) of the model's markdown, returned as a resource blob; qml_serve keeps it as the caller's attachment (`qml.outputs`). Nothing from the server's files or the network goes in | new (2026-11-10) |
| `image.py` | `create(prompt, width, height)` | a PNG from a text description by a diffusion model on the GPU (`QML_IMAGE_MODEL`, first Tongyi-MAI/Z-Image-Turbo, Apache 2.0); run with a Python that has torch and diffusers; the model loads at start (a call waits for it) | new (2026-11-10) |
| `diagram.py` | `create(source, format, title)` | an architecture / flow / comparison diagram from Graphviz DOT (exact labels, Nanum fonts), PNG or SVG as a resource blob; attributes naming files refused | new (2026-11-10) |
| `slide.py` | `create(spec, format, theme, layout)` | a 16:9 IR-style slide from content given as JSON: `layout` zones (cards in zones, banner, labeled arrows, flow band), flow (numbered process steps) or compare (`spec.table` comparison table); `theme` purple (default), blue, green, mono; the design is fixed (IR deck form of docs/slides/make_slides.py); weasyprint → PDF, pdftoppm → PNG 3200x1800 | new (2026-11-10) |

Network rules of every module (`qml_mcp_base.http_get`):
- Requests go to https only. RSS feeds may also use http.
- The host must resolve to public addresses only, so no private, loopback or link-local addresses.
- Redirects are followed only to URLs that pass the same check.
- Each request has a time limit and a size cap.

The tenant's tool policy can narrow `fetch` further with a URL host allowlist
(`args: {"url": {"kind": "url", "allow": [...]}}`).

## Running them from qml_serve

```
qml_serve ... --mcp-config /opt/qml/mcp.json
```

```json
{"servers": [
  {"name": "weather", "command": ["python3", "/opt/qml/tools/mcp/weather.py"], "timeout_s": 30},
  {"name": "web",     "command": ["python3", "/opt/qml/tools/mcp/web.py"], "timeout_s": 60, "max_result_bytes": 24000,
   "env": {"PYTHONPATH": "/opt/qml/pylib"}},
  {"name": "news",    "command": ["python3", "/opt/qml/tools/mcp/news.py"], "timeout_s": 30},
  {"name": "papers",  "command": ["python3", "/opt/qml/tools/mcp/papers.py"], "timeout_s": 30},
  {"name": "ocr",     "command": ["python3", "/opt/qml/tools/mcp/ocr.py"], "timeout_s": 180}
]}
```

- The child process gets PATH, HOME, LANG and the `env` of its entry.
- To sandbox a module (another uid, a read-only file system, network only through a proxy), put the
  wrapper first in `command`, e.g. `["bwrap", "--ro-bind", "/", "/", ..., "python3", ".../web.py"]`.

One local user (2026-12-14): a server with key authentication alone, no API key, bound to loopback and without
`--trust-identity-headers` (`qml_serve --model M --store DIR --mcp-config mcp.json`) needs no tool policy: a tenant
without a stored one gets every server of `--mcp-config` allowed and in `server_tools`, so a client that sends only
OpenAI fields gets them. A request that brings tools of its own runs as without a policy (no server tools). A stored
policy wins. Every other server (a key, gateway or JWT, trusted identity headers) works as below.

A tool is shown to models as `<server>__<tool>` (`weather__forecast`) only when the following hold.
1. The request asks for it with `"server_tools": ["weather"]` (or the `X-QML-Server-Tools` header), or
   names none and the tenant's policy lists it in `server_tools` (for clients such as Open WebUI that
   send only OpenAI fields; `"server_tools": []` turns the list off for one request).
2. The tenant's tool policy allows it, for example:

```json
{"rules": [{"effect": "allow", "provider": "weather"}, {"effect": "allow", "provider": "papers"},
           {"effect": "allow", "provider": "web", "tool": "fetch"}],
 "server_tools": ["weather", "papers"],
 "tools": [{"provider": "web", "name": "fetch", "risk": 1, "egress": true,
            "args": {"url": {"kind": "url", "allow": ["*.go.kr", "en.wikipedia.org"]}}}]}
```

A call whose arguments the gateway refuses (schema, path / URL rules), or a name no tool has (Qwen3
writes `web_search` for `web__search`), is not run: the model gets the reason (for a name, the tool
names) as the tool's result and may call again or answer.

`web.search` tries the `ddgs` backends in `QML_WEB_BACKENDS` (default `yahoo,auto`), each twice: from
the H200 host DuckDuckGo's html endpoint timed out on most searches (2026-10-07).

When every call of an answer goes to such tools, qml_serve runs them and continues the session with
their results (docs/manual/tools.md).

A remote MCP server (Streamable HTTP, `http://` or `https://`) goes in the same file with `"kind": "mcp-http"`:
`{"name": "wiki", "kind": "mcp-http", "url": "https://mcp.example.com/mcp", "key_file": "/path/wiki.key"}`
(`key_file`'s first line as the bearer key, optional `"headers"`).

Remote MCP servers can also be added while the server runs, in OpenAI's MCP tool form (docs/manual/tools.md): a tenant
administrator keeps them with `/v1/qml/mcp-connections` (the web UI's administrator menu "MCP 연결" / "MCP connections"),
each `{"type": "mcp", "server_label", "server_url", "server_description", "allowed_tools", "require_approval", "headers",
"authorization", "access"}` (the key sealed by `--kek-file`'s KEK), and a chat request may bring the same object in its
`tools[]` when the tenant's tool policy has `"request_mcp": "allow"`.

## Check

`tests/data/mcp/mock_server.py` is the test server of `test_tool_gate` / `test_m7_server`.

The modules were checked with the official MCP Python SDK client (initialize, tools/list, tools/call).
Results on 2026-10-06 (4090 host):

| tool | result |
|---|---|
| `weather.forecast` | Seoul conditions and three days |
| `news.headlines` | IT headlines |
| `papers.search` | arXiv results |
| `web.fetch` | page text; `https://127.0.0.1/` refused |
| `ocr.read` | test invoice image: "청구서 번호INV-2026-1006 / 합계금액:1,250,000원" (11.8 s with the model load); the same as a scanned PDF (no text layer): page 1 the same text |
| `web.search` | with `ddgs`: results with page text ("부산 오늘 날씨": 부산지방기상청, AccuWeather, ...); without it, DuckDuckGo's page answered with its challenge page and the tool returned that as an error |

Install `ddgs` for the Python that runs `web.py`, for example `pip install --target /opt/qml/pylib ddgs` and
`"env": {"PYTHONPATH": "/opt/qml/pylib"}` in its `--mcp-config` entry.
