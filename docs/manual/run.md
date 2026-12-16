<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc. All rights reserved.
-->
# Running qml-engine

How to start `qml_serve` (the engine with its HTTP server), the options by purpose, the environment variables, the
console program `qml_cli`, and complete example command lines. Building is described in [install.md](install.md).

## 1. Starting `qml_serve`

```
qml_serve --model M.gguf|HF_DIR --store DIR [options]
```

- `--model` and `--store` are required. `--store` is the folder of the session store; put it on a local disk, not on a
  network file system.
- `qml_serve --help` prints every option with its meaning and default. `qml_serve --options` prints one line per option
  (name, value form, default, kind, example, meaning), tab separated.
- An unknown option, a value out of range, or options that need each other but are given alone stop the start with a
  message. Options that do nothing without another option are reported as warnings at start.
- The start log names the options given.
- `SIGINT` / `SIGTERM` stop the server gracefully: running turns are closed and stored.
- Without `--api-key-file` (key authentication), the server only accepts `--host` values on the loopback address
  (`127.0.0.1`, `::1`, `localhost`); on other addresses it refuses to start.

## 2. Options

The tables list the options for operation. Options the program marks as experiment, reproduction, compatibility or
development are left out; `qml_serve --help` lists them by kind.

### 2.1 Model and files

| Option | Default | Meaning |
|---|---|---|
| `--model M.gguf\|HF_DIR` | required | the model: a GGUF file (the first part of a split file) or a Hugging Face folder ([convert.md](convert.md)) |
| `--store DIR` | required | session store: SQLite metadata and LMDB payload |
| `--store-pg SOCKET_DIR:DATABASE` | SQLite | session metadata in PostgreSQL; the payload stays under `--store` |
| `--image-dir D` | `HF_DIR/.qml` | where the weight images of Hugging Face folders are kept |
| `--image-dtype keep\|f16\|bf16\|q8_0` | `keep` | matrix type of the weight images |
| `--vision F` | none | the model's vision file (mmproj GGUF): images go to the model as images |
| `--video-fps N` | `2` | with `--vision` on a Qwen3-VL vision file: frames taken per second of a video (0.1 .. 30) |
| `--video-max-frames N` | `32` | with `--vision` on a Qwen3-VL vision file: most frames taken from a video (2 .. 768) |
| `--image-cache-mb N` | `4096` | with `--vision`: encoder output of images and videos kept in host memory for later requests, MiB |
| `--chat-template-file F` | the model's | a Jinja chat template in place of the model's own |
| `--model-spec-dir D` | built-in only | model spec files added to or replacing the built-in ones |
| `--chat-spec-dir D` | built-in only | chat format spec files added to or replacing the built-in ones |
| `--backend cuda\|cpu` | `cuda` | compute backend; models run on `cuda` only |

### 2.2 Network and authentication

| Option | Default | Meaning |
|---|---|---|
| `--host H` | `127.0.0.1` | address to listen on |
| `--port P` | `8080` | port, 1 .. 65535 |
| `--io-threads N` | `2` | HTTP threads |
| `--max-body-mb N` | `4` | request body limit including uploads, MiB (1 .. 1024) |
| `--cors-origin *\|ORIGIN[,ORIGIN]` | off | allow browsers of other origins |
| `--auth key\|jwt\|gateway[,..]` | `key` | identity verification, or a comma-separated list of modes |
| `--api-key-file F` | none | API keys, one per line: `KEY`, `TENANT KEY` or `TENANT KEY ROLE` |
| `--auth-file F` | none | `jwt`: the JWKS file; `gateway`: the HMAC secret (not used in key mode) |
| `--jwks-file F` | none | the JWKS of `jwt` mode when several modes are listed |
| `--gateway-secret-file F` | none | the HMAC secret of `gateway` mode when several modes are listed |
| `--jwt-issuer ISS` | none | `jwt`: required issuer |
| `--jwt-audience AUD` | none | `jwt`: required audience |
| `--tenant T` | `default` | tenant of requests that name none |
| `--price-file F` | none | JSON prices (`in_per_mtok`, `out_per_mtok`, `gpu_per_hour`) for the session cost endpoint |

Keys, tenants, roles and gateway authentication are described in [accounts.md](accounts.md). The API key is read from a
file, never from the command line.

Encryption of stored sessions (for sessions created with the encryption option):

| Option | Default | Meaning |
|---|---|---|
| `--kek-file F` | none | key encryption key: 32 bytes or 64 hex digits |
| `--anchor-file F` | `<store>/state.anchor` | state anchor, with `--kek-file` (another volume recommended) |
| `--kek-pkcs11-module F` | none | keys through a PKCS#11 HSM instead of `--kek-file`: the HSM vendor's module (`.so`) |
| `--kek-pkcs11-token LABEL` | none | the token's label |
| `--kek-pkcs11-pin-file F` | none | file with the token's user PIN |
| `--kek-pkcs11-key LABEL` | none | label of the HSM's AES key that wraps the keys |
| `--kek-wrapped-file F` | none | the wrapped keys, one per line; the first is the current one |
| `--kek-new` | off | makes a new key in the HSM, prints its wrapped line and exits |

The four `--kek-pkcs11-*` options go together. `--kek-file` and `--kek-pkcs11-module` cannot be used together.

### 2.3 Slots, context and batching

| Option | Default | Meaning |
|---|---|---|
| `--slots N` | `4` | sessions resident on the GPU at once |
| `--ctx N` | the model's trained length | context length of a session |
| `--batch N` | `8192` on GPUs of 80 GiB or more, else `512` | tokens per pass while sessions decode |
| `--prefill-batch N` | `8192` on GPUs of 80 GiB or more, else `2048` | tokens per pass while nothing decodes |
| `--max-queued N` | `64` | queued requests per tenant at most; `0` = no limit |
| `--kv-wait-ms N` | `30000` | a request the KV pool cannot hold waits up to N ms, then ends with HTTP 503; `0` = no wait |
| `--stall-ms N` | `0` | a streamed chat that produced a token and then none for N ms is stopped; `0` = off |
| `--batch-invariant on\|off` | `on` | `on`: a request's results do not depend on the other requests of its batch; `off`: faster kernels |
| `--graph-cache N` | `64` | decode-step CUDA graphs kept (1 .. 4096) |
| `--warm-up on\|off` | `off` | `on`: two internal requests load the kernels before the server takes requests |
| `--share-scope none\|tenant\|global` | `none` | shared KV prefix (system text) between sessions of the same tenant or of any tenant, for tenants without a stored policy |
| `--conv-branch on\|off` | `off` | a request that repeats an earlier point of a session reads that session's stored KV instead of computing the history again |

### 2.4 GPU memory and experts

| Option | Default | Meaning |
|---|---|---|
| `--kv-dtype f16\|int8` | `f16` | K and V rows on the GPU; `int8` uses about 0.56 of the memory, with slightly different values. `int8` needs an sm90 GPU, a model of head width 128 with at most 8 KV heads, `--batch-invariant off` and `--kv-store raw` |
| `--weight-cache-mb N` | `0` | GPU memory (MiB) for the BF16 form of quantized weights used by prefill; `0` = off |
| `--gpus N` | `1` | GPUs the model's layers are split over (1 .. 16) |
| `--expert-host on\|off\|lend\|hybrid` | `off` | MoE experts in pinned host memory with a GPU cache of recently used experts: a MoE model larger than the GPU runs. `lend`: also places the prefill buffers in that cache memory. `hybrid`: experts and n-gram tables placed within a host memory budget (2.4.1); not with `--ple-host` |
| `--expert-host-cpu N` | `0` | with `--expert-host`: N CPU threads compute the experts missing from the GPU cache; `0` = off |
| `--expert-peer on\|off` | `off` | with `--expert-host` and `--gpus 2` or more: the next GPU fetches half of the missing experts and writes them over NVLink |
| `--ple-host on\|off\|file` | `off` | tables of a per-layer embedding in pinned host memory (`on`) or left in the model file's mapping (`file`) |
| `--expert-store PATH` | none | DeepSeek-V4.1: the LMDB store of its routed experts; needs `--engram` |
| `--engram PATH` | none | DeepSeek-V4.1: its engram hash table; needs `--expert-store` |
| `--expert-store-cpu N` | `0` | with `--expert-store`: N CPU workers compute the experts held in host memory (needs AVX-512 BF16) |

`--expert-store` cannot be combined with `--expert-host` or with `--gpus` above 1. Details and sizing:
[multi-gpu.md](multi-gpu.md); the DeepSeek-V4.1 files: [convert.md](convert.md).

On a GPU that shares its memory with the CPU (Jetson AGX Orin) `--expert-host` makes no GPU cache: the GPU reads the
experts where they are in host memory, as fast as its own memory, and a cache copy would only read and write the same
memory again. Nothing to set; other GPUs are not affected.

#### 2.4.1 Host memory (RAM)

With `--expert-host` the experts live in host memory, and pinned host memory cannot be given back while the server runs.
Plan the host RAM from the table below; the machine's other processes need their share on top.

| Model | Setting | Host memory the server takes | Host RAM to plan |
|---|---|---|---|
| Qwen4-35B-A3B Q8_0 | `--expert-host on --ple-host file` | experts 35.5 GB pinned, and the n-gram tables (21.8 GB) in the page cache as rows are read: up to about 59 GB | 96 GB or more |
| Qwen4-35B-A3B Q8_0 | `--expert-host on --ple-host on` | experts and n-gram tables pinned, about 59 GB from the start | 96 GB or more |
| Qwen4-35B-A3B Q8_0 | `--expert-host hybrid` | within the budget; RTX 4090 host (62 GB): 36.3 GB (experts pinned, n-gram rows from the file) | 64 GB |

`--expert-host hybrid` works out a budget at the start: the smaller of the container's limit and the memory available then,
less min(48 GiB, a quarter of the machine's memory). In that budget:

1. the n-gram tables (Qwen4) are pinned only when they and every expert fit; otherwise the rows a token needs (about 2 KB,
   16 rows) come from a 1 GiB row cache, else from the model file's mapping, and the mapping's pages are let go every
   256 MB of reads (they stay only in the kernel's page cache, which gives them back under memory pressure);
2. the experts are pinned while they fit what is left; otherwise GPU / RAM tiers: each expert in a GPU slot or a pinned RAM
   slot, swapped on use (slower decode). The model file's pages read while placing them are let go. When the GPU memory
   left past the prefill buffers holds fewer cache slots than one decode step's experts (slots x top-k x the layers with experts: they share the cache; a GPU of 8 GB), the
   buffers are lent to the cache as with `lend` (not on a GPU that shares memory with the CPU);
3. when the experts do not fit the GPU slots and the RAM slots together, the server refuses to start.

The answers are the same as with `--expert-host on --ple-host file`. Measured on the RTX 4090 (Qwen4-35B-A3B Q8_0, 4 slots,
ctx 32768; the device and its options in [devices.md](devices.md)):

| | `on` + `file` | `hybrid` | `hybrid`, 8 GB less available |
|---|---|---|---|
| server memory after a 10,303- and an 18,377-token prompt | 43.8 GB (8.2 GB of it n-gram pages) | 37.0 GB | |
| server memory after the short prompts | 36.0 GB | 36.3 GB | 28.9 GB (GPU / RAM tiers) |
| decode, ms a token (5 prompts) | 12.76 - 18.14 | 12.89 - 18.26 | 16.53 - 25.79 |
| first answer, 10,303 / 18,377-token prompt | 10.73 / 12.49 s | 10.79 / 12.40 s | |

### 2.5 Conversation memory

| Option | Default | Meaning |
|---|---|---|
| `--kv-store raw\|int8` | `raw` | stored session KV: `raw` restores bit-identical; `int8` is about half the bytes, restored values differ slightly |
| `--restore-cost on\|off` | `on` | a session is recomputed from its token log when that is faster than reading its stored KV |
| `--restore-min-ms N` | `150` | no stored KV for a session whose prefill takes at most N ms; `0` = every session keeps its KV |
| `--window N` | at `--ctx` and when KV memory runs short | archive the front of the history past N tokens; `0` = off |
| `--tawt-keep N` | `0` (half the window) | tokens kept in the context after archiving |
| `--tawt-repair-first 0\|1` | `1` | repair the context before the turn |
| `--tawt-archive-first 0\|1` | `1` | archive a session about to cross the window after its turn, before the next one |
| `--embed-model F\|none` | `bge-m3-f16.gguf` next to the model | embedding model of memory search; `none` turns memory search off |
| `--rig-k N` | `3` | recalled turns per turn at most (1 .. 32) |
| `--rig-budget N` | `1024` | tokens of recalled turns per turn at most |
| `--rig-long-turn skip\|part\|whole` | `skip` | what to do with a recalled turn longer than `--rig-budget` |
| `--rig-scope chat\|user` | `chat` | search the chat's own earlier turns, or every chat of the user |
| `--rig-cache-mb N` | `1024` | memory-search vectors kept in memory, MiB |
| `--file-inline-tokens N` | `4096` | an attached document of at most N tokens goes into the turn; `0` = the model reads it with a tool |
| `--knowledge-query turn\|history` | `history` | reference data of a follow-up question: also try the session's last question that selected records |

When no embedding model is found, the start log says that memory search is off and which memory options do nothing.
Details: [memory.md](memory.md).

### 2.6 Tools

| Option | Default | Meaning |
|---|---|---|
| `--mcp-config F` | none | tool servers this server runs |
| `--pdf-tool PATH` | PDF refused | the `pdftotext` program, for PDF uploads |
| `--tool-images on\|off` | `off` | with `--vision`: images a server tool returns go to the model in the next tool round |
| `--grammar-ms N` | `5000` | grammar processing time per request, ms; `0` = no limit |

Tool server configuration and tool policies: [tools.md](tools.md).

### 2.7 Generation

| Option | Default | Meaning |
|---|---|---|
| `--n-predict N` | `0` | tokens per answer when the request names none; `0` or `-1` = until the end of the turn |
| `--system TEXT` | none | system text of sessions whose requests bring none (up to 1023 bytes) |
| `--date-line on\|off` | `on` | today's date in the system text of models whose template has none |
| `--mtp-tokens N` | `0` | tokens the model's own multi-token prediction layer proposes per decode step (`0` or `1`; `5`: DeepSeek-V4.1 DSpark drafts with `--expert-store` and `--gpus 2`, see [multi-gpu.md](multi-gpu.md) 4) |
| `--block-char-china on\|off\|auto` | `off` | keep Han ideographs and kana out of answers (`auto`: unless the question uses them) |
| `--block-char-other on\|off\|auto` | `off` | keep letters of other scripts (Cyrillic, Arabic, Thai, ...) out of answers |
| `--image-gen on\|off` | `off` | the tool `image__create` makes pictures on the model's own generation layers (models that have them) |

A request can override `--block-char-*` with `"block_char_china"` / `"block_char_other"`. Image, video and music
generation models: [generation.md](generation.md).

### 2.8 Logging

| Option | Default | Meaning |
|---|---|---|
| `--log-file F` | stderr | engine and server log appended to F |

The log level is set with `QML_LOG_LEVEL` (section 3).

## 3. Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `QML_LOG_LEVEL` | `1` (info) | least level logged: `0` / `debug`, `1` / `info`, `2` / `warn`, `3` / `error` |
| `QML_CPU` | the best the CPU has | highest CPU instruction tier used: `scalar`, `sse42`, `avx2`, `avx512` (x86-64); `scalar`, `armv8` (aarch64: CRC32 + PMULL) |
| `QML_CPU_THREADS` | hardware threads | threads of the CPU backend |
| `QML_RESTORE_THREADS` | 2/3 of the hardware threads, 2 to 8 | copy workers of KV restore and capture |
| `QML_STORE_PG` | unset (SQLite) | as `--store-pg` |
| `QML_IMAGE_DIR` | `<model dir>/.qml` | as `--image-dir` |
| `QML_IMAGE_DTYPE` | kept | as `--image-dtype` (`f16`, `bf16`, `q8_0`) |
| `QML_MODEL_SPEC_DIR` | built-in only | as `--model-spec-dir` |
| `QML_CHAT_SPEC_DIR` | built-in only | as `--chat-spec-dir` |
| `QML_TEXT_DIR` | built-in texts | folder whose `ko.json` / `en.json` replace keys of the texts the model reads |
| `QML_PREFIX_MAP` | `1` | `0`: each new session copies the shared system prefix instead of mapping it read-only |
| `QML_REQ_TRACE` | unset | `1`: one log line per request with the time of each stage (holds the session id) |
| `CUDA_VISIBLE_DEVICES` | all GPUs | standard CUDA variable: which GPUs the process sees |

Where an option and a variable set the same thing (`--threads`, `--store-pg`, `--image-dir`, `--image-dtype`,
`--model-spec-dir`, `--chat-spec-dir`), the option wins. `GET /v1/qml/env` (service and root keys) lists every `QML_*`
variable the engine reads with its value. The diagnosis variables `QML_RIG_TRACE` and `QML_PROMPT_DUMP` write user text
to the log or to files; do not set them on a production server.

## 4. `qml_cli`: chat on the console

`qml_cli` runs the engine without the server. Each line typed is a user turn of one conversation; the answer streams as
it is produced. Ctrl-C stops an answer (the turn is kept), Ctrl-D ends. The conversation is kept in `--store`, which
is created when missing.

| Option | Default | Meaning |
|---|---|---|
| `--model M.gguf\|HF_DIR` | required | as `qml_serve` |
| `--store DIR` | required | as `qml_serve` |
| `--ctx N` | the model's trained length | context length |
| `--system TEXT` | none | system text |
| `--n-predict N` | `0` | tokens per answer at most; `0` or `-1` = until the end of the turn |
| `--gpus N` | `1` | as `qml_serve` |
| `--mtp-tokens N` | `0` | as `qml_serve` |
| `--expert-host on\|off\|lend\|hybrid` | `off` | as `qml_serve` |
| `--ple-host on\|off\|file` | `off` | as `qml_serve` |
| `--embed-model F\|none` | `bge-m3-f16.gguf` next to the model | as `qml_serve` |
| `--date-line on\|off` | `on` | as `qml_serve` |
| `--chat-template-file F` | the model's | as `qml_serve` |
| `--log-file F` | none | engine log (info and up) to F; the screen keeps `qml_cli`'s own lines |
| `--block-char-china on\|off` | `on` | no Han ideographs or kana in answers |
| `--block-char-other on\|off` | `on` | no letters of other scripts in answers |
| `--think on\|off` | `off` | the model reasons before it answers; the reasoning is counted, not shown |
| `--temp T` | model's recommended, else OpenAI's | temperature, `0` = greedy .. `2` |
| `--top-p P` | as above | nucleus sampling (0 < P <= 1; `1` = off) |
| `--top-k K` | as above | keep the K most likely tokens (`0` = off .. 1000) |
| `--min-p P` | as above | drop tokens below P times the most likely one's probability |
| `--repeat-penalty R` | as above | lower tokens already in the conversation (`1` = off .. `2`) |
| `--seed N` | from the clock | random seed |

Note the two differences from `qml_serve`: `--block-char-*` are `on` by default and accept only `on` or `off`. Without
`--log-file`, the engine logs warnings and errors only unless `QML_LOG_LEVEL` is set.

```
qml_cli --model /data/models/qwen3-8b/qwen3-8b-Q8_0.gguf --store /data/qml/cli-store --ctx 8192
```

### 4.1 `qml_cli --server`: chat with a running server

With `--server`, `qml_cli` loads no model: each line goes to a running `qml_serve` (or any OpenAI-compatible server) as
`/v1/chat/completions` with the whole conversation so far, and the answer streams to the console. Use it to talk to a
model that is already serving without loading it a second time (a large model can take minutes to load and needs its own
GPU memory).

| Option | Default | Meaning |
|---|---|---|
| `--server URL` | none | `http://HOST:PORT` or `https://HOST:PORT` (a trailing `/v1` is accepted); HTTPS certificates are checked against the system's trusted roots |
| `--api-key-file F` | none | the server's API key, the first line of F, sent as `Authorization: Bearer` |

`--system`, `--n-predict` (as `max_tokens`), `--think` (as `chat_template_kwargs.enable_thinking`) and the sampling
options go into each request. `--model`, `--store` and the engine options are not used; the server keeps the session
under the user its key belongs to. At start `qml_cli` reads `/v1/models` (the model's id, and a check of the address
and the key). Ctrl-C stops an answer and keeps the part received; a turn the server refuses (for example a wrong key:
`HTTP 401`) is not kept. The statistics line shows the generated and prompt tokens from the server and the times measured
on the client.

```
qml_cli --server http://127.0.0.1:8080 --api-key-file /etc/qml/client.key --temp 0
```

## 5. Example command lines

One GPU, a GGUF model, API keys, reachable from the network:

```
qml_serve --model /data/models/qwen3-32b/qwen3-32b-Q8_0.gguf --store /data/qml/store \
          --host 0.0.0.0 --port 8080 --api-key-file /etc/qml/api-keys \
          --slots 8 --ctx 32768 --log-file /var/log/qml/qml.log
```

A Hugging Face folder (the first start writes a weight image; see [convert.md](convert.md)), with its vision file:

```
qml_serve --model /data/models/Qwen3-VL-30B-A3B-Instruct --store /data/qml/store \
          --image-dir /data/qml/images --vision /data/models/Qwen3-VL-30B-A3B-Instruct/mmproj-F16.gguf \
          --slots 4 --ctx 16384
```

A large MoE model on a GPU smaller than the model: experts in host memory with a GPU expert cache, per-layer
embedding tables read from the model file:

```
qml_serve --model /data/models/moe/model-Q8_0-00001-of-00002.gguf --store /data/qml/store \
          --ctx 8192 --expert-host on --ple-host file
```

Two GPUs: the layers split over both GPUs, experts in host memory, missing experts fetched over both PCIe links:

```
qml_serve --model /data/models/moe-large --store /data/qml/store \
          --gpus 2 --expert-host on --expert-peer on --slots 4 --ctx 32768
```

Sizing and the choice between these setups: [multi-gpu.md](multi-gpu.md).
