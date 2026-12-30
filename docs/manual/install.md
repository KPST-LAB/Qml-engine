<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Install and run

Everything needed to build qml-engine, start it and use it: requirements (with host memory per device and model), the
build, the first start, the conversation memory (TAWT, RIG) and its defaults, the first requests, and every option of
`qml_serve`. The other manuals explain single features in more depth (see [README.md](README.md)).

## Install with pip

```
python3 -m venv qml              # Ubuntu: apt install python3-venv; "uv venv qml" and "uv pip install" work as well
qml/bin/pip install qml-engine
qml/bin/qml_setup
```

| | |
|---|---|
| System | Linux x86-64 with glibc 2.35 or newer (Ubuntu 22.04 or newer, also under WSL2) |
| GPU | RTX 30 and RTX 40 series, RTX A6000, H100, H200, B200; Jetson and other GPUs: build from source (section 1) |
| Driver | 580 or newer |
| Disk | about 2 GB, and the model |

`qml_setup` asks for the language, the screen (web UI, command line, API only), the use (one person or several), characters to
keep out of answers, the conversation memory (RIG), the model and the tools. It works out the rest (GPUs, MoE placement,
sessions, context length, ports), prints the engine command and starts. It finds models in `~/.qml/models`, `./models` and the
current folder.

| Command | What it does |
|---|---|
| `qml_setup` | the questions, then the start |
| `qml_setup start` | starts with the kept answers, until Ctrl-C |
| `qml_setup show` | prints the kept answers as an engine command |
| `qml_serve`, `qml_cli`, `qml_convert` | the engine's programs, with every option of this manual |

- The answers, the sessions and downloaded models are in `~/.qml`.
- The web UI asks for a login, also for one person; the command line and the API of a personal set-up do not.
- On the command line `qml_setup` starts `qml_cli` with `--temp 0`, as the web UI: the same question gets the same answer. For
  another value run the command of `qml_setup show` with your own `--temp`.
- H100, H200 and B200 have no video encoder: `qml_setup` offers to download OpenH264 from Cisco for generated videos. Videos
  made with the pip package have no sound track; a build from source with FFmpeg has it.
- A newer version: `qml/bin/pip install -U qml-engine`.

## Run: options and examples

```
qml_serve --model MODEL --store STORE_DIR [options]
```

The main options. TAWT and RIG, the conversation memory, are on by default; the values below are the defaults.

| Group | Option | Default | Meaning |
|---|---|---|---|
| Required | `--model F\|DIR` | | the model: a GGUF file or a Hugging Face folder |
| Required | `--store DIR` | | the session store (conversations, KV cache, memory index); a local disk, the folder must exist |
| TAWT | `--window N` | `--ctx` | a conversation that passes N tokens has its front moved to the archive; `0` = TAWT off |
| TAWT | `--tawt-keep N` | half the window | tokens kept in the context after archiving |
| RIG | `--embed-model F\|none` | `bge-m3-f16.gguf` next to the model | the embedding model of memory search; `none` = RIG off |
| RIG | `--rig-k N` | `3` | archived turns put back in front of a question, at most (1 .. 32) |
| RIG | `--rig-budget N` | `1024` | tokens of those turns, at most |
| RIG | `--rig-scope chat\|user` | `chat` | search the chat's own earlier turns, or every chat of the user |
| RIG | `--rig-long-turn skip\|part\|whole` | `part` | a recalled turn longer than `--rig-budget` |
| RIG | `--rig-live-fact on\|off` | `on` | a fact asked about that is still in the context goes in again, alone, in front of the question |
| Sessions | `--slots N` | `4` | sessions on the GPU at once (users decoding together) |
| Sessions | `--ctx N` | the model's trained length | context length of a session |
| Network | `--host H`, `--port P` | `127.0.0.1`, `8080` | listen address; another address needs `--api-key-file` |
| Network | `--api-key-file F` | none | API keys, one per line |
| Network | `--auth gateway --gateway-secret-file F` | | behind the web UI in `ui/` (accounts, personal keys) |
| Large models | `--expert-host on\|lend\|hybrid` | `off` | MoE experts in host memory with a GPU cache: a model larger than the GPU runs |
| Large models | `--ple-host on\|file` | `off` | per-layer embedding tables (Qwen4: n-gram tables, about 20 GB in a Q8_0 file) in host memory or read from the model file; Qwen4-35B-A3B Q8_0 on a 48 GB GPU needs `on` |
| Large models | `--gpus N` | `1` | the model's layers split over N GPUs |
| Speed | `--mtp-tokens N` | `0` | tokens proposed per step by the model's own multi-token prediction layer |
| Speed | `--draft-lookup on\|off` | `off` | `on`: faster answers that repeat text of the conversation (a file or letter with changes); same answers. Qwen4: together with `--mtp-tokens 1` |
| Speed | `--batch-invariant on\|off` | `on` | `off`: faster kernels; a request's result may then depend on the other requests of its batch |
| Tools | `--mcp-config F` | none | tool servers (weather, news, files) the model may call |
| Tools | `--tool-rounds N` | 4 | how many times one request may call server tools and go on with their results (1 to 64). Raise it, for example to 16, for questions that need many searches; such an answer takes longer |
| Logging | `--log-file F` | stderr | engine and server log |

`qml_serve --help` prints every option with its default.

Two samples on one machine: a plain local run, and the same model with the conversation memory (TAWT and RIG).
Both answer on `http://127.0.0.1:8080/v1` (any OpenAI client) and need nothing else from the client.

**Sample 1. Plain local run (conversation memory off)**

```
mkdir -p store
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --ctx 8192 \
                --window 0 --embed-model none
```

| Parameter | Value | Meaning |
|---|---|---|
| `--model` | `models/Qwen3-8B-Q8_0.gguf` | the model file |
| `--store` | `./store` | the session store (the folder must exist) |
| `--ctx` | `8192` | tokens a session holds |
| `--window` | `0` | TAWT off: nothing is archived; a conversation has to fit in `--ctx` |
| `--embed-model` | `none` | RIG off: no turn is indexed or put back |

```
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

**Sample 2. The same model with TAWT and RIG**

```
hf download CompendiumLabs/bge-m3-gguf bge-m3-f16.gguf --local-dir models   # once, 1.2 GB
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --ctx 4096 \
                --window 4096 --tawt-keep 2048 --tawt-repair-first 1 --tawt-archive-first 1 \
                --embed-model models/bge-m3-f16.gguf --rig-k 3 --rig-budget 1024 --rig-scope chat \
                --rig-long-turn part --rig-live-fact on --rig-cache-mb 1024
```

| Parameter | Value | What happens |
|---|---|---|
| `--ctx` | `4096` | a session holds at most 4,096 tokens (small, so that the memory is seen working soon) |
| `--window` | `4096` | TAWT: when a conversation would pass 4,096 tokens, its oldest turns are moved, whole, to the archive in the store |
| `--tawt-keep` | `2048` | TAWT: about 2,048 tokens of the newest turns stay in the context after the move |
| `--tawt-repair-first` | `1` | TAWT: before a turn the session's context is repaired from the stored conversation |
| `--tawt-archive-first` | `1` | TAWT: a session that will pass the window is archived right after its turn, so the next question does not wait |
| `--embed-model` | `models/bge-m3-f16.gguf` | RIG: every finished turn is indexed with this embedding model and by its words |
| `--rig-k` | `3` | RIG: at most 3 archived turns that match a new question are put back in front of it |
| `--rig-budget` | `1024` | RIG: those turns take at most 1,024 tokens |
| `--rig-scope` | `chat` | RIG: only the same chat's earlier turns are searched (`user`: every chat of the user) |
| `--rig-long-turn` | `part` | RIG: of an archived turn longer than `--rig-budget`, the part that matches the question best goes in (`skip`: left out, `whole`) |
| `--rig-live-fact` | `on` | RIG: a fact asked about that is still in the context goes in again, alone, in front of the question |
| `--rig-cache-mb` | `1024` | RIG: search vectors kept in host memory, MiB |

These are the default values for `--ctx 4096`: `build/qml_serve --model ... --store ... --ctx 4096` with
`bge-m3-f16.gguf` next to the model runs the same way. The start log shows `RIG embedding encoder ...`.

```
# 1. a fact; the answer's "qml" object gives the session_id (1 in a new store; use yours below)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "My room code is K-4417."}]}'

# 2. long answers in that session until "qml" shows archived_tokens above 0 (TAWT archived the first turn)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "session_id": "1", "messages": [{"role": "user", "content": "Explain the history of the printing press in 600 words."}]}'

# 3. the archived fact: "qml" shows injected_tokens above 0 and the answer is K-4417 (RIG put the turn back)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "session_id": "1", "messages": [{"role": "user", "content": "What was my room code?"}]}'
```

Measured with Qwen3-8B: the fifth long answer showed `archived_tokens` 1,765, the question after it `injected_tokens`
92 and "Your room code is K-4417."

Other setups (the memory parameters as in Sample 2, here only `--embed-model` given):

```
# a server for other programs on the network, 8 users, API keys
build/qml_serve --model models/qwen3-32b-Q8_0.gguf --store /data/qml/store --embed-model models/bge-m3-f16.gguf \
          --host 0.0.0.0 --port 8080 --api-key-file /etc/qml/api-keys --slots 8 --ctx 32768

# a MoE model larger than a 24 GB GPU: experts in host memory
build/qml_serve --model models/Qwen4-35B-A3B-Q8_0.gguf --store ./store --embed-model models/bge-m3-f16.gguf \
          --slots 1 --ctx 8192 --expert-host on --ple-host file

# two GPUs
build/qml_serve --model models/moe-large --store ./store --embed-model models/bge-m3-f16.gguf \
          --gpus 2 --expert-host lend --expert-peer on --slots 4 --ctx 32768
```

A response shows what the memory did in its `qml` object: `archived_tokens` (TAWT) and `injected_tokens` (RIG);
`RIG off: ...` in the start log means the embedding model was not found.

Building is in section 1 (step by step) and section 3; how TAWT and RIG work and how to see them work: section 5;
the options: section 8 (`qml_serve --options` also lists the experimental and compatibility ones).

## 1. Step by step

From a new Linux machine with an NVIDIA GPU to a working server. Every command can be copied as it is; replace only
what is in capitals. Ubuntu 22.04 or 24.04 is assumed. Ubuntu 20.04 lacks OpenSSL 3 and CMake 3.22 in its packages:
build OpenSSL 3, install CMake with `pip install cmake`, and pass `-DOPENSSL_ROOT_DIR=...` in step 3.

### Step 1. Check the GPU

```
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

The build finds this number by itself (step 3). As `QML_SM` it is the compute capability without the dot: `8.9` → `89`. Supported: `110` (Jetson AGX Thor), `100` (B200), `90` (H200), `89` (RTX 4090,
RTX 40 series), `86` (RTX A6000, RTX 30 series), `87` (Jetson AGX Orin), `80` (A100). If `nvidia-smi` is missing, install the NVIDIA
driver first.

### Step 2. Install the build tools and libraries

```
sudo apt update
sudo apt install -y build-essential git cmake ninja-build python3 python3-pip \
                    libsqlite3-dev liblmdb-dev libssl-dev libevent-dev
```

Install the CUDA Toolkit 13 from NVIDIA's download page (choose Linux, your distribution, "deb (network)") and add it to
the path:

```
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version          # must say release 13.x
```

On a Jetson the CUDA Toolkit comes with JetPack: check `nvcc --version` under `/usr/local/cuda/bin`.

If `nvcc --version` shows an older release, an old toolkit comes first in the path (for example `/usr/bin/nvcc`): put
the CUDA 13 `bin` folder first, or pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc
-DCUDAToolkit_ROOT=/usr/local/cuda-13.0` in step 3. Give both when an older toolkit is installed from the system
packages (`nvidia-cuda-toolkit`): without `CUDAToolkit_ROOT` CMake can pick its old `libcudart.so` and the link fails
with `undefined reference to __cudaLaunchKernel`.

Optional: cuDNN 9 with its frontend headers (faster prompt processing), and `libpq-dev` (PostgreSQL store). Section 2
lists every requirement.

### Step 3. Build

```
cd qml-engine
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release                   # finds the GPU of step 1
cmake --build build
ls build/qml_serve                                                          # the server program
```

The configure step prints the GPU generation it took, for example `qml: QML_SM 89`. Give it yourself with `-DQML_SM=89` when
you build for another machine, when the machine has GPUs of several generations, or when `nvidia-smi` sees none.

Build from the whole checkout: CMake also reads `docs/qml-openapi.yaml`. A build takes about
2 minutes on 48 cores and up to 30 minutes on a small machine. With little memory on the machine,
limit the parallel jobs: `cmake --build build -j 4`. The build prints several hundred compiler
warnings (most of them `-Wold-style-cast`); they are expected. The build succeeded when `build/qml_serve` exists.

### Step 4. Get a model and the memory model

The server needs a language model, and the embedding model bge-m3 for the conversation memory (RIG). Put both in one
folder; the server finds `bge-m3-f16.gguf` next to the model by itself.

```
pip install -U "huggingface_hub[cli]"
mkdir -p models
hf download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q8_0.gguf --local-dir models          # 8.7 GB
hf download CompendiumLabs/bge-m3-gguf bge-m3-f16.gguf --local-dir models      # 1.2 GB
```

With an older `huggingface_hub`, use `huggingface-cli download` with the same arguments.

Without `bge-m3-f16.gguf` the server still runs; only RIG is off. Larger models and models larger than the GPU:
[convert.md](convert.md), [multi-gpu.md](multi-gpu.md); host memory: section 2.4. Models with per-layer embedding
tables (Qwen4-35B-A3B: about 20 GB of n-gram tables) need `--ple-host on` (or `file`) on GPUs smaller than their weights:
Qwen4-35B-A3B Q8_0 on a 48 GB GPU stops at start without it (`QML_ERR_NO_MEMORY ... no device memory is left for the
KV pool`, 55.9 GiB of weights) and starts with it (35.6 GiB on the GPU).

### Step 5. Start the server for yourself

```
mkdir -p store
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store \
                --embed-model models/bge-m3-f16.gguf --rig-k 3 --rig-budget 1024 --rig-scope chat
```

The conversation memory options are written out here with their default values: TAWT is on with the window equal to
the context (`--window`, `--tawt-keep` half of it) and RIG uses the embedding model of step 4 (section 5). They may be
left out: the server finds `bge-m3-f16.gguf` next to the model by itself. The start log shows `RIG embedding encoder
...`; `RIG off: ...` means the embedding model was not found. The store folder must exist; the server does not make it. Leave the server running. It listens on `127.0.0.1:8080` and accepts any request from this machine without a key. In a second
terminal:

```
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "My room code is K-4417."}]}'
```

The answer ends with `"qml": {"session_id": "1", ...}` (also in the response header `X-QML-Session`). Send the next turn
with that session and only the new question:

```
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "session_id": "1", "messages": [{"role": "user", "content": "What is my room code?"}]}'
```

The answer knows K-4417: the server keeps the conversation. A client that sends the whole message list every time (most
OpenAI clients) needs nothing: the server finds the stored part; such a client names each of its chats with `chat_id`.
The `model` field may be any name; the server serves its one model. Qwen3 models think before they answer: a small
`max_tokens` can be used up by the thinking and leave the answer empty; leave it out or give it room (1,000 or more). Stop the server with Ctrl+C; the conversations stay
in `./store` and continue after the next start.

### Step 6. Turn on tools (weather, news)

The tool servers are Python programs in `tools/mcp/`; weather and news need nothing but Python and Internet access.
Write `mcp.json` in the `qml-engine` folder and start the server from there: the paths `tools/mcp/...` are read from the
folder the server starts in (a tool program that is not found gives only a WARN line in the log):

```json
{"servers": [
  {"name": "weather", "command": ["python3", "tools/mcp/weather.py"], "timeout_s": 30},
  {"name": "news", "command": ["python3", "tools/mcp/news.py"], "timeout_s": 30}
]}
```

```
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --mcp-config mcp.json \
                --embed-model models/bge-m3-f16.gguf
```

On a server for yourself (step 5: no key file, `127.0.0.1`) every tool of `mcp.json` is allowed at once. Ask
"What is the weather in Seoul?" and the answer uses the weather tool. On a server for other people (steps 7 and 8) a
tool works only when the tenant's tool policy allows it. Other tools and their programs: [tools.md](tools.md).

### Step 7. Open the server to other programs with an API key

Make a key and a key file. A line is `KEY` (a user key) or `TENANT KEY ROLE`:

```
KEY=$(openssl rand -hex 32)
ADMIN=$(openssl rand -hex 32)
printf '%s\n' "default $KEY user" "default $ADMIN tenant" > keys.txt
chmod 600 keys.txt
echo "user key: $KEY"; echo "administrator key: $ADMIN"
```

```
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --mcp-config mcp.json \
                --embed-model models/bge-m3-f16.gguf --host 0.0.0.0 --api-key-file keys.txt
```

`0.0.0.0` opens the port on every network address of the machine. On a machine with a public address, put a firewall
in front, or keep `127.0.0.1` and reach the server through the web UI or a tunnel. Run the key commands and the request
below in the same terminal (they use the variables `$KEY` and `$ADMIN`).

Clients send `Authorization: Bearer KEY` and name their user with `X-QML-User` (each user's conversations stay apart).
Allow the weather and news tools for the tenant `default` with the administrator key:

```
curl -X PUT http://127.0.0.1:8080/v1/qml/tenants/default/tools -H "Authorization: Bearer $ADMIN" \
  -H 'Content-Type: application/json' \
  -d '{"rules": [{"effect": "allow", "provider": "weather"}, {"effect": "allow", "provider": "news"}],
       "server_tools": ["weather", "news"]}'
```

Keys, tenants and roles: [accounts.md](accounts.md). The policy fields: [tools.md](tools.md) section 5.

### Step 8. A server for many people with the web UI

The web UI (in `ui/`, Python only) gives every person an account, a login and a personal API key. The engine trusts only
the web UI, by a shared secret:

```
openssl rand -hex 32 > gw.secret && chmod 600 gw.secret
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --mcp-config mcp.json \
                --embed-model models/bge-m3-f16.gguf --auth gateway --gateway-secret-file gw.secret
```

On a Jetson AGX Orin 32 GB add the options of [devices.md](devices.md) section 4 (for example `--expert-host on
--ple-host file --ctx 4096 --prefill-batch 512`).

Write `ui/config.json`. Paths in it are read from the `ui` folder: `../gw.secret` is the file made above in the
`qml-engine` folder. `"host": "0.0.0.0"` lets other computers open the web UI; to use it only on this machine, write
`"host": "127.0.0.1"` and open `http://127.0.0.1:8120`.

```json
{"host": "0.0.0.0", "port": 8120, "tenant": "default", "signup": "approve",
 "engines": [{"id": "engine1", "title": "QML", "url": "http://127.0.0.1:8080", "auth": "gateway", "secret_file": "../gw.secret"}]}
```

```
cd ui && ./run.sh
```

To choose the first administrator's password yourself, put it in a file readable only by you and start with
`./run.sh --admin-password-file /path/to/admin.pw` (read only at the first start, when no administrator exists).

1. Without that file, the log of the first start prints the administrator `admin` and a temporary password once. Open
   `http://THIS-MACHINE:8120`, log in, and change the password under **Account · API key**. The engines screen shows
   the engine as running.
2. People sign up; approve them under **Users** (`"signup": "approve"`).
3. Each person makes a personal API key (`qck_...`) under **Account · API key**; it is shown once. OpenAI clients then use
   `base_url=http://THIS-MACHINE:8120/v1`, `api_key=qck_...`.
4. Tools: when the tenant has no tool policy yet, the web UI puts one that allows weather and news. A policy already
   stored (step 7) is kept as it is.

A forgotten password (also the administrator's) is set again on this machine, with the web UI running or not; every
login of that account ends at its next request:

```
cd ui
./run.sh --reset-password admin                                       # prints a new temporary password once
./run.sh --reset-password admin --password-file /path/to/new.pw       # or: the password from a file
```

Inside a container (Docker, WSL2 with Docker Desktop) the web UI is reached from the host only through a published
port: start the container with `-p 8120:8120` and set `"host": "0.0.0.0"`, or keep `127.0.0.1` and forward the port
over SSH (`ssh -N -L 8120:127.0.0.1:8120 USER@CONTAINER`). Put the web UI behind HTTPS when people reach it over a
network. Everything about the web UI: [web-ui.md](web-ui.md).

### Step 9. See the conversation memory work

Section 5 shows how to see TAWT archive a long conversation and RIG bring an old fact back.

## 2. Requirements

### 2.1 GPUs

The engine runs its own CUDA kernels. Kernels that use the instructions of one GPU generation are grouped in a
*device kind* (`src/device/<kind>/`). **A build is for one GPU generation:** CMake takes it as `QML_SM`, compiles every
library's CUDA code for that nvcc target alone, and builds the device folder of that target, `src/device/sm<QML_SM>/`,
into one `libqml_device_sm<QML_SM>.so`. A target without kernels of its own compiles its kind's sources there (`sm80`, `sm86`,
`sm87` the sm89 kind; `sm110` the sm100 kind). The other folders are not built. At start the engine checks that every GPU it uses is of that generation and refuses otherwise.

| GPU generation | Example GPUs | Compute capability | `QML_SM` | CUDA target | Device kind (`.so`) |
|---|---|---|---|---|---|
| Blackwell (data center) | B200 | 10.0 | `100` | `sm_100a` | sm100 (`libqml_device_sm100.so`) |
| Hopper | H200 | 9.0 | `90` | `sm_90a` | sm90 (`libqml_device_sm90.so`) |
| Blackwell (embedded) | Jetson AGX Thor | 11.0 | `110` | `sm_110a` | sm100 (`libqml_device_sm110.so`) |
| Ada Lovelace | RTX 4090, RTX 4070 Laptop | 8.9 | `89` | `sm_89` | sm89 (`libqml_device_sm89.so`) |
| Ampere (workstation) | RTX A6000, RTX 3090 | 8.6 | `86` | `sm_86` | sm89 (`libqml_device_sm86.so`, Ampere instructions only) |
| Ampere (data center) | A100 | 8.0 | `80` | `sm_80` | sm89 (`libqml_device_sm80.so`, Ampere instructions only) |
| Ampere (embedded) | Jetson AGX Orin | 8.7 | `87` | `sm_87` | sm89 (`libqml_device_sm87.so`) |
| Pascal | TITAN Xp | 6.1 | `61` | `sm_61` | sm61 (`libqml_device_sm61.so`, not in the tree yet) |

Notes:

- `QML_SM` comes from `-DQML_SM=<n>`; else from a `CMAKE_CUDA_ARCHITECTURES` of one value; else from the build host's
  `nvidia-smi` (every GPU of the host the same generation). Several generations, or none seen, stop the configure step.
- A machine with GPUs of two generations needs one build per generation; one process uses GPUs of one generation.
- The DeepSeek-V4.1-Flash executor is built for `QML_SM` 90, 100 and 110 only (see [convert.md](convert.md)); `--expert-store-cpu`
  needs an x86-64 CPU with AVX-512 BF16.
- Models run on the CUDA backend only. A CPU backend exists (`--backend cpu`) but refuses to load a model.

### 2.2 Toolchain

| Item | Version |
|---|---|
| CMake | 3.22 or later |
| Build tool | Ninja (recommended) or Make |
| C++ compiler | C++17 (GCC); the warning set of the build is written for GCC |
| CUDA Toolkit | 13 (built and tested with 13.0) |
| Python 3 | only for one test (`calc`) |

### 2.3 Libraries

| Library | Required | Used for |
|---|---|---|
| CUDA runtime, CUDA driver API, cuBLASLt | yes | kernels, GPU memory, reference matrix multiplies (part of the CUDA Toolkit) |
| OpenSSL (Crypto, SSL) | yes | encryption of stored sessions, TLS client of remote tool servers |
| SQLite 3 | yes | session metadata (default store) |
| LMDB | yes | session payload (stored KV), expert store |
| pthreads | yes | threads |
| libevent (`event_core`, `event_extra`, `event_pthreads`) | for the server | the HTTP server. Without it, `qml_serve` and the server tests are not built |
| cuDNN 9 and cuDNN frontend headers | no | prefill attention through cuDNN SDPA, convolutions of the generation models. Without them, prefill attention runs on the engine's own kernels |
| NVRTC | with cuDNN | the cuDNN frontend compiles some kernels at run time (part of the CUDA Toolkit) |
| PostgreSQL client (libpq) | no | session metadata in PostgreSQL (`--store-pg`). Without it, that store profile is refused |
| FFmpeg libraries (`libavformat`, `libavcodec`, `libswscale`, `libavutil`) | no | video input decoded inside the server process, AAC sound in generated video. Without them, video input is decoded by the `ffprobe` / `ffmpeg` programs |

On Debian or Ubuntu the packages are usually named `libssl-dev`, `libsqlite3-dev`, `liblmdb-dev`, `libevent-dev`,
`libpq-dev` and `libavformat-dev libavcodec-dev libswscale-dev libavutil-dev`. cuDNN 9 and the cuDNN frontend come
from NVIDIA; the frontend is a header-only C++ library (the folder that holds `cudnn_frontend.h`).

### 2.4 Host memory (RAM)

Host memory matters when the experts of a mixture-of-experts model live in host memory (`--expert-host`, section 8.4):
pinned host memory is taken at the start and kept while the server runs. Plan the host memory as

**experts in host memory + n-gram tables when pinned (Qwen4) + about 8 GB for the engine + what the machine's other
processes need.** With `--expert-host hybrid` the engine sizes itself to what is free at the start (section 8.4.1).

A model that fits the GPU memory needs little host memory (the engine, a few GB).

Measured (2026-12-12 to 12-16):

| Device (host memory) | Model, setting | Host memory the server took | Notes |
|---|---|---|---|
| RTX 4090 (62 GB, shared with other containers) | Qwen4-35B-A3B Q8_0, `--expert-host on --ple-host file` | 36 GB after start (experts 35.5 GB pinned), up to 44 GB after long prompts (n-gram table pages) | runs; with other large processes on the host it ran out of memory once |
| RTX 4090 (62 GB) | Qwen4-35B-A3B Q8_0, `--expert-host hybrid` | 36-37 GB | the recommended setting on this host |
| RTX 4070 Laptop (31 GB, WSL2) | Qwen4-35B-A3B UD-Q4_K_XL, `--expert-host lend --ple-host file --ctx 4096` | about 22.5 GB (experts 21.6 GB pinned); 8.8 GB left | |
| Jetson AGX Orin (32 GB shared by CPU and GPU) | Qwen4-35B-A3B UD-Q4_K_XL, `--expert-host on --ple-host file` | about 27-29 GB including the GPU's share | the limit; see [devices.md](devices.md) section 4 |
| 2 x B200 (2.2 TB, container limit 549.8 GB pinned) | Amazon Ergo 1.1T, `--gpus 2 --expert-host on` | 493 GB pinned (the experts not on the GPUs) | |
| H200 (container limit 256 GiB) | DeepSeek-V4.1-Flash, `--expert-store` | GPU cache, a RAM tier and an SSD store (LMDB, 289 GB of experts); the total host use was not recorded | |

## 3. Build

### 3.1 Basic build

The CMake project is in `src/`. Configure and build in a separate folder:

```
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release        # add -DQML_SM=90 to build for another GPU than this machine's
cmake --build build
```

With cuDNN and its frontend in non-standard folders:

```
cmake -S src -B build -G Ninja \
      -DQML_SM=89 \
      -DQML_CUDNN_ROOT=/opt/cudnn-9 \
      -DQML_CUDNN_FRONTEND_INCLUDE=/opt/cudnn-frontend/include
cmake --build build
```

One build folder per GPU generation, for example `build-sm90`, `build-sm89`. A folder configured before 2026-12-15 with
several `CMAKE_CUDA_ARCHITECTURES` values must be configured again (or removed): the configure step now stops on it.

Every program and shared library is written to the build folder itself (`build/`), not to subfolders. The programs find
the libraries found outside the system folders through their run path, so they run from the build folder without
`LD_LIBRARY_PATH`.

### 3.2 CMake variables

| Variable | Default | Meaning |
|---|---|---|
| `QML_SM` | the compute capability `nvidia-smi` reports on the build host (one generation); none seen: the configure step stops | the GPU generation of the build: `61`, `80`, `86`, `87`, `89`, `90`, `100`, `110` (section 2.1). It sets `CMAKE_CUDA_ARCHITECTURES` (one value) and the device kind |
| `CMAKE_CUDA_ARCHITECTURES` | set from `QML_SM` | given alone with one value, it gives `QML_SM` (`100`, `100a`, `90a`, `89` ...); several values stop the configure step |
| `CMAKE_BUILD_TYPE` | `RelWithDebInfo` | `Release`, `RelWithDebInfo` or `Debug` |
| `QML_CUDNN_ROOT` | empty | cuDNN 9 folder (with `include/` and `lib/` or `lib64/`). Empty: the `CUDNN_ROOT` environment variable, the CUDA Toolkit and the system folders are searched |
| `QML_CUDNN_FRONTEND_INCLUDE` | empty | folder that holds `cudnn_frontend.h`. Empty: the `CUDNN_FRONTEND_INCLUDE` environment variable, the cuDNN include folder and the system folders are searched |
| `QML_CUDNN_INCLUDE_DIR`, `QML_CUDNN_LIB`, `QML_CUDNN_FE_DIR` | found | the folder of `cudnn.h`, the file `libcudnn.so.9` and the folder of `cudnn_frontend.h` as found by the search above; give them directly when the search does not find them |
| `LMDB_LIB`, `LMDB_INCLUDE` | found by CMake | the LMDB library file and the folder of `lmdb.h`, when LMDB is not in a standard place |
| `QML_CUDA_LINEINFO` | `ON` | source line tables in the GPU code, for profilers. No run-time cost; larger binaries |

The libraries of section 2.3 are found with the standard CMake modules (`OpenSSL`, `SQLite3`, `PostgreSQL`,
`CUDAToolkit`); their usual variables such as `OPENSSL_ROOT_DIR` or `CMAKE_PREFIX_PATH` apply.

### 3.3 Build summary

At configure time, and again at every build, CMake prints a summary and writes it to `build/qml_build_summary.txt`:
compiler, CUDA Toolkit version, the GPU architectures, which device kinds were built, whether cuDNN was found, and the
GPU and CPU of the build host. Check it after the first configure:

- `device kinds`: the one device folder of the build (`QML_SM`, its CUDA target, kind and `.so`); it must be your GPU's (section 2.1).
- `cuDNN`: `found` when cuDNN, its library and the frontend headers were all found.
- `CPU tiers`: the CPU code is built for several instruction sets (`scalar`, `sse42`, `avx2`, `avx512`); the widest one
  the running CPU supports is chosen at run time.

CMake also prints a line when libevent is missing (`server and qml_serve not built`) and a line for
cuDNN (`qml_attention: cuDNN ...`).

### 3.4 What gets built

#### Programs

| Program | What it does |
|---|---|
| `qml_serve` | the engine with its HTTP server (OpenAI-compatible API plus session, memory and administration endpoints). Needs libevent |
| `qml_cli` | a chat with a model on the console, without the server |
| `qml_convert` | converts a Hugging Face folder into a weight image ahead of time ([convert.md](convert.md)) |

The build also produces the test programs (`test_*` and others), which are not needed to run the engine.

#### Shared libraries

The engine is split into one shared library per layer. Each library links only the layers below it.

| Library | Content |
|---|---|
| `libqml_common.so` | common functions, CPU code paths, environment settings |
| `libqml_security.so` | encryption, keys, authentication helpers |
| `libqml_store.so` | session store; loads one of the store kinds below |
| `libqml_store_sqlite.so` | metadata in SQLite |
| `libqml_store_lmdb.so` | payload (stored KV) in LMDB |
| `libqml_store_pg.so` | metadata in PostgreSQL (only when libpq was found) |
| `libqml_tensor.so` | tensor kernels: quantized blocks, norms, RoPE, matrix multiplies, experts |
| `libqml_attention.so` | attention over the KV pool, cuDNN SDPA, encoder attention |
| `libqml_device_sm<QML_SM>.so` | the kernels of the build's nvcc target: one of `libqml_device_sm110.so`, `libqml_device_sm100.so`, `libqml_device_sm90.so`, `libqml_device_sm89.so`, `libqml_device_sm87.so`, `libqml_device_sm86.so`, `libqml_device_sm80.so` (section 2.1) |
| `libqml_runner.so` | decode steps and prefill passes of a model, layer by layer |
| `libqml_model.so` | model files, model specs, tokenizers, chat formats |
| `libqml_rig.so` | conversation memory search |
| `libqml_engine.so` | the engine: scheduler, sessions, KV pool, tools, generation models |
| `libqml_server.so` | the HTTP server (only with libevent) |

The store kinds are loaded by `libqml_store.so` when a store opens, so keep them next to the other libraries when you
copy a build to another folder.

#### Installing

The build has no install step. Copy the programs and all `libqml_*.so` files of the build folder together to the target
folder; the programs load the libraries beside them. If the external libraries (cuDNN, LMDB, libevent) are not in system folders on the target host, add their folders
to `LD_LIBRARY_PATH`.

## 4. Start

```
qml_serve --model M.gguf|HF_DIR --store DIR [options]
```

- `--model` and `--store` are required. `--store` is the folder of the session store; put it on a local disk, not on a
  network file system.
- `qml_serve --help` prints every option with its meaning and default. `qml_serve --options` prints one line per option
  (name, value form, default, kind, example, meaning), tab separated.
- An unknown option, or options that need each other but are given alone, stop the start with a message. Numbers are
  taken as given (only `--rig-k` is clamped to 1 .. 32): check them against the tables below. Options that do nothing without another option are reported as warnings at start.
- The start log names the options given.
- `SIGINT` / `SIGTERM` stop the server gracefully: running turns are closed and stored.
- Without `--api-key-file` (key authentication), the server only accepts `--host` values on the loopback address
  (`127.0.0.1`, `::1`, `localhost`); on other addresses it refuses to start.

Two ways to run it:

| | One person on one machine | A server for many people |
|---|---|---|
| What runs | `qml_serve` alone | `qml_serve` + the web UI in `ui/` ([web-ui.md](web-ui.md)) |
| Engine address | `--host 127.0.0.1` | `--host 127.0.0.1` (only the web UI reaches it) |
| Login, keys | none | sign-up and login in the web UI, personal API keys |
| Engine options | `--model --store` (TAWT and RIG on by default, section 5) | `--model --store --auth gateway --gateway-secret-file F` |

## 5. Conversation memory: TAWT and RIG

Every conversation is a session kept on the server. Two functions keep long conversations going; both are on by default
and need nothing in the request. How they work inside: [memory.md](memory.md).

| Function | What it does | Default | Needs | Turn off |
|---|---|---|---|---|
| TAWT | When a conversation would pass the context (`--ctx`), the front of its history is moved to the archive and half the window stays | on, window = `--ctx`, `--tawt-keep` half the window | nothing | `--window 0` |
| RIG | Every finished turn is indexed; for a new question, matching archived turns are put back in front of it | on: at most 3 turns (`--rig-k 3`) and 1,024 tokens (`--rig-budget 1024`) a turn, from the same chat (`--rig-scope chat`) | the embedding model: `bge-m3-f16.gguf` next to the model, or `--embed-model F` | `--embed-model none` |

At start the log names the memory model (`RIG embedding encoder ...`). The lines just before it, `no model spec for
architecture 'bert'` and `tensors without a role`, are expected for bge-m3 and are not errors. Some chat templates
(Qwen4) print `Failed to generate tool call example: Value is not callable: null ...` with template lines at start:
the template checker's own test of a tool call example; tool calls work. TAWT writes a line
(`TAWT archive first ...`) only when it moves a part of a conversation.

The options of both are in section 8.5. A response shows what happened in its `qml` object: `archived_tokens` (moved to
the archive before this turn) and `injected_tokens` (put back by RIG).

To see both work, start with a small context and talk past it. Every parameter of both functions is written out
with the value it has in this run (they are the defaults for `--ctx 4096`):

```
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --ctx 4096 \
                --window 4096 --tawt-keep 2048 --tawt-repair-first 1 --tawt-archive-first 1 \
                --embed-model models/bge-m3-f16.gguf --rig-k 3 --rig-budget 1024 --rig-scope chat \
                --rig-long-turn part --rig-live-fact on --rig-cache-mb 1024
```

What each parameter does in this run:

| Parameter | Value here | What happens |
|---|---|---|
| `--ctx` | `4096` | a session holds at most 4,096 tokens in the GPU's KV cache |
| `--window` | `4096` | when a conversation would pass 4,096 tokens, TAWT moves its front (the oldest turns, whole) to the archive in the store |
| `--tawt-keep` | `2048` | after the move about 2,048 tokens of the newest turns stay in the context; the rest is archived, not deleted |
| `--tawt-repair-first` | `1` | before a turn, the session's context is repaired from the stored conversation (for example after a restart or an archive move) |
| `--tawt-archive-first` | `1` | a session that will pass the window is archived right after its turn, so the next question does not wait for it |
| `--embed-model` | `bge-m3-f16.gguf` | every finished turn is indexed with this embedding model (and by its words); without it RIG is off |
| `--rig-k` | `3` | for each new question at most 3 archived turns that match it are put back in front of it |
| `--rig-budget` | `1024` | those turns take at most 1,024 tokens of the context |
| `--rig-scope` | `chat` | only the earlier turns of the same chat are searched (`user`: every chat of the same user) |
| `--rig-long-turn` | `part` | of an archived turn longer than `--rig-budget`, the part that matches the question best goes in (`skip`: the turn is left out; `whole`: all of it when there is room) |
| `--rig-live-fact` | `on` | when the question names an identifier (a word with a digit, such as `P-107`) and the turn that matches it best is still in the context, that turn alone goes in again in front of the question |
| `--rig-cache-mb` | `1024` | memory-search vectors kept in host memory, MiB |

Other turns still in the context are not put back again, and the turns RIG puts back are the turns as they were, oldest
first, without added text.

1. Send a fact in the first turn without a session: `"My room code is K-4417."`. Keep the `session_id` of the answer.
2. With that `session_id`, ask for long answers (for example "Explain the history of the printing press in 600 words")
   until a response shows `archived_tokens` above 0: TAWT moved the start, with the room code, to the archive.
3. Ask `"What was my room code?"`: the response shows `injected_tokens` above 0 and the answer K-4417 (RIG brought the
   turn back).

Measured with Qwen3-8B and `--ctx 4096`: four answers of about 600 words; the fifth response showed `archived_tokens`
1,765, the question after it `injected_tokens` 92 and "Your room code is K-4417."

## 6. First requests

Any OpenAI client works. Name the user (`X-QML-User`) so that each user's conversations stay apart, and the chat
(`chat_id`) so that a client with several chats keeps them apart.

```
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -H 'X-QML-User: alice' \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "Hello"}]}'
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")   # any key text when the server has no key file
r = c.chat.completions.create(model="qwen3", messages=[{"role": "user", "content": "Hello"}],
                              extra_body={"chat_id": "c2"}, extra_headers={"X-QML-User": "alice"})
print(r.choices[0].message.content)
```

- With `session_id` (from the first answer) and the same `X-QML-User` send only the new message; the history is on the
  server, and a session belongs to the user it was made with. A client that
  sends the whole conversation every time (with `chat_id` for each of its chats, as in the Python example) also works:
  the server finds the stored part.
- With a key file (`--api-key-file`), send `Authorization: Bearer KEY`. Keys, tenants and roles: [accounts.md](accounts.md).
- The full API (sessions, memory, administration): [api.md](api.md) and [../qml-openapi.yaml](../qml-openapi.yaml).

## 7. Tests

The test suite of the engine is kept in the development tree and is not part of this release. Check a build with the
first requests of section 6.

## 8. Options

The tables list the options for operation. Options the program marks as experiment, reproduction, compatibility or
development are left out; `qml_serve --help` lists them by kind.

### 8.1 Model and files

| Option | Default | Meaning |
|---|---|---|
| `--model M.gguf\|HF_DIR` | required | the model: a GGUF file (the first part of a split file) or a Hugging Face folder ([convert.md](convert.md)) |
| `--store DIR` | required | session store: SQLite metadata and LMDB payload |
| `--store-pg SOCKET_DIR:DATABASE` | SQLite | session metadata in PostgreSQL; the payload stays under `--store` |
| `--image-dir D` | `HF_DIR/.qml` | where the weight images of Hugging Face folders are kept |
| `--image-dtype keep\|f16\|bf16\|q8_0` | `keep` | matrix type of the weight images; `q8_0` with a BF16 image (a converted model directory): Amazon Ergo's dense matrices as Q8_0 at load (compute capability 10; answers differ from BF16) |
| `--vision F` | none | the model's vision file (mmproj GGUF; for Mistral 5 the model folder): images go to the model as images |
| `--video-fps N` | `2` | with `--vision` on a Qwen3-VL vision file: frames taken per second of a video (0.1 .. 30) |
| `--video-max-frames N` | `32` | with `--vision` on a Qwen3-VL vision file: most frames taken from a video (2 .. 768) |
| `--image-cache-mb N` | `4096` | with `--vision`: encoder output of images and videos kept in host memory for later requests, MiB |
| `--chat-template-file F` | the model's | a Jinja chat template in place of the model's own |
| `--model-spec-dir D` | built-in only | model spec files added to or replacing the built-in ones |
| `--chat-spec-dir D` | built-in only | chat format spec files added to or replacing the built-in ones |
| `--backend cuda\|cpu` | `cuda` | compute backend; models run on `cuda` only |
| `--threads N` | all hardware threads | threads of the CPU backend (as `QML_CPU_THREADS`) |
| `--train-expert-dir DIR` | none | folder of work records kept as training data ([storage.md](storage.md)); none = off |

### 8.2 Network and authentication

| Option | Default | Meaning |
|---|---|---|
| `--host H` | `127.0.0.1` | address to listen on |
| `--interface rest\|db\|rest,db` | `rest` | how clients reach the engine: `rest` = HTTP, `db` = rows of the store's own database ([db-interface.md](db-interface.md)) |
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

### 8.3 Slots, context and batching

| Option | Default | Meaning |
|---|---|---|
| `--slots N` | `4` | sessions resident on the GPU at once |
| `--ctx N` | the model's trained length | context length of a session |
| `--batch N` | `8192` on GPUs of 80 GiB or more (the `--prefill-batch` value, at least 512, when that is given), else `512` | tokens per pass while sessions decode |
| `--prefill-batch N` | `8192` on GPUs of 80 GiB or more; else `4096` with `--expert-host`, `2048` without | tokens per pass while nothing decodes |
| `--max-queued N` | `64` | queued requests per tenant at most; `0` = no limit |
| `--kv-wait-ms N` | `30000` | a request the KV pool cannot hold waits up to N ms, then ends with HTTP 503; `0` = no wait |
| `--stall-ms N` | `0` | a streamed chat that produced a token and then none for N ms is stopped; `0` = off |
| `--batch-invariant on\|off` | `on` | `on`: kernels with a fixed order of the sums, so that a request's results depend as little as possible on the other requests of its batch; the last bits, and with them now and then a word, can still differ with the GPU and the model; `off`: faster kernels |
| `--graph-cache N` | `64` | decode-step CUDA graphs kept (1 .. 4096) |
| `--warm-up on\|off` | `off` | `on`: two internal requests load the kernels before the server takes requests |
| `--share-scope none\|tenant\|global` | `none` | shared KV prefix (system text) between sessions of the same tenant or of any tenant, for tenants without a stored policy |
| `--conv-branch on\|off` | `off` | a request that repeats an earlier point of a session reads that session's stored KV instead of computing the history again |

### 8.4 GPU memory and experts

| Option | Default | Meaning |
|---|---|---|
| `--kv-dtype f16\|int8` | `f16` | K and V rows on the GPU; `int8` uses about 0.56 of the memory, with slightly different values. `int8` needs an sm90 GPU, a model of head width 128 with at most 8 KV heads, `--batch-invariant off` and `--kv-store raw` |
| `--weight-cache-mb N` | `0` | GPU memory (MiB) for the BF16 form of quantized weights used by prefill; `0` = off |
| `--gpus N` | `1` | GPUs the model's layers are split over (1 .. 16) |
| `--expert-host on\|off\|lend\|hybrid` | `off` | MoE experts in pinned host memory with a GPU cache of recently used experts: a MoE model larger than the GPU runs. `lend`: also places the prefill buffers in that cache memory. `hybrid`: experts and n-gram tables placed within a host memory budget (section 8.4.1); not with `--ple-host` |
| `--expert-host-cpu N` | `0` | with `--expert-host`: N CPU threads compute the experts missing from the GPU cache; `0` = off |
| `--expert-peer on\|off` | `off` | with `--expert-host` and `--gpus 2` or more: the next GPU fetches half of the missing experts and writes them over NVLink |
| `--ple-host on\|off\|file` | `off` | tables of a per-layer embedding in pinned host memory (`on`) or left in the model file's mapping (`file`) |
| `--expert-store PATH` | none | DeepSeek-V4.1: the LMDB store of its routed experts; needs `--engram` |
| `--engram PATH` | none | DeepSeek-V4.1: its engram hash table; needs `--expert-store` |
| `--expert-store-cpu N` | `0` | with `--expert-store`: N CPU workers compute the experts held in host memory (needs AVX-512 BF16) |

`--expert-store` cannot be combined with `--expert-host` or with `--gpus` above 2 (`--gpus 2` runs it with tensor parallelism). Details and sizing:
[multi-gpu.md](multi-gpu.md); the DeepSeek-V4.1 files: [convert.md](convert.md).

On a GPU that shares its memory with the CPU (Jetson AGX Orin) `--expert-host` makes no GPU cache: the GPU reads the
experts where they are in host memory, as fast as its own memory, and a cache copy would only read and write the same
memory again. Nothing to set; other GPUs are not affected.

#### 8.4.1 `--expert-host hybrid`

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

### 8.5 Conversation memory

| Option | Default | Meaning |
|---|---|---|
| `--kv-store raw\|int8` | `raw` | stored session KV: `raw` restores bit-identical; `int8` is about half the bytes, restored values differ slightly |
| `--restore-cost on\|off` | `on` | a session is recomputed from its token log when that is faster than reading its stored KV |
| `--restore-min-ms N` | `150` | no stored KV for a session whose prefill takes at most N ms; `0` = every session keeps its KV |
| `--store-budget-mb N` | `0` | stored session KV at most N MiB: past it the KV of sessions used least recently (none in use) is removed, their token log, archive and keys kept; their next turn is computed again from the log; `0` = no limit |
| `--window N` | at `--ctx` and when KV memory runs short | archive the front of the history past N tokens; `0` = off |
| `--tawt-keep N` | `0` (half the window) | tokens kept in the context after archiving |
| `--tawt-repair-first 0\|1` | `1` | repair the context before the turn |
| `--tawt-archive-first 0\|1` | `1` | archive a session about to cross the window after its turn, before the next one |
| `--embed-model F\|none` | `bge-m3-f16.gguf` next to the model | embedding model of memory search; `none` turns memory search off |
| `--rig-k N` | `3` | recalled turns per turn at most (1 .. 32) |
| `--rig-budget N` | `1024` | tokens of recalled turns per turn at most |
| `--rig-long-turn skip\|part\|whole` | `part` | what to do with a recalled turn longer than `--rig-budget` |
| `--rig-scope chat\|user` | `chat` | search the chat's own earlier turns, or every chat of the user |
| `--rig-live-fact on\|off` | `on` | a fact asked about that is still in the context goes in again, alone, in front of the question; `off` = nothing goes in then |
| `--rig-cache-mb N` | `1024` | memory-search vectors kept in memory, MiB |
| `--file-inline-tokens N` | `4096` | an attached document of at most N tokens goes into the turn; `0` = the model reads it with a tool |
| `--knowledge-query turn\|history` | `history` | reference data of a follow-up question: also try the session's last question that selected records |

When no embedding model is found, the start log says that memory search is off and which memory options do nothing.
When the file given by `--embed-model` cannot be read, the log has a warning `RIG off: embedding model ...` and the
server runs without memory search.
Details: [memory.md](memory.md).

### 8.6 Tools

| Option | Default | Meaning |
|---|---|---|
| `--mcp-config F` | none | tool servers this server runs |
| `--tool-rounds N` | 4 | rounds of server tool calls in one request, 1 to 64 |
| `--pdf-tool PATH` | PDF refused | the `pdftotext` program, for PDF uploads |
| `--tool-images on\|off` | `off` | with `--vision`: images a server tool returns go to the model in the next tool round |
| `--grammar-ms N` | `5000` | grammar processing time per request, ms; `0` = no limit |

Tool server configuration and tool policies: [tools.md](tools.md).

### 8.7 Generation

| Option | Default | Meaning |
|---|---|---|
| `--n-predict N` | `0` | tokens per answer when the request names none; `0` or `-1` = until the end of the turn |
| `--system TEXT` | none | system text of sessions whose requests bring none (up to 1023 bytes) |
| `--image-model DIR`, `--music-model DIR` | none | on a video model's server: picture and music models beside it; the music model also beside a language model ([generation.md](generation.md)) |
| `--date-line on\|off` | `on` | today's date in the system text of models whose template has none |
| `--mtp-tokens N` | `0` | tokens the model's own multi-token prediction layer proposes per decode step (`0` or `1`; `1` works for Qwen4, and for Mistral 5 Flash with `--gpus 2`; `5`: DeepSeek-V4.1 DSpark drafts with `--expert-store` and `--gpus 2`, see [multi-gpu.md](multi-gpu.md) 4; `2` .. `15` with `--draft-model`) |
| `--draft-model FILE` | none | a separate drafter GGUF beside the model (DFlash-2, arch `dflash`: Muse Glimmer 1.5's `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, or Qwen4-35B-A3B's `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` on one GPU); with `--mtp-tokens N` a request checks the drafter's N tokens in one step. With `--batch-invariant on` it serves any temperature, top-k, top-p and min-p and `--block-char-*`, and up to 4 requests at once share a step of 16 rows, with more the engine decodes without the drafter; with `off` one temperature-0 request without `--block-char-*`. One GPU, no `--expert-store`. With `--batch-invariant on` (default) the tokens are those of decoding without the drafter; with `off` another token may be picked where two logits are nearly equal |
| `--draft-lookup on\|off` | `off` | for answers that repeat text of their conversation: a file given back with one name changed, a corrected letter. Where the last 4 tokens stood in the conversation before, the tokens that followed them there are checked, up to 15 in one decode step. The answers are those without the option, at any temperature. No second model and no GPU memory of its own. H200, Qwen3-30B-A3B, one user: file edits 2.0-2.3 times as fast (thinking on: 1.4-1.6), other answers within about 2% ([devices.md](devices.md)). Several requests decoding together use it only while each of them repeats text. One GPU, `--batch-invariant on` (default), not Mistral 5 or Nemotron; not together with `--draft-model` or `--expert-store`. **Qwen4: use it with `--mtp-tokens 1`**: the model's MTP layer proposes one token a step, and where the answer repeats text (and the MTP layer agrees) up to 15 are checked. Qwen4-35B-A3B on the H200, one user: file edits 2.2-2.5 times as fast as without both options, 1.4-1.5 times as with `--mtp-tokens 1` alone; other answers as with `--mtp-tokens 1` (within about 1%). The original BF16 model on the B200: file edits 3.8-5.1 times as fast as without both options, 2.4-3.1 times as with `--mtp-tokens 1` alone. With 8 users decoding at once it depends on the device: on the H200 (Q8_0) both options off is the fastest (568 tok/s; 527 with them), on the B200 (BF16) both on (1,384 tok/s; 1,337 with `--mtp-tokens 1` alone, 915 without both). A model with recurrent layers keeps its states for every token checked: Qwen4 takes about 4.2 GB more GPU memory at `--slots 8` (0.5 GB a slot), which the KV cache's size does not allow for; on a small GPU use fewer slots. It is meant for models whose weights are all on the GPU: with `--expert-host` leave it off (Qwen4, RTX 3080: 88-98 tok/s with it, 95-104 without) |
| `--block-char-china on\|off\|auto` | `off` | keep Han ideographs and kana out of answers (`auto`: unless the question uses them) |
| `--block-char-other on\|off\|auto` | `off` | keep letters of other scripts (Cyrillic, Arabic, Thai, ...) out of answers |
| `--image-gen on\|off` | `off` | the tool `image__create` makes pictures on the model's own generation layers (models that have them) |

A request can override `--block-char-*` with `"block_char_china"` / `"block_char_other"`. Image, video and music
generation models: [generation.md](generation.md).

### 8.8 Logging

| Option | Default | Meaning |
|---|---|---|
| `--log-file F` | stderr | engine and server log appended to F |

The log level is set with `QML_LOG_LEVEL` (section 9).
## 9. Environment variables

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
| `QML_SWA_RING` | `1` | `0`: sliding-window layers keep their KV in the session's span instead of a ring |
| `QML_DS2_ABSORB` | `1` | `0`: older DeepSeek-V2 GGUF files keep K / V per head instead of the absorbed (MLA) form |
| `QML_DEC_GPU_SAMPLE` | the GPU table (`1` on sm89, sm90, sm100) | `1`: decode steps choose the next token on the GPU (same token for any batch) when no request asks for logprobs, a grammar, a penalty or several answers |
| `QML_DEC_OVERLAP` | the GPU table (`0`) | `1`: with GPU sampling, a decode step queues the next step before its tokens are read |
| `QML_DEC_BF16_MMA` | the GPU table (`0`) | `1`: BF16 weights of decode steps on BF16 tensor cores for any number of sequences (faster with many users; answers keep the same token for any batch but differ in bits from `0`). The BF16 speeds of the README were measured with `1` ([devices.md](devices.md) section 5) |
| `QML_DEC_EXPERT_MAJOR`, `QML_DEC_INT8_MMA`, `QML_DEC_INT8_MMA_ORDER` | the GPU table | tuning of the decode matrix multiplies by the number of sequences; leave unset unless comparing |
| `QML_REQ_TRACE` | unset | `1`: one log line per request with the time of each stage (holds the session id) |
| `CUDA_VISIBLE_DEVICES` | all GPUs | standard CUDA variable: which GPUs the process sees |

Where an option and a variable set the same thing (`--threads`, `--store-pg`, `--image-dir`, `--image-dtype`,
`--model-spec-dir`, `--chat-spec-dir`), the option wins. `GET /v1/qml/env` (service and root keys) lists every `QML_*`
variable the engine reads with its value. The diagnosis variables `QML_RIG_TRACE` and `QML_PROMPT_DUMP` write user text
to the log or to files; do not set them on a production server.
## 10. `qml_cli`: chat on the console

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

### 10.1 `qml_cli --server`: chat with a running server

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
## 11. Example command lines

Every example below runs with the conversation memory on: TAWT with the window equal to `--ctx`, and RIG with
`--embed-model` (written out; the default is `bge-m3-f16.gguf` next to the model, `--rig-k 3 --rig-budget 1024
--rig-scope chat`).

One GPU, a GGUF model, API keys, reachable from the network:

```
qml_serve --model /data/models/qwen3-32b/qwen3-32b-Q8_0.gguf --store /data/qml/store \
          --host 0.0.0.0 --port 8080 --api-key-file /etc/qml/api-keys \
          --slots 8 --ctx 32768 --log-file /var/log/qml/qml.log \
          --embed-model /data/models/bge-m3-f16.gguf
```

A Hugging Face folder (the first start writes a weight image; see [convert.md](convert.md)), with its vision file:

```
qml_serve --model /data/models/Qwen3-VL-30B-A3B-Instruct --store /data/qml/store \
          --image-dir /data/qml/images --vision /data/models/Qwen3-VL-30B-A3B-Instruct/mmproj-F16.gguf \
          --slots 4 --ctx 16384 --embed-model /data/models/bge-m3-f16.gguf
```

A large MoE model on a GPU smaller than the model: experts in host memory with a GPU expert cache, per-layer
embedding tables read from the model file:

```
qml_serve --model /data/models/moe/model-Q8_0-00001-of-00002.gguf --store /data/qml/store \
          --ctx 8192 --expert-host on --ple-host file --embed-model /data/models/bge-m3-f16.gguf
```

Two GPUs: the layers split over both GPUs, experts in host memory, missing experts fetched over both PCIe links:

```
qml_serve --model /data/models/moe-large --store /data/qml/store \
          --gpus 2 --expert-host on --expert-peer on --slots 4 --ctx 32768 \
          --embed-model /data/models/bge-m3-f16.gguf
```

Sizing and the choice between these setups: [multi-gpu.md](multi-gpu.md).
