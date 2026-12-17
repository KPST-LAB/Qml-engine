# QML Engine

**Qml-engine is an enterprise-grade, stateful multimodal AI serving engine for long-running, multi-user and multi-tenant workloads.** It supports LLM, VLM, VLA, and generative workloads while providing persistent session state, KV-cache restore, long-context continuity, tenant and user isolation, encryption, governance, and auditable access. Built with C++17 and CUDA, Qml-engine supports NVIDIA data-center, workstation, and consumer GPUs, multi-GPU execution, MoE expert offloading across GPU memory, host RAM and NVMe SSD, KV-cache persistence, and long-term conversation memory beyond the context window, with an OpenAI-compatible HTTP API for deployment across modern AI infrastructure.

## Status

- Engine: C++17 and CUDA, OpenAI-compatible HTTP API; manuals in [`docs/manual/`](docs/manual/README.md)
- Devices: tested on NVIDIA B200, H200, RTX A6000, RTX 4090, RTX 4070 Laptop, Jetson AGX Orin; in progress: A100, RTX 3080, V100, TITAN Xp (section 3)
- Security: verified on every device and store (2026-12-16) — [`docs/manual/security.md`](docs/manual/security.md)
- Web UI: the engine's own (sign-up with administrator approval, personal API keys); QMLV-STUDIO video tool: ready
- License: AGPL-3.0-only or a commercial license ([LICENSE](LICENSE), [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md))

## 1. Features

| Property | What the engine does |
|---|---|
| Identity | Every continuation, restore, export, read and deletion of a session is checked against the authenticated tenant and user. |
| Persistence | A conversation is kept on the server as its token log and its KV, one file per session. After a restart a session continues from what was stored. |
| Continuity | A conversation longer than the model's context continues: the oldest turns are moved to an archive when the context is full (TAWT) and retrieved back, by keyword and embedding search over the archived turns, when a question needs them (RIG). On by default; no client change. |
| Memory tiers | Weights and state are placed over GPU memory, host RAM and NVMe SSD: experts of mixture-of-experts models in host RAM with a GPU cache (`--expert-host`) or in an SSD store (`--expert-store`), n-gram embedding tables read from SSD (`--ple-host file`), and each session's KV kept on disk and restored. |
| Isolation | One session's KV is never an input, a storage key or a leftover buffer of another session; the server decides which stored KV a request may reuse. |
| Security | Stored sessions can be encrypted (AES-256-GCM); keys in a file or a PKCS#11 HSM, with rotation; a chained audit record. |
| Governance | Per-tenant tool and model policies, tool-call approval, expiring API keys. |

In one conversation of 20,000 turns, far longer than the model's context, 500 questions about facts stated in earlier
turns were all answered correctly (Qwen3-30B-A3B, median response 84 ms; Qwen4-35B-A3B and Amazon Ergo 1.1T also 500 of
500).

With a session on the server a client sends only the new message: 259 tokens a text request against 1,461 for
vLLM and 1,449 for SGLang, which receive the whole conversation (Qwen3-VL-30B-A3B on H200, 128 users, 2026-11).

### Model formats

The engine is optimized to run models in the format their publishers released, so answers stay those of the
published weights: BF16 checkpoints, FP8 checkpoints with per-row or MX (E8M0) scales, and models trained or shipped
in 4-bit (the MXFP4 experts of gpt-oss, DeepSeek-V4.1-Flash and Amazon Ergo) run as they are. The engine never
re-quantizes weights on its own.

For devices whose memory is smaller than the model, quantized files run too:

| Format | Status |
|---|---|
| BF16, F16, FP8 (E4M3 with per-row or MX scales) | supported |
| MXFP4 (OCP microscaling) | supported |
| GGUF Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, Q3_K, IQ4_XS, IQ3_XXS | supported |
| NVFP4 (NVIDIA, E4M3 scales per 16 values) | in progress |

Speeds in section 3 name the format of each row. A quantized file is an option chosen by the user; its accuracy
against the published weights is reported where it was measured.

## 2. Design

```
                    requests (HTTP API)
                           |
+--------------------------v---------------------------+
| Identity gate: tenant, user and session verified     |
+------------------------------------------------------+
| Sessions          Conversation memory   Tool gateway |
| KV per owner      TAWT archive,         policy and   |
|                   RIG recall            approval     |
+------------------------------------------------------+
| Scheduler, executor and GPU kernels (one library     |
| per GPU generation)                                  |
+------------------------------------------------------+
| Session store: token log + verified KV per owner,    |
| encryption (option), keys, chained audit record      |
+------------------------------------------------------+
```

The engine is a set of shared libraries in layers; the details are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 3. Devices, models and speed

The engine runs its own kernels on each GPU generation (`QML_SM`, one kernel library per build). Models are read from
GGUF files or Hugging Face safetensors folders; experts of mixture-of-experts models larger than the GPU stay in host
memory with a GPU cache. Options per device: [`docs/manual/devices.md`](docs/manual/devices.md).

### 3.1 Devices

| Device | Status | `QML_SM` | GPU memory | Memory bandwidth | SMs | Host link (one way) | Host CPU |
|---|---|---|---|---|---|---|---|
| NVIDIA B200 (x 2, NVLink) | Tested | 100 | 180 GB each | 8,000 GB/s | 148 | PCIe 5.0 x16, 63 GB/s | Intel Xeon 6960P |
| NVIDIA H200 (x 1; x 2, NVLink) | Tested | 90 | 141 GB each | 4,800 GB/s | 132 | PCIe 5.0 x16, 63 GB/s | Intel Xeon Platinum 8570 |
| NVIDIA RTX A6000 | Tested | 86 | 48 GB | 768 GB/s | 84 | PCIe 4.0 x16, 31.5 GB/s | AMD EPYC 9224 |
| NVIDIA RTX 4090 | Tested | 89 | 24 GB | 1,008 GB/s | 128 | PCIe 3.0 x16, 15.8 GB/s | Intel Core i7-5820K |
| NVIDIA RTX 4070 Laptop | Tested | 89 | 8 GB | 256 GB/s | 36 | PCIe 4.0 x8, 11.7 GB/s measured | Intel Core i9-13905H |
| NVIDIA Jetson AGX Orin 32 GB | Tested | 87 | 32 GB shared with the CPU | 204.8 GB/s | 16 | none (shared memory) | 12-core Arm Cortex-A78AE |
| NVIDIA A100 (40 / 80 GB) | In progress | 80 | 40 / 80 GB | 1,555 / 2,039 GB/s | 108 | PCIe 4.0 x16, 31.5 GB/s | |
| NVIDIA RTX 3080 | In progress | 86 | 10 GB | 760 GB/s | 68 | PCIe 4.0 x16, 31.5 GB/s | |
| NVIDIA V100 (16 / 32 GB) | In progress | 70 | 16 / 32 GB | 900 GB/s | 80 | PCIe 3.0 x16, 15.8 GB/s | |
| NVIDIA TITAN Xp | In progress | 61 | 12 GB | 547.6 GB/s | 30 | PCIe 3.0 x16, 15.8 GB/s | |

Tested: built from the current source, its unit tests and speed checks passed on the device (2026-12-15 / 12-16).
In progress: support being prepared, not tested yet (V100 and TITAN Xp need kernels of their own GPU generation). GPU figures are the vendors' specifications unless marked as measured.

### 3.2 Models by device (newest model first)

| Device | Models tested |
|---|---|
| 2 x B200 | Amazon Ergo 1.1T, Qwen4-35B-A3B, DeepSeek-V4.1-Flash, Qwen3-30B-A3B, Llama 3.1 70B |
| 2 x H200 | Amazon Ergo 1.1T |
| H200 | Qwen4-35B-A3B, DeepSeek-V4.1-Flash, Gemma 4 31B, Qwen3-VL-30B-A3B-Instruct, gpt-oss-20b, Qwen3-Coder-30B-A3B, Qwen3-32B, Qwen3-30B-A3B, Llama-3.1-8B; generation: MiniMax-H3, Qwen-Image-2512, ACE-Step 1.5, SenseNova U1.5 |
| RTX A6000 | Qwen4-35B-A3B; generation: MiniMax-H3, Wan2.2 T2V-A14B (two GPUs) |
| RTX 4090 | Qwen4-35B-A3B, Gemma 4 E2B, Qwen3.5-35B-A3B, Qwen3.5-0.8B / 4B, GLM-4.7-Flash, gpt-oss-20b, Qwen3-4B, Qwen2.5-0.5B, Llama-3.2-3B, Llama-3.1-8B, Mistral-7B |
| RTX 4070 Laptop | Qwen4-35B-A3B, Qwen3-30B-A3B |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B |

Inputs: text, images and video into the same session.

### 3.3 Speed (newest model first on each device)

One user = decode time per generated token; concurrent = generated tokens per second of all requests together.

| Device | Model | 1 user | Concurrent | Reference, same device |
|---|---|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T (575 GB of MXFP4 experts, most in host memory) | 24.8-25.0 ms/token (40 tok/s) | 4 (different prompts): 36-40 tok/s, typically 38 | target 20 ms/token |
| B200 | Qwen4-35B-A3B (BF16) | 3.54 ms/token (282 tok/s) | 32: 3,870-3,928, 64: 5,727-5,737 tok/s | vLLM 4,068 / 5,984 tok/s |
| 2 x B200 | DeepSeek-V4.1-Flash, tensor parallelism | 5.63-5.64 ms/token; 3.29-3.53 ms with speculative decoding (by the answer) | | vLLM 5.50 ms/token; 1.79 ms with speculative decoding on one short prompt, where the test build before the engine had 1.80 |
| B200 | Llama 3.1 70B (Q4_K_M) | 19.43 ms/token (51.5 tok/s) | | |
| 2 x H200 | Amazon Ergo 1.1T (575 GB of MXFP4 experts: 13 layers' experts on the GPUs, the rest in 480 GiB of host memory) | 53.4 ms/token (18.7 tok/s, median time between tokens) | 4 (one prompt with only a request number different): 25.9 tok/s | |
| H200 | Qwen4-35B-A3B (BF16), multi-token prediction | 2.64 ms/token (379 tok/s) | 8: 1,584, 32: 3,630 tok/s | vLLM 1,572 / 3,784 tok/s |
| H200 | DeepSeek-V4.1-Flash (experts in GPU, host memory and an SSD store) | 12.74 ms/token; 11.1 ms with CPU expert threads | | |
| H200 | Gemma 4 31B (BF16) | 16.91 ms/token (59.1 tok/s) | | |
| RTX A6000 | Qwen4-35B-A3B (Q8_0) | 8.41 ms/token (119 tok/s) | 8: 313-316 tok/s | |
| RTX 4090 | Qwen4-35B-A3B (Q8_0, 38 GB on 24 GB) | 9.00 ms/token (111 tok/s) | 8: 140.6 tok/s | |
| RTX 4090 | Qwen3.5-35B-A3B (Q4_K_M) | 4.43 ms/token (226 tok/s) | | |
| RTX 4070 Laptop | Qwen4-35B-A3B (UD-Q4_K_XL, experts in host memory) | 30.7-31.1 tok/s English, 38.0-38.2 tok/s Korean | | |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B (UD-Q4_K_XL, in the shared 32 GB) | 27.0 ms/token (37 tok/s) | | |

## 4. Web UI, QMLV-STUDIO and generation

### 4.1 Web UI

The engine's own web UI for many users on one server: sign-up with administrator approval, chats kept per account,
personal API keys for OpenAI clients, files and scheduled tasks, and administrator screens for users, MCP connections
and a live monitor of the engine machine. Manual: [`docs/manual/web-ui.md`](docs/manual/web-ui.md).

| Chat | Monitor (administrator) |
|---|---|
| ![Web UI chat](media/qml-web-ui-chat.png) | ![Web UI monitor](media/qml-web-ui-monitor.png) |

### 4.2 QMLV-STUDIO

A video production tool on the engine (a separate project): script, scenes, elements, videos, review and export, with a
language model served by the engine as the director and an engine generation server for the videos, pictures and music.
Manual: [`docs/manual/qmlv-studio.md`](docs/manual/qmlv-studio.md).

| Flow (inputs, director, generation, review, output) | Editing (preview and render queue) |
|---|---|
| ![QMLV-STUDIO flow](media/qmlv-studio-flow.jpg) | ![QMLV-STUDIO editing](media/qmlv-studio-edit.jpg) |

### 4.3 Video, image and music generation

One server runs these models on the engine's kernels, through OpenAI-style Videos and Images APIs and music jobs. Manual
with the measurements against the official implementations and samples: [`docs/manual/generation.md`](docs/manual/generation.md).

| Model | Output | Time |
|---|---|---|
| MiniMax-H3 | Video with sound from text, frames or reference images | H200: 960 x 544, 5 s in 112 s |
| Wan2.2 T2V-A14B | Video from text | 2 x RTX A6000: 832 x 480, 81 frames in 45 s (4-step LoRA) |
| Qwen-Image-2512 | Pictures from text | H200: 1024 x 1024 in 20 s |
| ACE-Step 1.5 | Instrumental music from text | H200: 30 s of music in 5.1 s |

## 5. Security

| Function | What the engine does |
|---|---|
| Access | A user reads and continues only their own sessions; other users and tenants are refused (403) |
| Encryption | A data key per encrypted session (AES-256-GCM), wrapped by a key in a file or a PKCS#11 HSM; rotation |
| Integrity | A keyed MAC per chunk; a store rolled back to an older copy is detected; failing KV is recomputed from the token log |
| Deletion | Deleting an encrypted session deletes its key (crypto-erasure) |
| Audit | A chained record of access, keys and tool calls |

Unlike vLLM, SGLang and llama.cpp, the server (not the client) decides which stored KV a request may reuse, and users,
keys, stored-session encryption and tool policies are part of the engine. Details and the checks of 2026-12-16:
[`docs/manual/security.md`](docs/manual/security.md).

## 6. Roadmap

- The OpenAI Responses API, with the engine's features behind its standard fields
- FP4 computation on NVIDIA Blackwell
- Amazon Ergo 1.1T on two B200 at 20 ms/token
- Release of executables and a container image

## 7. Build and run

Step by step, with models, keys, tools and the web UI: [`docs/manual/install.md`](docs/manual/install.md).

### 7.1 Build

```
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQML_SM=90   # the GPU generation: 86, 87, 89, 90, 100
cmake --build build
hf download CompendiumLabs/bge-m3-gguf bge-m3-f16.gguf --local-dir models   # embedding model of RIG, 1.2 GB
mkdir -p store
```

### 7.2 Run: options and examples

```
build/qml_serve --model MODEL --store STORE_DIR [options]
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
| RIG | `--rig-long-turn skip\|part\|whole` | `skip` | a recalled turn longer than `--rig-budget` |
| Sessions | `--slots N` | `4` | sessions on the GPU at once (users decoding together) |
| Sessions | `--ctx N` | the model's trained length | context length of a session |
| Network | `--host H`, `--port P` | `127.0.0.1`, `8080` | listen address; another address needs `--api-key-file` |
| Network | `--api-key-file F` | none | API keys, one per line |
| Network | `--auth gateway --gateway-secret-file F` | | behind the web UI in `ui/` (accounts, personal keys) |
| Large models | `--expert-host on\|lend\|hybrid` | `off` | MoE experts in host memory with a GPU cache: a model larger than the GPU runs |
| Large models | `--ple-host on\|file` | `off` | per-layer embedding tables (Qwen4: n-gram tables, about 20 GB) in host memory or read from the model file; Qwen4-35B-A3B Q8_0 on a 48 GB GPU needs `on` |
| Large models | `--gpus N` | `1` | the model's layers split over N GPUs |
| Speed | `--mtp-tokens N` | `0` | tokens proposed per step by the model's own multi-token prediction layer |
| Speed | `--batch-invariant on\|off` | `on` | `off`: faster kernels; a request's result may then depend on the other requests of its batch |
| Tools | `--mcp-config F` | none | tool servers (weather, news, files) the model may call |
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
                --rig-long-turn skip --rig-cache-mb 1024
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
| `--rig-long-turn` | `skip` | RIG: an archived turn longer than 1,024 tokens is left out (`part`, `whole`) |
| `--rig-cache-mb` | `1024` | RIG: search vectors kept in host memory, MiB |

These are the default values for `--ctx 4096`: `build/qml_serve --model ... --store ... --ctx 4096` with
`bge-m3-f16.gguf` next to the model runs the same way. The start log shows `RIG embedding encoder ...`.

```
# 1. a fact; the answer's "qml" object gives the session_id (here 5)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "My room code is K-4417."}]}'

# 2. long answers in that session until "qml" shows archived_tokens above 0 (TAWT archived the first turn)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "session_id": "5", "messages": [{"role": "user", "content": "Explain the history of the printing press in 600 words."}]}'

# 3. the archived fact: "qml" shows injected_tokens above 0 and the answer is K-4417 (RIG put the turn back)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3", "session_id": "5", "messages": [{"role": "user", "content": "What was my room code?"}]}'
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

An OpenAI client then uses `base_url=http://127.0.0.1:8080/v1`. For many users, run the web UI in `ui/` in front of the
engine (`--auth gateway`): [`docs/manual/web-ui.md`](docs/manual/web-ui.md). Every option:
[`docs/manual/install.md`](docs/manual/install.md) section 8.

## Contact

KPST (Korea Platform Service Technology Co., Inc.)
