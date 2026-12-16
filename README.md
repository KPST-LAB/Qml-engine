# QML Engine

**Qml-engine is an enterprise-grade, stateful multimodal AI serving engine for long-running, multi-user and multi-tenant workloads.** It supports LLM, VLM, VLA, and generative workloads while providing persistent session state, KV-cache restore, long-context continuity, tenant and user isolation, encryption, governance, and auditable access. Built with C++17 and CUDA, Qml-engine supports NVIDIA data-center, workstation, and consumer GPUs, multi-GPU execution, and GPU/host-memory/SSD model placement, with an OpenAI-compatible HTTP API for deployment across modern AI infrastructure.

## Status

- Engine: C++17 and CUDA, OpenAI-compatible HTTP API; manuals in [`docs/manual/`](docs/manual/README.md)
- Devices: tested on NVIDIA B200, H200, RTX A6000, RTX 4090, RTX 4070 Laptop, Jetson AGX Orin; in progress: A100, RTX 3080, V100, TITAN Xp (section 3)
- Security: verified on every device and store (2026-12-16) — [`docs/manual/security.md`](docs/manual/security.md)
- Web UI: the engine's own (sign-up with administrator approval, personal API keys); QMLV-STUDIO video tool: ready
- License: AGPL-3.0-only or a commercial license ([LICENSE](LICENSE), [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md)); the source code is published here later

## 1. Features

| Property | What the engine does |
|---|---|
| Identity | Every continuation, restore, export, read and deletion of a session is checked against the authenticated tenant and user. |
| Persistence | A conversation is kept on the server as its token log and its KV, one file per session. After a restart a session continues from what was stored. |
| Continuity | A conversation longer than the model's context continues: the oldest turns are archived (TAWT) and brought back when a question needs them (RIG). |
| Isolation | One session's KV is never an input, a storage key or a leftover buffer of another session; the server decides which stored KV a request may reuse. |
| Security | Stored sessions can be encrypted (AES-256-GCM); keys in a file or a PKCS#11 HSM, with rotation; a chained audit record. |
| Governance | Per-tenant tool and model policies, tool-call approval, expiring API keys. |

In one conversation of 20,000 turns, far longer than the model's context, 500 questions about facts stated in earlier
turns were all answered correctly (Qwen3-30B-A3B, median response 84 ms; Qwen4-35B-A3B and Amazon Ergo 1.1T also 500 of
500).

With a session on the server a client sends only the new message: 259 tokens a text request against 1,461 for
vLLM and 1,449 for SGLang, which receive the whole conversation (Qwen3-VL-30B-A3B on H200, 128 users, 2026-11).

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
| NVIDIA H200 | Tested | 90 | 141 GB | 4,800 GB/s | 132 | PCIe 5.0 x16, 63 GB/s | Intel Xeon Platinum 8570 |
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
| 2 x B200 | Amazon Ergo 1.1T (575 GB of MXFP4 experts, most in host memory) | 26.3 ms/token (38.0 tok/s) | 4: 61.5 tok/s | target 20 ms/token |
| B200 | Qwen4-35B-A3B (BF16) | 227 tok/s | 32: 3,344-3,402, 64: 4,776-4,833 tok/s | vLLM 4,068 / 5,984 tok/s |
| 2 x B200 | DeepSeek-V4.1-Flash, tensor parallelism | 5.64 ms/token; 3.24-3.53 ms with speculative decoding | | vLLM 5.50 / 1.79 ms/token |
| B200 | Llama 3.1 70B (Q4_K_M) | 19.43 ms/token (51.5 tok/s) | | |
| H200 | Qwen4-35B-A3B (BF16), next-token prediction | 2.64 ms/token (379 tok/s) | 8: 1,584, 32: 3,630 tok/s | vLLM 1,572 / 3,784 tok/s |
| H200 | DeepSeek-V4.1-Flash (experts in GPU, host memory and an SSD store) | 12.74 ms/token; 11.1 ms with CPU expert threads | | |
| H200 | Gemma 4 31B (BF16) | 16.91 ms/token (59.1 tok/s) | | |
| RTX A6000 | Qwen4-35B-A3B (Q8_0) | 8.41 ms/token (119 tok/s) | 8: 313-316 tok/s | |
| RTX 4090 | Qwen4-35B-A3B (Q8_0, 38 GB on 24 GB) | 9.00 ms/token (111 tok/s) | 8: 140.6 tok/s | |
| RTX 4090 | Qwen3.5-35B-A3B (Q4_K_M) | 4.43 ms/token (226 tok/s) | | |
| RTX 4070 Laptop | Qwen4-35B-A3B (UD-Q4_K_XL, experts in host memory) | 29.2 tok/s English, 36.1 tok/s Korean | | |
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
- Release of executables and a container image, then of the source code

## 7. Build and run

The source code is published here later; these are the steps for it (step by step, with keys, tools and the web UI:
[`docs/manual/install.md`](docs/manual/install.md)).

```
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQML_SM=90   # the GPU generation: 86, 87, 89, 90, 100
cmake --build build
build/qml_serve --model model.gguf --store ./store
```

An OpenAI client then uses `base_url=http://127.0.0.1:8080/v1`. For many users, run the web UI in `ui/` in front of the
engine (`--auth gateway`): [`docs/manual/web-ui.md`](docs/manual/web-ui.md).

## Contact

KPST (Korea Platform Service Technology Co., Inc.)
