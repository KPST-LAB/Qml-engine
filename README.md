# QML Engine

**Qml-engine is an enterprise-grade, stateful multimodal AI serving engine for long-running, multi-user and multi-tenant workloads.** It supports LLM, VLM, VLA, and generative workloads while providing persistent session state, KV-cache restore, long-context continuity, tenant and user isolation, encryption, governance, and auditable access. Built with C++17 and CUDA, Qml-engine supports NVIDIA data-center, workstation, and consumer GPUs, multi-GPU execution, and GPU/host-memory/SSD model placement, with an OpenAI-compatible HTTP API for deployment across modern AI infrastructure.

## Status

This repository holds the engine's manuals by feature (`docs/manual/`) and the OpenAPI reference of its HTTP API
(`docs/qml-openapi.yaml`). The source code, tests, tool servers and web UI will be published here later; section 8 shows
how they are built and run.

- Engine: C++17 and CUDA, OpenAI-compatible HTTP API
- Targets: NVIDIA data-center GPUs (Blackwell, Hopper) and workstation / consumer GPUs (Ada, Ampere), on-premises deployment
- License: to be announced with the source release
- Web UI: default — the engine's own web UI (sign-up with administrator approval, login, personal API keys for OpenAI clients)
- QMLV-STUDIO: ready — the video production tool on the engine's generation APIs (section 3)
- Security: verified (2026-12-16) — encryption and stored-session checks on every device and store (SQLite, PostgreSQL); described in `docs/manual/security.md`

Recent work (2026-12):

- Amazon Ergo 1.1T on two B200 with most of its 575 GB of experts in host memory: 26.3 ms/token (38.0 tok/s) for one user (25.2 ms with `--expert-host lend`), 61.5 tok/s for 4 users, target 20 ms (section 3)
- DeepSeek-V4.1-Flash on two B200: 5.64 ms/token (177 tok/s) for one user with tensor parallelism, 3.24-3.53 ms/token (283-309 tok/s) with speculative decoding (section 3)
- DeepSeek-V4.1-Flash on one H200 with its experts in GPU memory, host memory and an SSD store: 12.7 ms/token (78 tok/s) for one user, 11.1 ms (90 tok/s) with CPU threads computing the experts in host memory (section 3); about 207 tok/s for 8 users (2026-12-11)
- One model split over several GPUs (`--gpus N`)
- Video with sound (MiniMax-H3), video (Wan2.2 T2V-A14B), pictures (Qwen-Image-2512) and music (ACE-Step 1.5) on the engine's kernels, used by QMLV-STUDIO (section 3)
- Qwen4-35B-A3B with its next-token prediction layers: 2.64 ms/token (379 tok/s) for one user on H200 (section 3), and on an 8 GB RTX 4070 Laptop GPU with the experts in host memory

## Contents

1. [Features](#1-features)
2. [Design](#2-design)
3. [Models and devices](#3-models-and-devices)
4. [Security](#4-security)
5. [Performance against vLLM and SGLang (2026-11)](#5-performance-against-vllm-and-sglang-2026-11)
6. [Updates since the measurements](#6-updates-since-the-measurements)
7. [Roadmap](#7-roadmap)
8. [Build and run](#8-build-and-run)

## 1. Features

| Property | What the engine does |
|---|---|
| Identity | Every continuation, restore, export, read and deletion of a session is checked against the authenticated tenant and user. |
| Persistence | A conversation is kept on the server as its token log and its KV, in a store with one file per session (int8 KV as an option). After a restart a session continues from what was stored. |
| Continuity | A conversation longer than the model's context continues: the oldest turns are archived (TAWT) and the relevant ones are brought back when a question needs them (RIG). The same input on the same model gives the same next token after a restart, an eviction or a restore (bit-identical on the same GPU kind). |
| Isolation | One session's KV is never an input, a storage key or a leftover buffer of another session; the server, not the client, decides which stored KV a request may reuse. |
| Security | Stored sessions can be encrypted with AES-256-GCM; the key-encryption key lives in a file or a PKCS#11 HSM and can be rotated; access, keys and tool calls are written to a chained audit record (section 4). |
| Governance | Per-tenant tool and model policies, tool-call approval, expiring API keys, an audit record of access and tool calls. |
| Speed | Throughput, cost and energy against vLLM and SGLang are in section 5. |

Conversation memory, measured on the engine: in one conversation of 20,000 turns, far longer than the model's context,
500 questions about facts stated in earlier turns were all answered correctly (Qwen3-30B-A3B, median response 84 ms).

## 2. Design

```
                    requests (HTTP API)
                           |
+--------------------------v---------------------------+
| Identity gate: tenant, user and session verified     |  Identity
+------------------------------------------------------+
| Sessions          Conversation memory   Tool gateway |  Isolation
| KV per owner      TAWT archive,         policy and   |  Continuity
|                   RIG recall            approval     |
+------------------------------------------------------+
| Scheduler, executor and GPU kernels                  |  Speed
+------------------------------------------------------+
| Session store: token log + verified KV per owner,    |  Persistence
| encryption (option), keys, chained audit record      |  Security
+------------------------------------------------------+
                 NVIDIA data-center GPUs
```

The engine is a set of shared libraries in layers; a library uses only the libraries below it (version 1.0):

```
qml_serve                    the server program
  libqml_server              HTTP API, streaming, attachments
    libqml_engine            sessions, scheduling, sampling, KV placement, tools, shared sessions
      libqml_rig             conversation memory: TAWT, RIG search, knowledge, embeddings
      libqml_model           model formats (GGUF, safetensors, weight image), tokenizers, vision encoders
      libqml_runner          executor of a model's layers
        libqml_device        per-GPU-kind kernels
        libqml_attention     attention kernels, cuDNN attention
        libqml_tensor        tensor kernels: matmul, experts, norms, quantized blocks
      libqml_store           session store; kinds loaded on use: LMDB, SQLite, PostgreSQL
        libqml_security      keys, AEAD, JWT and signed-request checks, audit chain
          libqml_common      status, text, JSON, hashes, identity types
```

## 3. Models and devices

The engine runs its own kernels on each GPU kind. Models are read from GGUF files or Hugging Face safetensors folders.

| Device | GPU kind | What was tested |
|---|---|---|
| NVIDIA B200 (x 2) | sm_100 | Qwen4-35B-A3B (with its own next-token prediction layers); DeepSeek-V4.1-Flash on two GPUs, with tensor parallelism and speculative decoding (in the engine since 2026-12-15: `--gpus 2 --mtp-tokens 5`); Amazon Ergo 1.1T (575 GB of MXFP4 experts, most of them in host memory) split over two GPUs |
| NVIDIA H200 | sm_90 | Qwen3-30B-A3B, Qwen3-VL-30B-A3B-Instruct, Qwen3-32B, Qwen3-Coder-30B-A3B, Llama-3.1-8B, gpt-oss-20b, Gemma 4 31B (service tests with tools, images and video); DeepSeek-V4.1-Flash with its experts in GPU memory, host memory and an SSD store; SenseNova U1.5 image generation; MiniMax-H3 video, Qwen-Image-2512 pictures and ACE-Step 1.5 music on one GPU |
| NVIDIA RTX A6000 (48 GB) | sm_86 | Qwen4-35B-A3B Q8_0 with every weight on the GPU; Wan2.2 T2V-A14B and MiniMax-H3 video on two GPUs |
| NVIDIA RTX 4090 (24 GB) | sm_89 | Qwen4-35B-A3B Q8_0 (38 GB) on a 24 GB GPU: experts in host memory with a GPU expert cache, image input; Qwen3.5-35B-A3B (Q3_K_M, Q4_K_M, Q8_0); Qwen3-4B, Qwen3.5-0.8B / 4B, Qwen2.5-0.5B, Llama-3.2-3B, Llama-3.1-8B, Mistral-7B, gpt-oss-20b, Gemma 4 E2B, GLM-4.7-Flash |
| NVIDIA RTX 4070 Laptop (8 GB) | sm_89 | Qwen4-35B-A3B UD-Q4_K_XL with 31 GB of host memory: experts and the n-gram embedding tables outside the GPU, long conversations with archived turns; Qwen3-30B-A3B Q4_K_M with its experts in host memory |

Models larger than the GPU: the experts of a mixture-of-experts model stay in host memory, the GPU keeps the most
recently used ones, and the routing and the cache run on the GPU without a host round trip. The same input gives the
same output as with all weights on the GPU.

Weight formats: BF16 / F16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ3_XXS, IQ4_XS, IQ4_NL (token tables), MXFP4, FP8.

### Multimodal

Images and video go into the same server-side session as text; the vision encoders run on the engine's own kernels.

| Input or output | Tested models | Also in the engine |
|---|---|---|
| Image input | Qwen3-VL-30B-A3B-Instruct, Gemma 4 31B, Qwen3.5-35B-A3B, Qwen4-35B-A3B | encoders of the Qwen2-VL, Qwen2.5-VL and Qwen3-VL families, Gemma 3, Gemma 4, Pixtral, Idefics3, InternVL |
| Video input | Qwen3-VL-30B-A3B-Instruct (measured in section 5.3), Gemma 4 31B | |
| Image generation | SenseNova U1.5, on the model's own layers; Qwen-Image-2512 (below) | |
| Video generation with sound | MiniMax-H3, Wan2.2 T2V-A14B (below) | |
| Music generation | ACE-Step 1.5 (below) | |
| Robot actions (vision-language-action) | SmolVLA, in a robot simulation | OpenVLA-OFT |

### Video, image and music generation

One server takes a video model folder and, beside it, an image model folder and a music model folder
(`qml_serve --model`, `--image-model`, `--music-model`). Videos and pictures are requested in the forms of OpenAI's Videos and
Images APIs; music uses jobs of the same form as videos. A video job reports its stage and sampling step, can be cancelled
while it is being made, and the model list names each model's request limits. The transformers, text encoders, VAEs and
samplers of these models run on the engine's kernels; each part was compared with the model's official implementation on
the same inputs before the whole pipeline was.

| Model | Request | Against the official implementation | Time |
|---|---|---|---|
| MiniMax-H3 (video with sound from text, from a first / last frame, or from reference images) | 960 x 544, 5 s at 24 fps, 50 steps | transformer call: relative error 1.0% | H200: 112 s (1344 x 768: 320 s; up to 1344 x 768 at 10 s). 2 x RTX A6000: 353 s, 62 s with the 8-step LoRA |
| Wan2.2 T2V-A14B (video from text) | 832 x 480, 81 frames | | 2 x RTX A6000: 1,258 s at 40 steps, 45 s with the 4-step LoRA |
| Qwen-Image-2512 (picture from text) | 1024 x 1024, 50 steps | transformer call 0.4%; the picture from the same noise: PSNR 30.8 dB | H200: 20 s (sampling 19.5 s; official pipeline 17.7 s) |
| ACE-Step 1.5 base (instrumental music from text) | 30 s, 48 kHz stereo, 50 steps | transformer call 1.0%; latent after the first step 0.2% | H200: 5.1 s (official 3.2 s) |

Tested on one H200 with the three models open together (101 GB of GPU memory idle, 111 GB at most during a
1344 x 768 video of 10 s): 27 API checks (keys, model list and limits, pictures, music jobs, video stage and cancel) and the
engine's unit tests passed. Not there yet: picture editing, songs with lyrics.

Samples made by the engine on H200 (MiniMax-H3 video frames; Qwen-Image-2512 pictures):

| Video from text ([MP4 with sound](media/qml-gen-video-minimax-h3.mp4)) | Video from text in QMLV-STUDIO: a humpback whale breaching in the open Pacific, 10 s ([MP4 with sound](media/qml-gen-video-whale.mp4)) |
|---|---|
| ![MiniMax-H3 video frame](media/qml-gen-video-minimax-h3.jpg) | ![MiniMax-H3 whale video](media/qml-gen-video-whale.webp) |

| Picture from text (1344 x 768) | Character sheet (1024 x 1024) |
|---|---|
| ![Qwen-Image picture](media/qml-gen-image-qwen-image.jpg) | ![Qwen-Image character sheet](media/qml-gen-image-character-sheet.jpg) |

A production tool on these APIs: QMLV-STUDIO (a separate project) takes a script to a finished video in steps — script, scenes,
elements (characters, places, props), videos, review, export — with a language model on an RTX 4090 as the director and the
H200 server above for videos, pictures and music.

| Projects | Script and story settings |
|---|---|
| ![QMLV-STUDIO projects](media/qmlv-studio-projects.jpg) | ![QMLV-STUDIO script](media/qmlv-studio-script.jpg) |

| Elements (characters with fixed descriptions) | Editing (a scene playing in the preview, the render queue) |
|---|---|
| ![QMLV-STUDIO elements](media/qmlv-studio-elements.jpg) | ![QMLV-STUDIO editing](media/qmlv-studio-edit.jpg) |

| Flow (the project as nodes: inputs, the director, generation, review, output) | Review (narration match and frame checks per scene) |
|---|---|
| ![QMLV-STUDIO flow](media/qmlv-studio-flow.jpg) | ![QMLV-STUDIO review](media/qmlv-studio-review.jpg) |

### Speed by model

One engine at a time; 1 user = one request at a time, decode time per generated token; concurrent = generated tokens
per second of all requests together. A reference engine is listed only where it ran on the same device on the same day.

| Device | Model (weights) | 1 user | Prompt | Concurrent requests | Reference, same device |
|---|---|---|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T (55B active; MXFP4 experts in host memory, layers split over two GPUs) | 26.3 ms/token (38.0 tok/s); 25.2 ms with `--expert-host lend` (2026-12-16) | 465 tokens: first token 1.95 s; 3,180 tokens: 3.3 s | 4: 61.5 tok/s (65.0 ms a step) | not measured |
| 2 x B200 | DeepSeek-V4.1-Flash, split over two GPUs | in the engine: 5.64 ms/token (177 tok/s) with tensor parallelism, 3.24-3.53 ms/token (283-309 tok/s) with speculative decoding; the separate test build before it: 5.70 / 1.80 ms/token (1.80 on one short prompt; 3.28 over 100 prompts) | | not measured yet (one user only so far) | vLLM: 1.79 / 5.50 ms/token |
| B200 | Qwen4-35B-A3B (BF16) | 227 tok/s | | 32: 3,344-3,402, 64: 4,776-4,833 tok/s | vLLM 4,068 / 5,984, SGLang 3,600 / 5,355 tok/s at 32 / 64 |
| H200 | Qwen4-35B-A3B (BF16), next-token prediction layers on | 2.64 ms/token (379 tok/s) English, 2.75 ms/token Korean; 3.80 ms/token (263 tok/s) without next-token prediction | 3,621 tokens: first token 0.13 s | 8: 1,584, 32: 3,630 tok/s (2026-12-09) | vLLM 1,572 / 3,784 tok/s at 8 / 32 (2026-12-09) |
| H200 | Qwen3-30B-A3B (BF16) | | | 8: 1,045, 32: 2,612, 64: 3,945 tok/s | SGLang 997 / 2,484 / about 3,678 (section 5.2) |
| H200 | Gemma 4 31B (BF16, dense) | 16.91 ms/token (59.1 tok/s); reading its 61.4 GB of weights takes at least 12.8 ms a token at the GPU's peak bandwidth | 4,523 tokens: first token 0.66 s | | |
| H200 | DeepSeek-V4.1-Flash: dense weights on the GPU, experts in GPU memory, host memory and an SSD store (LMDB) | 12.74 ms/token (78.5 tok/s) English; 11.1 ms/token (90 tok/s) with 22 CPU threads computing the uncached experts (`--expert-store-cpu 22`) | 4,968 tokens: first token 18.5 s (16.7 s with `--expert-store-cpu 22`) | | |
| RTX A6000 | Qwen4-35B-A3B (Q8_0), all weights on the GPU | 8.41 ms/token (119 tok/s); 7.50 ms with next-token prediction (2026-12-10) | 497 tokens: first token 187 ms; 14,887 tokens: 3.31 s (2026-12-10) | 8: 313-316 tok/s; 16: 336 tok/s (2026-12-10) | |
| RTX 4090 | Qwen4-35B-A3B (Q8_0, 38 GB) on 24 GB: experts in host memory | 9.00 ms/token (111 tok/s) (2026-12-16) | 385 tokens: first token 1.00 s | 8: 140.6 tok/s | |
| RTX 4090 | Qwen3.5-35B-A3B (Q4_K_M), all on the GPU | 4.43 ms/token (226 tok/s); 3.23 ms with next-token prediction | 497 tokens: first token 89 ms | | |
| RTX 4090 | Qwen3.5-35B-A3B (Q3_K_M), all on the GPU | 4.72 ms/token (212 tok/s) | 2,589 tokens: 264 ms | 8: 536.7 tok/s | llama.cpp 5.79 ms/token, 2,589 tokens 376 ms, 8: 311.0 tok/s |
| RTX 4090 | Qwen3-4B (BF16) | 9.52 ms/token (105 tok/s) | | 8: 621, 32: 1,401 tok/s | SGLang 0.5.20: 9.15 ms/token, 648 / 1,532 tok/s |
| RTX 4070 Laptop (8 GB) | Qwen4-35B-A3B (UD-Q4_K_XL, 22 GB experts) with 31 GB of host memory | 29.2 tok/s (English), 36.1 tok/s (Korean) (2026-12-10) | 3,643 tokens: first token 8.3 s (2026-12-10) | | |
| RTX 4070 Laptop (8 GB) | Qwen3-30B-A3B (Q4_K_M, 18.6 GB) with its experts in host memory (`--expert-host lend`) | 26.9 ms/token (37.2 tok/s) English, 19.8-20.2 ms/token (about 50 tok/s) Korean | 5,425 tokens: first token 4.7 s | | |

Measured again on 2026-12-14 with this engine version (conversation memory retrieval off, no date line, one untimed answer
first): the 1-user and prompt numbers of H200 Qwen4-35B-A3B, Gemma 4 31B and DeepSeek-V4.1-Flash, the RTX A6000 numbers
without a date, and RTX 4070 Laptop Qwen3-30B-A3B. The other numbers come from earlier days and engine versions
(2026-11-17 to 2026-12-12).

### Amazon Ergo on two B200

Amazon Ergo has 1.1T parameters (55B active): 64 layers, 256 MXFP4 experts a layer (575 GB), dense weights in BF16. Two
B200 hold 366 GB, so most experts stay in host memory and the GPUs keep a cache of the experts used last.

Layers split over the two GPUs, experts in host memory with a GPU expert cache, expert copies over both GPUs' PCIe links
(`--gpus 2 --expert-host on --expert-peer on`).

| Decode speed | Now | Target |
|---|---|---|
| 1 user | 26.3 ms/token (38.0 tok/s); 25.2 ms with `--expert-host lend` | 20 ms/token (50 tok/s) |
| 4 users | 61.5 tok/s (65.0 ms a step) | |
| First token, 465-token prompt | 1.95 s (4 users: 1.99 / 4.34 s) | |

## 4. Security

### 4.1 Session state is user data

Stored KV is user data, not a performance cache. The owner is part of the address of every piece of session state; the
token log is the record of a conversation and KV is a verified copy derived from it; state and keys are kept per owner.

### 4.2 Security functions

| Function | What the engine does |
|---|---|
| Keys | A data key (DEK) per encrypted session, wrapped by a key-encryption key (KEK) in a file or a PKCS#11 HSM; rotation |
| Encryption | AES-256-GCM, bound to the owner, session version and position of each chunk |
| Integrity | A keyed MAC per chunk for unencrypted sessions; a store rolled back to an older copy is detected |
| Recovery | KV that fails its check is computed again from the token log |
| Deletion | Deleting a session deletes its key (crypto-erasure) |
| Memory | Keys locked in memory and kept out of core dumps |
| Audit | A chained record of access, keys and tool calls; a removed tail is detected |

### 4.3 Compared with vLLM, SGLang and llama.cpp

qml-engine serves from one program: its kernels and executor, KV store, conversation memory, authentication and tool
gateway work under one access policy, so these features need no external cache layer or gateway.

| | qml-engine | vLLM | SGLang | llama.cpp (llama-server) |
|---|---|---|---|---|
| API keys | stored as SHA-256 hashes; expiry and revocation without a restart | key given as an option or environment variable | key given as an option | keys given as an option or a file |
| User identity | tenants, users, JWT and signed requests | none (one key) | none (one key) | none |
| Isolation of reused KV | decided by the server from the authenticated user; no KV shared between users | per request: `cache_salt` sent by the client | per request: `cache_salt` sent by the client | none (slots shared by all requests) |
| Stored KV | sessions encrypted with AES-256-GCM (option) | not stored by the engine (external caches such as LMCache) | host and storage tiers (HiCache), not encrypted by the engine | slot files, not encrypted |
| Key management | key-encryption key in a file or a PKCS#11 HSM; key rotation of stored sessions | none | none | none |
| Tool calls | run on the server under a per-tenant policy: allowed tools, argument checks, call budgets, approval before a call runs | parsed; run by the client | parsed; run by the client | parsed; run by the client |
| Audit | a chained record of session reads and deletions, refused access, administrator reads, key creation and revocation, tool calls and approvals | request logs | request logs | request logs |

The other engines are described from their documentation as of 2026-12-02. External KV caches (LMCache, HiCache
storage backends) add their own settings.

## 5. Performance against vLLM and SGLang (2026-11)

Measured from 2026-11-13 to 2026-11-17 with the engine of that time (before version 1.0) on Qwen3 models. The changes
since then are in section 6; the newest numbers by model are in section 3.

| Item | What it shows | Section |
|---|---|---|
| Token throughput at a fixed load | generated tokens per second at 8, 32 and 64 concurrent requests | 5.2 |
| Multi-user workloads | requests per second and time to the first token while the number of users grows: text, image, video, tool calls, slide generation | 5.3 |
| Tokens sent per request | what a client sends with a server-side session and without one | 5.4 |
| Cost and energy | $ per 1,000 requests, $ per 1M tokens, GPU Wh per 1,000 requests, output tokens per joule | 5.5 |
| Billing by tokens sent | the price of the same work when input tokens are billed | 5.6 |

Every number is one run on one NVIDIA H200, one engine at a time, measured from 2026-11-13 to 2026-11-17. The numbers
of vLLM and SGLang were recorded once and not measured again when qml-engine changed; where a qml-engine row comes from
a later run, the text says so.

### 5.1 Test conditions

All three engines served the same models from the same folders on one NVIDIA H200 (141 GB) and received the same
streamed requests through the OpenAI chat API, with a context of 32,768 tokens: Qwen3-30B-A3B (BF16) in section 5.2 and
Qwen3-VL-30B-A3B-Instruct (BF16) in sections 5.3 to 5.6, against vLLM 0.32.0 with LMCache and SGLang 0.5.22 with
HiCache and Mooncake.

Where the engines differ (read these before the results):

| | qml-engine | vLLM | SGLang |
|---|---|---|---|
| What the client sends | a session id and the new message | the whole conversation | the whole conversation |
| Reuse of earlier work | the session's KV stays on the server (and in an int8 store on disk) | prefix KV cache, LMCache (60 GB memory, 100 GB disk) | prefix KV cache, HiCache and Mooncake (100 GB) |
| Vision encoder weights | F16 | BF16 | BF16 |
| Limit of requests at once | 256 (64 where noted) | 256 | 256 |
| Other | conversation memory on (retrieval of archived turns, bge-m3) in sections 5.3 to 5.6 | `--gpu-memory-utilization 0.85` | `--mem-fraction-static 0.85` |

qml-engine ran in the mode that does not keep a result independent of the batch a request runs in (its default keeps
it); vLLM and SGLang have no such guarantee either.

### 5.2 Token throughput at a fixed load

Qwen3-30B-A3B, BF16. Every request is a new conversation: a prompt of about 785 tokens, an answer of 256 tokens,
temperature 0. Eight requests warm up for 20 s, then 60 s are measured. Generated tokens per second:

| Concurrent requests | qml-engine | SGLang | qml-engine / SGLang |
|---|---|---|---|
| 8 | 1,045 | 997 | 1.05 |
| 32 | 2,612 | 2,484 | 1.05 |
| 64 | 3,945 | about 3,678 | 1.07 |

The SGLang numbers are from 2026-11-13 with its default settings. The difference between two runs of qml-engine at 8
requests is about 1.7%. Conversation memory was off in this test.

### 5.3 Multi-user workloads

A closed loop: every user sends a request, reads the answer, waits 3 s and sends the next one. The number of users
grows in stages of 100 s; the last 80 s of a stage are counted. A stage passes with no error and a time to the first
token of at most 2.0 s at the 95th percentile.

#### Text (conversations of several turns)

| Users | qml-engine req/s | first token p50 / p95 (s) | vLLM req/s | p50 / p95 | SGLang req/s | p50 / p95 |
|---|---|---|---|---|---|---|
| 16 | 3.10 | 0.03 / 0.06 | 2.69 | 0.07 / 0.21 | 2.64 | 0.10 / 0.32 |
| 32 | 5.12 | 0.05 / 0.07 | 4.65 | 0.10 / 0.33 | 4.32 | 0.21 / 0.40 |
| 64 | 8.27 | 0.06 / 1.71 | 7.43 | 0.15 / 0.54 | 7.75 | 0.28 / 0.47 |
| 96 | 8.30 | 0.70 / 1.40 | 9.70 | 0.24 / 1.15 | 10.31 | 0.34 / 0.60 |
| 128 | 13.80 | 0.08 / 0.16 | 10.91 | 0.82 / 2.42 | 12.93 | 0.33 / 0.68 |
| 192 | 16.90 | 0.10 / 0.33 | | | 17.54 | 0.50 / 1.09 |
| 256 | 17.41 | 0.14 / 1.88 | | | 20.72 | 0.49 / 2.86 |

The qml-engine rows for 16 to 96 users were recorded with a limit of 64 requests at once, which holds them back from
64 users on; they were not measured again with the limit of 256. After a later change, the stages of 192 and 256 users
run alone gave 18.78 and 21.04 req/s (1.07 and 1.02 times SGLang; first token p95 0.44 s at 256 users); a stage run
alone and a stage of a growing run are not the same condition. Largest number of users that passes: qml-engine 256,
SGLang 192, vLLM 96.

#### Image (one image and a question)

| Users | qml-engine req/s | first token p50 / p95 (s) | vLLM req/s | p50 / p95 | SGLang req/s | p50 / p95 |
|---|---|---|---|---|---|---|
| 16 | 4.85 | 0.03 / 0.11 | 4.67 | 0.10 / 0.29 | 4.50 | 0.15 / 0.30 |
| 32 | 9.46 | 0.04 / 0.12 | 8.63 | 0.20 / 0.63 | 8.60 | 0.23 / 0.43 |
| 64 | 17.99 | 0.06 / 0.19 | 14.35 | 0.50 / 1.28 | 16.43 | 0.33 / 0.43 |
| 96 | 25.56 | 0.12 / 0.35 | 17.38 | 0.96 / 1.61 | 23.58 | 0.34 / 0.55 |
| 128 | 30.94 | 0.27 / 0.98 | 19.40 | 1.52 / 2.24 | 30.11 | 0.40 / 0.68 |

qml-engine has the highest throughput at every stage (1.03 to 1.10 times SGLang). Its first token is the shortest at
the median; at 128 users SGLang is shorter at the 95th percentile (0.68 against 0.98 s). Stages above 128 users were
not measured.

#### Video (16 frames, 1,951 tokens, and a question)

| Users | qml-engine req/s | first token p50 / p95 (s) | vLLM req/s | p50 / p95 | SGLang req/s | p50 / p95 |
|---|---|---|---|---|---|---|
| 16 | 4.81 | 0.03 / 0.32 | 4.75 | 0.08 / 0.36 | 3.05 | 2.80 / 3.04 |
| 32 | 9.49 | 0.05 / 0.29 | 9.22 | 0.08 / 0.45 | | |
| 64 | 15.10 | 0.31 / 0.85 | 14.87 | 0.29 / 2.01 | | |
| 96 | 21.60 | 0.65 / 1.25 | | | | |

The qml-engine rows are with the prefix of a conversation shared between the users of a tenant (the test repeats 512
videos among its users, and vLLM's prefix cache reuses them in the same way). Without that option qml-engine gave
4.81, 8.52 and 12.80 req/s (0.86 to 1.01 times vLLM). SGLang did not pass the first stage: its time to the first token
was 2.80 s at 16 users (0.35 s with one user), with no error.

#### Tool calls and slide generation (qml-engine and vLLM)

| Workload | | 16 | 32 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|
| Tool call | qml-engine req/s | 9.76 | 16.59 | 28.20 | 40.34 | 50.98 | 64.47 | 72.32 |
| | vLLM req/s | 8.90 | 15.65 | 26.67 | 35.02 | 41.04 | 51.59 | 59.17 |
| | first content p95, qml-engine / vLLM (s) | 0.03 / 0.11 | 0.04 / 0.15 | 0.05 / 0.18 | 0.06 / 0.30 | 0.07 / 0.44 | 0.09 / 0.63 | 0.12 / 0.96 |
| Slide | qml-engine req/s | 3.02 | 4.97 | 7.87 | 10.52 | 12.24 | 15.31 | 14.36 |
| | vLLM req/s | 2.60 | 4.09 | 6.08 | 8.05 | 9.34 | 10.84 | 12.10 |
| | first content p95, qml-engine / vLLM (s) | 0.05 / 0.20 | 0.05 / 0.22 | 0.06 / 0.23 | 0.07 / 0.28 | 0.09 / 0.39 | 0.09 / 0.74 | 0.19 / 1.26 |

No request failed. In the slide workload the model's tool arguments were wrong or the tool was not called in 563
requests on qml-engine and 566 on vLLM over the whole run. SGLang has no load record for these two workloads.

### 5.4 Tokens sent per request

Averages at 128 users (text, image) and 64 users (video):

| Workload | qml-engine | vLLM (of which cache hits) | SGLang (of which cache hits) |
|---|---|---|---|
| Text | 259 | 1,461 (1,226) | 1,449 (1,104) |
| Image | 252 | 757 (537) | 756 (528) |
| Video | 988 | 1,990 (about 1,840) | 1,988 (1,617) |

With a session on the server the client does not send the conversation again, so nothing has to be found in a cache.

### 5.5 Cost and energy

Cost per hour = $6.06 (the GPU) + $0.12 per kWh x the GPU's power. Cost of 1,000 requests = cost per hour / 3600 /
(requests per second) x 1000. Cost of 1M tokens = the same cost over the tokens of the whole conversation (input) and
the output. Power is the GPU board's draw read every 2 s (`nvidia-smi`); the host's power is not included.

| Workload, users | Engine | req/s | GPU W | $ / 1,000 requests | $ / 1M tokens | GPU Wh / 1,000 requests | Output tokens / J |
|---|---|---|---|---|---|---|---|
| Text, 128 | qml-engine | 13.80 | 666 | 0.124 | 0.072 | 13.4 | 5.40 |
| | SGLang | 12.93 | 602 | 0.132 | 0.077 | 12.9 | 5.60 |
| | vLLM | 10.91 | 488 | 0.156 | 0.090 | 12.4 | 5.82 |
| Text, 192 | qml-engine | 18.79 | 681 | 0.091 | 0.053 | 10.1 | 7.17 |
| | SGLang | 17.54 | 648 | 0.097 | 0.057 | 10.3 | 7.08 |
| Text, 256 | qml-engine | 21.04 | 688 | 0.081 | 0.047 | 9.1 | 8.04 |
| | SGLang | 20.72 | 666 | 0.082 | 0.048 | 8.9 | 8.10 |
| Image, 128 | qml-engine | 32.56 | 641 | 0.052 | 0.065 | 5.5 | 2.22 |
| | SGLang | 30.11 | 520 | 0.057 | 0.071 | 4.8 | 2.48 |
| | vLLM | 19.40 | 299 | 0.087 | 0.109 | 4.3 | 2.81 |
| Video, 64 | qml-engine | 15.09 | 305 | 0.112 | 0.055 | 5.6 | 1.86 |
| | vLLM | 14.87 | 301 | 0.114 | 0.056 | 5.6 | 1.83 |
| Tool call, 64 | qml-engine | 27.99 | 594 | 0.061 | 0.062 | 5.9 | 2.72 |
| | vLLM | 26.67 | 523 | 0.064 | 0.065 | 5.5 | 3.05 |
| Slide, 64 | qml-engine | 7.72 | 677 | 0.221 | 0.132 | 24.4 | 3.80 |
| | vLLM | 6.08 | 545 | 0.280 | 0.166 | 24.9 | 3.78 |

- The cost of a request follows the throughput, because the GPU's price is 99% of the cost per hour: qml-engine is the
  lowest in every row (1 to 7% below SGLang, 1 to 40% below vLLM).
- The GPU's energy per request does not follow it. qml-engine uses as much or less in the rows text 192, video 64 and
  slide 64, and 2 to 28% more in text 128 and 256, image 128 and tool call 64. The difference is the cost of the
  engine's conversation memory, which ran in every qml-engine row and which the other engines do not have: TAWT (the
  front of a long conversation is archived instead of dropped) and RIG (every turn is indexed, and the archived turns
  a question needs are found by BM25 and by bge-m3 semantic search on the GPU and put back). In a separate run of 32
  users on the same GPU, qml-engine drew 583 W with this memory on and 526 W with it off; SGLang drew 504 W.
- A low power reading is not always an efficient engine: where a GPU waits for work on the host (vLLM with images:
  46% GPU utilization), the reading is low and so is the throughput.
- The qml-engine rows text 192 and 256, image 128 and video 64 are stages run alone after later changes; the other
  rows are stages of the growing runs of section 5.3.

### 5.6 Billing by tokens sent

The same work priced by tokens, at $0.12 per 1M input tokens and $0.50 per 1M output tokens, in $ per 1,000 requests.
The discounted columns apply a cached-input price of 0.25 or 0.1 times the input price to the other engines' cache
hits.

| Workload, users | qml-engine | Whole conversation, list price | Cached input at 0.25 | Cached input at 0.1 |
|---|---|---|---|---|
| Text, 192 | 0.164 | 0.306 | 0.201 | 0.181 |
| Image, 128 | 0.053 | 0.112 | 0.065 | 0.055 |
| Tool call, 32 | 0.050 | 0.139 | 0.067 | 0.053 |
| Slide, 32 | 0.201 | 0.328 | 0.245 | 0.228 |

Video is left out of this table: its test repeats videos between users, and how much of that reuse a price list
discounts differs by provider.

### 5.7 Not measured

- Stages above 128 users with images; text at 16 to 96 users with qml-engine's limit of 256 requests at once.
- Tool calls and slide generation on SGLang.
- The host's power. The energy of the conversation memory by part (archive, index, search) and per workload; the
  decision model that picks among the retrieved turns is off by default and did not run in these tests.
- More than one run per number.

## 6. Updates since the measurements

Current version: 1.0.1. The engine is built as shared libraries in layers (section 2).

| Date | Changes |
|---|---|
| 2026-12-15 | Amazon Ergo 1.1T on two B200: 26.3 ms/token (38.0 tok/s) for one user (25.2 ms with `--expert-host lend`), 61.5 tok/s for 4 users; first token of a 465-token prompt 1.95 s (section 3). |
| 2026-12-12 - 12-13 | Amazon Ergo 1.1T on two B200 with its experts in host memory: layers split over GPUs (`--gpus N`), expert copies over both GPUs' PCIe links (`--expert-peer`), faster expert and dense kernels with the same answers: 34.0 ms/token for one user, target 20 ms (section 3). |
| 2026-12-11 - 12-12 | Generation models on the engine's kernels: MiniMax-H3 (video with sound; first / last frame, reference images), Wan2.2 T2V-A14B, Qwen-Image-2512 (pictures), ACE-Step 1.5 (music). One server for the three kinds (`--image-model`, `--music-model`), video jobs with stage, step and cancel, request limits in the model list. MP4 on GPUs without a hardware encoder. |
| 2026-12-10 | Qwen4-35B-A3B from GGUF files (Q8_0, UD-Q4_K_XL) with its next-token prediction layer; next-token prediction for Qwen3.5 MoE GGUF files. RTX 4090: grouped int8 expert kernels, next token chosen on the GPU, hyper-connection weights read as Q8_0. Prefill buffers and the vision encoder share the expert cache's memory (`--expert-host lend`). Answers without Han ideographs or kana decided by the request's language (`--block-char-china auto`). First token sped up by a warm-up at start (`--warm-up`). Qwen4-35B-A3B on an 8 GB RTX 4070 Laptop GPU. |
| 2026-12-06 - 12-09 | Qwen4 speed on H200 and B200 (recurrent models overlap their decode steps; prefill kernels for B200 with Tensor Memory and TMA). H200 Qwen4 with next-token prediction: 414 / 1,584 / 3,630 tok/s at 1 / 8 / 32 requests (vLLM 342 / 1,572 / 3,784). Experts of a mixture-of-experts model in host memory with a GPU expert cache (`--expert-host`); n-gram embedding tables in host memory (`--ple-host`). Answers without Han ideographs on request. DeepSeek-V4.1-Flash on two B200 (separate test build). |
| 2026-12-04 - 12-05 | Raon-1 (nano, mini, preview), MXFP8 experts kept as stored. Qwen4-35B-A3B: gated hyper-connections, gated delta net, n-gram per-layer embedding, sparse attention, its own next-token prediction layer. Gemma 4 31B decode on H200 20.83 -> 18.97 ms/token. |
| 2026-12-01 - 12-02 | Int8 KV on the GPU (`--kv-dtype int8`). Clients that send the whole conversation continue from the stored KV after side calls (`--conv-branch`). Tool-call approval API. API keys stored as hashes with expiry and revocation. Key-encryption key in a PKCS#11 HSM, with rotation of stored sessions. |
| 2026-11-28 - 11-30 | `qml_convert`: a Hugging Face model folder into the engine's format. A request waits for KV room instead of failing (`--kv-wait-ms`). Decode graphs kept in a bounded cache. Every source free of compiler warnings under 37 more warning options. Batch-invariant mode fixed for two speed shortcuts. |
| 2026-11-27 | Version 0.5.0 (single program) and version 1.0.0 (shared libraries by layer). Image generation on the model's own layers (SenseNova U1.5). Attention of head width 512 / 576 on GPUs with 99 KB of shared memory (RTX 4090). |
| 2026-11-24 - 11-26 | Tool servers and other child processes no longer inherit the engine's open session files. Int8 stored KV of models with recurrent and sliding-window states restored correctly. |
| 2026-11-18 - 11-20 | Two-model service on H200 (Gemma 4 31B, Qwen3-Coder-30B-A3B): tool calls, message pages and usage in the OpenAI forms, session cost records. Image, video and audio inputs declared per model. First RTX 4090 (sm_89) device kind. |

## 7. Roadmap

Planned, in no fixed order and without dates:

- Video generation: Wan2.2 text-to-video (14B experts), with the text encoder, the diffusion transformer, the sampler and
  the video decoder on the engine's own kernels; the reference run is set up, the engine part is not done yet
- The OpenAI Responses API, with the engine's features behind its standard fields (`previous_response_id`,
  `conversation`, `store`, `truncation`, `safety_identifier`, `cache_salt`) instead of engine-specific parameters
- Conversations of clients that send the whole conversation found without any client-side id
- FP4 computation on NVIDIA Blackwell
- Release of executables and a container image, then of the source code

## 8. Build and run

The source code is published here later; these are the steps for it.

### Build

Requirements: CMake 3.22+, a C++17 compiler, CUDA Toolkit 13 (built and tested with 13.0), SQLite3, LMDB,
OpenSSL, libevent; optional cuDNN 9 with its frontend headers (prefill attention, `-DQML_CUDNN_FRONTEND_INCLUDE=...`)
and the PostgreSQL client library (session metadata in PostgreSQL). The engine runs on its own kernels; a llama.cpp build
is needed only for the comparison tests (`-DQML_GGML_ROOT=/path/to/llama.cpp`).

```
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90   # e.g. 86, 89, 90, 100
cmake --build build
```

### Run

Two ways, by who uses it:

| | one person on one machine | a server for many people |
|---|---|---|
| what runs | `qml_serve` alone | `qml_serve` + the web UI in `ui/` |
| engine address | `--host 127.0.0.1` | `--host 127.0.0.1` (only the web UI reaches it) |
| login, keys | none (any API key text) | sign-up and login in the web UI, personal API keys `qck_...` |
| users | one | an account each; chats and memory kept per account |
| tools (RSS weather, news, ...) | every server of `--mcp-config` works without a tool policy | allowed by the tenant's tool policy; the web UI puts a default one (weather, news) where none is stored |
| OpenAI client | `base_url=http://127.0.0.1:8080/v1` | `base_url=http://WEB-UI/v1`, `api_key=qck_...` |

One person:

```
build/qml_serve --model model.gguf --store ./store --mcp-config mcp.json
```

A server for many people (the engine takes only the web UI's signed identity):

```
build/qml_serve --model model.gguf --store ./store --mcp-config mcp.json --auth gateway --gateway-secret-file gw.secret
ui/run.sh --host 0.0.0.0 --port 8120
```

The web UI prints the administrator `admin` and a temporary password at its first start; accounts are kept in SQLite or
PostgreSQL (`ui/README.md`). `tools/mcp/README.md` lists the tool servers and the `mcp.json` form. The HTTP API
(OpenAI-compatible chat plus session, memory and administration endpoints) is described in `docs/qml-openapi.yaml` and
`docs/manual/api.md`, authentication in `docs/manual/accounts.md`, security in `docs/manual/security.md`, devices in
`docs/manual/devices.md`.

Deployment notes:

- Put `--store` on a local disk: SQLite and LMDB on a network file system lock files over the network on every read.
- Without `--api-key-file` the engine listens on loopback only. Put the web UI behind HTTPS when it is reached over a
  network.
- Conversations are encrypted per chat when the user picks it and the engine runs with `--kek-file` (or a PKCS#11 HSM).

### Tests

`ctest --test-dir build`. Model tests read models from `QML_TEST_MODEL_DIR` and are skipped when a model is missing.
`python3 ui/test/accounts_check.py` checks the web UI's accounts without a GPU.

## Contact

KPST (Korea Platform Service Technology Co., Inc.)
