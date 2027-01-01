---
title: QML Engine
description: A stateful multimodal AI serving engine for long-running, multi-user and multi-tenant workloads, in C++17 and CUDA
---

<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->

# QML Engine

**QML Engine is a stateful multimodal AI serving engine for long-running, multi-user and multi-tenant workloads.**
It serves LLM, VLM, VLA and generation models behind an OpenAI-compatible HTTP API. It is written in C++17 and CUDA with
its own GPU kernels.

[Source on GitHub](https://github.com/KPST-LAB/Qml-engine) ·
[Install](manual/install.md) ·
[Manuals](manual/README.md) ·
[API reference (OpenAPI)](qml-openapi.yaml) ·
[Changelog](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)

## Recent updates

| Date | Update |
|---|---|
| 2027-01-02 | **Agnes 3.1 Flash** (42B mixture of experts, the layer structure of Qwen4) runs from its GGUF Q4_K_M file: Jetson AGX Thor 53 tok/s, 62 tok/s with `--mtp-tokens 1`; image input with its mmproj file. Source build; not in the pip package 0.1.9 ([devices.md](manual/devices.md)) |
| 2026-12-31 | **Release 0.1.9:** the updates since release 0.1.8 in one version: Muse Glimmer 1.5 30B SubFP4 (2-bit) on the engine's own kernels, the chat template of Qwen4-35B-A3B, the server tool `qml__read_chat`, `--tool-rounds`; in the source build more tokens for several users on the NVIDIA A100 ([release notes](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)) |
| 2026-12-31 | **Muse Glimmer 1.5 30B SubFP4** (`ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`, 2-bit E8 lattice codes) runs from its Hugging Face folder on the engine's own kernels: 10.4 GB of weights; one user RTX A6000 72 tok/s, H200 117 tok/s; 16 users 550 and 1,129 tok/s ([devices.md](manual/devices.md)) |
| 2026-12-31 | **Long-term memory test, our own run:** 451 questions about long records of earlier work, 365 right (80.9 %), run with the benchmark's own program and judged by GPT-5.2; finding the evidence takes 20 s a question on average, median 14 s (Qwen4-35B-A3B, B200). Not on the benchmark's leaderboard ([memory.md](manual/memory.md) section 9) |
| 2026-12-31 | **NVIDIA A100, ten models:** Qwen3.5-35B-A3B, Qwen3-30B-A3B, gpt-oss-20b, Nemotron-Labs Cascade-3 30B-A3B, GLM-4.7-Flash, Gemma 4 26B and 31B, Muse Glimmer 1.5 30B and Llama 3.1 8B beside Qwen4-35B-A3B; more tokens with 8 users: Llama 3.1 8B 448 -> 738 tok/s, Qwen4 482 -> 520-540 tok/s ([devices.md](manual/devices.md)) (source build) |
| 2026-12-31 | **Jetson AGX Thor:** DeepSeek-V4.1-Flash with its experts on the SSD, and Qwen4-35B-A3B UD-Q4_K_XL at 60 tok/s (8 users 142-144 tok/s), in the speed table |
| 2026-12-31 | **Chats:** Qwen4-35B-A3B runs with its own chat template (`reasoning_effort` low and high, its tool call format); the server tool `qml__read_chat` reads the full text of an earlier chat ([memory.md](manual/memory.md)); `--tool-rounds N`; dates follow the time zone of the server |
| 2026-12-30 | **Release 0.1.8:** the updates since release 0.1.7 in one version: `--draft-lookup on`, Qwen4-35B-A3B over two GPUs, Muse Glimmer 1.5 30B on a 10 GB GPU, songs continued and corrected, long conversations imported without holding up other requests ([release notes](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)) |
| 2026-12-30 | **NVIDIA A100:** tested with Qwen4-35B-A3B Q8_0 on the 40 GB PCIe card (`QML_SM=80`): one user 179-186 tok/s with `--mtp-tokens 1`, 8 users 482 tok/s; 500 of 500 facts of a 20,000-turn conversation ([devices.md](manual/devices.md)) (source build) |
| 2026-12-30 | **Long conversations:** other requests are answered while a long conversation is imported or forked; of a recalled turn longer than `--rig-budget` the matching part goes in by default ([memory.md](manual/memory.md) section 5.3) |
| 2026-12-30 | **Answers that repeat text of the conversation** (`--draft-lookup on`), such as a file given back with one name changed: 2.0-2.3 times as fast (H200, Qwen3-30B-A3B), with `--mtp-tokens 1` 3.8-5.1 times (B200, Qwen4-35B-A3B BF16, one user), the same answers ([install.md](manual/install.md)) |
| 2026-12-29 | **Qwen4-35B-A3B:** split over two GPUs (`--gpus 2`; 2 x RTX A6000 limited to 24 GB each: 118-121 tok/s, one: 77-93) ([multi-gpu.md](manual/multi-gpu.md)); multi-token prediction for the NVFP4 model (B200, one user 224 -> 289-356 tok/s); its DFlash-2 drafter |
| 2026-12-29 | **Muse Glimmer 1.5 30B on 10 GB:** the 2-bit GGUF (IQ2_XXS) with all layers on an RTX 3080, 43-44 tok/s |
| 2026-12-29 | **Songs continued and corrected:** a part of an earlier song made new, or the song made longer, in the API, a chat and the web UI ([generation.md](manual/generation.md) section 8.3) |
| 2026-12-29 | **Muse Glimmer 1.5 30B:** the DFlash-2 drafter also with the model's own sampling (temperature, top-k, top-p, min-p) and character blocking, the same answers; chat, one user: H200 94 -> 148 tok/s, RTX 4090 52 -> 98 tok/s |
| 2026-12-28 | **Release 0.1.7:** songs with lyrics and a singing voice (ACE-Step 1.5): `lyrics` in the music API, the music model beside a language model that writes the lyrics, songs from a chat with a player in the web UI ([generation.md](manual/generation.md) section 8); stored Muse Glimmer conversations show their answers again ([release notes](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)) |
| 2026-12-28 | **Release 0.1.6:** Mistral 5 Nano Preview 95B on one GPU (H200 185 tok/s, RTX A6000 90, RTX 4090 56-71); Qwen4-35B-A3B UD-Q2_K_XL on an RTX 3080 with 10 GB at 103-115 tok/s; faster memory (RIG) with recurrent models and PostgreSQL ([release notes](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)) |
| 2026-12-27 | **Release 0.1.5:** long conversations with conversation memory (RIG): only the new part of the KV cache is saved after a turn. 20,000 turns, H200, Qwen3-30B-A3B: median time of a question 3.33 -> 0.074 s, the same answers, far less written to the SSD ([release notes](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)) |
| 2026-12-27 | **Release 0.1.4:** `pip install qml-engine` and the set-up command `qml_setup`; nothing is compiled ([release notes](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)) |
| 2026-12-27 | **Release 0.1.3:** the updates below in one version ([release notes](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)) |
| 2026-12-26 | **Qwen4-35B-A3B on the B200:** a new expert kernel; 64 users 5,758 -> 5,891 tok/s, one user 279 -> 291 tok/s, the same answers |
| 2026-12-26 | **Muse Glimmer 1.5 30B:** the DFlash-2 drafter for up to 4 requests at once (H200, one user 60 -> 235 tok/s; RTX 4090 164 -> 187 tok/s); tool calls |
| 2026-12-26 | **Qwen4-35B-A3B UD-IQ4_XS on the RTX 4090:** the whole model in 24 GB; one user 185 tok/s, 272 tok/s with multi-token prediction |
| 2026-12-25 | **Database interface** (`--interface db`): questions from SQL, beside the HTTP API ([db-interface.md](manual/db-interface.md)) |
| 2026-12-23 | **Long answers:** an answer that reaches the end of the context goes on instead of being cut ([memory.md](manual/memory.md) section 4.2) |
| 2026-12-22 | **New models:** Nemotron-Labs Cascade-3 30B-A3B; multi-token prediction for Mistral 5 Flash Preview 422B (2 x B200, one user 7.85 -> 5.39 ms a token) |

All changes: [CHANGELOG.md](https://github.com/KPST-LAB/Qml-engine/blob/main/CHANGELOG.md)

## What it does

| Property | What the engine does |
|---|---|
| Identity | Every use of a session is checked against the authenticated tenant and user |
| Persistence | A conversation is stored as its token log and KV cache, one file per session, and continues after a restart |
| Continuity | TAWT moves the oldest turns to an archive when the context is full; RIG puts the archived turns a question needs back in front of it. On by default, no client change |
| Memory tiers | MoE experts in host RAM with a GPU cache, or in an SSD store; embedding tables read from SSD; session KV on disk |
| Isolation | One session's KV cache is never used by another; the server decides which stored KV a request may reuse |
| Security | Encrypted sessions (AES-256-GCM), keys in a file or a PKCS#11 HSM, chained audit record |
| Governance | Per-tenant tool and model policies, tool-call approval, expiring API keys |

- One conversation of 20,000 turns, 500 questions about earlier facts: 500 of 500 correct (Qwen3-30B-A3B, median
  84 ms; Qwen4-35B-A3B and Amazon Ergo 1.1T also 500 of 500).
- With the session kept on the server a client sends only the new message: 259 tokens a request against about 1,450
  for vLLM and SGLang (Qwen3-VL-30B-A3B, H200, 128 users).

Models run in the format their publishers released (BF16, FP8, MXFP4 experts); the engine does not re-quantize weights
unless an option asks for it. Quantized files for small devices run too: GGUF Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, Q3_K,
IQ4_XS, IQ4_NL, IQ3_XXS, IQ3_S, and NVFP4 experts.

## Design

![Architecture](images/architecture.png)

The engine is a set of shared libraries in layers, with one device library per GPU generation. Details:
[ARCHITECTURE.md](ARCHITECTURE.md).

| Flow | Picture |
|---|---|
| A request through the engine | [request-flow.png](images/request-flow.png) |
| Conversation memory (TAWT and RIG) | [memory-flow.png](images/memory-flow.png) |
| Stored state verification | [state-verification.png](images/state-verification.png) |

## Devices and speed

One build per GPU generation (`QML_SM`): 80, 86, 87, 89, 90, 100 or 110. One user = time per generated token; the
conditions of every row are in [devices.md](manual/devices.md) section 5.

| Device | Model | 1 user | Concurrent | Measured |
|---|---|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T (experts mostly in host memory) | 23.7-23.9 ms (42 tok/s) | 4, different prompts: 42-45 tok/s | 2026-12-18 |
| 2 x B200 | Amazon Ergo 1.1T, dense matrices as Q8_0 (option; answers differ from BF16) | 19.6-20.0 ms (50 tok/s) | 4, different prompts: 47-50 tok/s | 2026-12-18 |
| B200 | Qwen4-35B-A3B BF16 | 291 tok/s, the time to the first token included | 32: 4,056 tok/s; 64: 5,891 tok/s | 2026-12-26 |
| B200 | Qwen4-35B-A3B BF16, `--draft-lookup on --mtp-tokens 1`, answers that repeat a file or letter of the conversation | 0.76-0.91 ms (1,100-1,310 tok/s); 3.41-3.43 ms without both options; the same answers. Other answers: 1.44-2.45 ms | 4 file edits: 1,254 tok/s; 8 mixed: 1,384 tok/s | 2026-12-29 |
| 2 x B200 | Mistral 5 Flash Preview 422B, dense matrices as Q8_0 (option), multi-token prediction | 5.37 ms (186 tok/s) | 8: 650 tok/s | 2026-12-22 |
| 2 x B200 | DeepSeek-V4.1-Flash | 5.63 ms; 3.29-3.53 ms with speculative decoding | | 2026-12-16 |
| H200 | Qwen4-35B-A3B BF16, multi-token prediction | 2.64 ms (379 tok/s) | 32: 3,630 tok/s | 1 user 2026-12-16; 32 users 2026-12-09 |
| H200 | Qwen4-35B-A3B Q8_0, `--draft-lookup on --mtp-tokens 1`, answers that repeat a file or letter of the conversation | 1.87-2.23 ms (450-535 tok/s); 4.71-4.86 ms without both options; the same answers. Other answers: 2.84-3.44 ms | 4 file edits: 509 tok/s | 2026-12-29 |
| H200 | DeepSeek-V4.1-Flash (GPU, host memory, SSD) | 12.74 ms; 11.1 ms with CPU expert threads | | 2026-12-14 |
| H200 | Muse Glimmer 1.5 30B, Meta INT4 GGUF; without and with the DFlash-2 drafter | 9.72 ms (103 tok/s); 4.26 ms (235 tok/s) | with the drafter, 4: 418 tok/s | 2026-12-26 |
| H200 | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 8.58 ms (117 tok/s) | 4: 360 tok/s; 8: 683 tok/s; 16: 1,129 tok/s | 2026-12-31 |
| H200 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 | 5.4 ms (185 tok/s) | | 2026-12-28 |
| H200 | gpt-oss-120b MXFP4, experts in host memory (`--expert-host on`) | 7.0 ms (144 tok/s) | | 2026-12-11 |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0, `--ple-host on` | 7.17-7.25 ms (138-139 tok/s); 5.37-5.60 ms (179-186 tok/s) with `--mtp-tokens 1`, the same answers | 8: 520-540 tok/s; 4 with `--mtp-tokens 1`: 406 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | Qwen3.5-35B-A3B Q4_K_M | 5.61 ms (178 tok/s); 4.26-4.50 ms (222-235 tok/s) with `--mtp-tokens 1` | 8: 560 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | Qwen3-30B-A3B Q8_0 | 5.41 ms (185 tok/s) | 8: 482 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | gpt-oss-20b MXFP4 | 3.78 ms (265 tok/s) | 4: 443 tok/s; 8: 578 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 | 4.82 ms (207 tok/s) | 8: 441 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | GLM-4.7-Flash Q8_0 | 7.80 ms (128 tok/s) | 8: 407 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | Gemma 4 26B-A4B Q8_0 | 6.84 ms (146 tok/s) | 8: 413 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | Gemma 4 31B Q8_0, `--prefill-batch 512` | 31.3-32.5 ms (31-32 tok/s) | 4: 95 tok/s; 8: 166 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | Muse Glimmer 1.5 30B, Meta INT4 GGUF | 18.4-18.9 ms (53-54 tok/s) | 8: 233 tok/s | 2026-12-30 |
| A100 PCIe 40 GB | Llama 3.1 8B Q8_0 | 8.0-8.15 ms (123-125 tok/s) | 8: 738 tok/s | 2026-12-30 |
| 2 x RTX A6000 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (`--gpus 2`) | 10.7 ms (93 tok/s) | | 2026-12-28 |
| 2 x RTX A6000 | Qwen4-35B-A3B Q8_0, `--gpus 2 --ple-host on --mtp-tokens 1` | 6.0-7.6 ms (132-168 tok/s) | 8, without `--mtp-tokens`: 342 tok/s | 2026-12-29 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 | 8.41 ms (119 tok/s) | 8: 313-316 tok/s | 2026-12-16 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 with its DFlash-2 drafter (`--mtp-tokens 7`), code | 5.0-5.3 ms (187-200 tok/s); 8.3 ms (120 tok/s) without the drafter; the same answers | | 2026-12-29 |
| RTX A6000 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (53 GB on 48 GB, `--expert-host lend`) | 11.1 ms (90 tok/s) | | 2026-12-28 |
| RTX A6000 | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 13.9 ms (72 tok/s); Meta INT4 GGUF 28.0 ms | 4: 219 tok/s; 8: 372 tok/s; 16: 550 tok/s | 2026-12-31 |
| RTX 4090 | Qwen4-35B-A3B Q8_0 (38 GB on 24 GB) | 9.00 ms (111 tok/s) | 8: 140.6 tok/s | 2026-12-16 |
| RTX 4090 | Qwen4-35B-A3B UD-IQ4_XS, the whole model on the GPU (`--expert-host off`) | 5.4 ms (185 tok/s); 3.7 ms (272 tok/s) with `--mtp-tokens 1` | | 2026-12-26 |
| RTX 4090 | Muse Glimmer 1.5 30B, Meta INT4 GGUF; with the DFlash-2 drafter | 17.84 ms (56 tok/s); 5.34 ms (187 tok/s) | with the drafter, 4: 323 tok/s | 2026-12-21; drafter 2026-12-26 |
| RTX 4090 | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 | 3.77 ms (265 tok/s) | | 2026-12-22 |
| RTX 4090 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (53 GB on 24 GB, `--expert-host lend`) | 17.7 ms English, 14.0 ms Korean (56-71 tok/s) | | 2026-12-28 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q4_K_XL | 31 tok/s English, 38 tok/s Korean | | 2026-12-16 |
| RTX 4070 Laptop | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 (most experts in host memory) | 38.4-39.4 ms English, 33.3-34.0 ms Korean | | 2026-12-23 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q2_K_XL | 19.9 ms English, 17.3 ms Korean (50-58 tok/s) | | 2026-12-28 |
| RTX 4070 Laptop | the same with the memory search (RIG) on | 22.4 ms English, 18.8 ms Korean (45-53 tok/s) | | 2026-12-30 |
| RTX 3080 (16 GB host) | Qwen4-35B-A3B UD-Q4_K_XL (experts read from the model file) | 60.8 ms English, 39.4 ms Korean (16-25 tok/s) | | 2026-12-28 |
| RTX 3080 (16 GB host) | Qwen3-30B-A3B Q4_K_M (experts read from the model file) | 27.3 ms English, 19.7 ms Korean (37-51 tok/s) | | 2026-12-28 |
| RTX 3080 (16 GB host) | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 (experts read from the model file) | 30.0 ms English, 26.4 ms Korean (33-38 tok/s) | | 2026-12-28 |
| RTX 3080 (16 GB host) | Qwen4-35B-A3B UD-Q2_K_XL, `--ctx 16384` (all experts in GPU and host memory) | 9.7 ms English, 8.7 ms Korean (103-115 tok/s) | | 2026-12-28 |
| RTX 3080 | Muse Glimmer 1.5 30B, IQ2_XXS GGUF (8.63 GB, all layers on the GPU), `--ctx 8192` | 23 ms (43-44 tok/s) | | 2026-12-29 |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | 27.0 ms (37 tok/s) | | 2026-12-16 |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0 | 17.7-18.1 ms (55-57 tok/s) | 8: 124.5 tok/s | 2026-12-17 |
| Jetson AGX Thor | Qwen4-35B-A3B UD-Q4_K_XL | 16.6 ms (60 tok/s) | 8: 142-144 tok/s | 2026-12-18 |
| Jetson AGX Thor | Agnes 3.1 Flash GGUF Q4_K_M | 18.8-19.1 ms (52-53 tok/s); 16.0-16.1 ms (62 tok/s) with `--mtp-tokens 1`, the same answer | 8: 110 tok/s | 2027-01-01 |
| Jetson AGX Thor | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 | 14.4-14.6 ms (69 tok/s) | 8: 122-129 tok/s | 2026-12-22 |
| Jetson AGX Thor | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 | 33.1 ms (30 tok/s) | | 2026-12-28 |
| Jetson AGX Thor | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 51.9 ms (19 tok/s) | 4: 52 tok/s; 8: 99 tok/s; 16: 168 tok/s | 2026-12-31 |
| Jetson AGX Thor | DeepSeek-V4.1-Flash (GPU cache of the shared memory, experts on the NVMe SSD) | 120.6 ms English, 110-112 ms Korean (8-9 tok/s); 63-64 ms and 90-91 ms (11-16 tok/s) with an experimental 3-bit expert store | | 2026-12-23 |

The full table, with more models and the vLLM numbers on the same devices, is in
[devices.md](manual/devices.md) section 5.

## Quick start

With pip (Linux x86-64, glibc 2.35 or newer; RTX 30 / RTX 40 series, RTX A6000, H100, H200, B200; NVIDIA driver 580 or
newer). Nothing is compiled, and the CUDA and cuDNN libraries come with it from NVIDIA's own packages:

```
python3 -m venv qml              # Ubuntu: apt install python3-venv
qml/bin/pip install qml-engine
qml/bin/qml_setup                # asks for language, screen, model, memory and tools, then starts
```

Details: [install.md](manual/install.md). From source (every device, also Jetson):

```
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # finds the GPU generation of this machine
cmake --build build
mkdir -p store
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --window 0 --embed-model none
```

CMake asks `nvidia-smi` for the GPU and builds its kernels. To build for another GPU, or on a machine without one, add
`-DQML_SM=` with `86`, `87`, `89`, `90`, `100` or `110`.

Then call it from any OpenAI client at `http://localhost:8080/v1`. Requirements, models, keys, tools, the web UI and
every option: [install.md](manual/install.md).

## Manuals

| Document | What it covers |
|---|---|
| [install.md](manual/install.md) | **Start here.** From a new machine to a working server; every option of `qml_serve` |
| [convert.md](manual/convert.md) | Model files: GGUF, Hugging Face folders, weight images, the DeepSeek-V4.1 expert store |
| [multi-gpu.md](manual/multi-gpu.md) | Models larger than GPU memory and several GPUs |
| [api.md](manual/api.md) | Using the server from OpenAI clients: chat, streaming, tools, images, generation |
| [accounts.md](manual/accounts.md) | API keys, tenants, gateway authentication, roles |
| [web-ui.md](manual/web-ui.md) | The engine's web UI: sign-up and approval, API keys, skills, administrator screens |
| [tools.md](manual/tools.md) | Tool servers (MCP), tool policy, approvals |
| [memory.md](manual/memory.md) | Sessions, stored state, conversations longer than the context window (TAWT, RIG) |
| [generation.md](manual/generation.md) | Image, video and music generation |
| [qmlv-studio.md](manual/qmlv-studio.md) | QMLV-STUDIO, the video production tool on the engine |
| [storage.md](manual/storage.md) | What the server stores and where, backups, deleting data |
| [security.md](manual/security.md) | Access control, encryption, integrity, rollback detection |
| [devices.md](manual/devices.md) | Hardware, the build for each GPU generation, options that fit, how speeds were measured |

## License

AGPL-3.0-only, or a commercial license:
[LICENSE](https://github.com/KPST-LAB/Qml-engine/blob/main/LICENSE),
[LICENSE-COMMERCIAL.md](https://github.com/KPST-LAB/Qml-engine/blob/main/LICENSE-COMMERCIAL.md).
