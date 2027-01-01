# QML Engine

**Qml-engine is an enterprise-grade, stateful multimodal AI serving engine for long-running, multi-user and
multi-tenant workloads** — LLM, VLM, VLA and generation models behind an OpenAI-compatible HTTP API, in C++17 and CUDA.

- KV-cache persistence: conversations stay on the server (token log and KV cache) and continue after a restart.
- Long-term conversation memory beyond the context window: TAWT archives the oldest turns, RIG brings them back.
- MoE expert offloading across GPU memory, host RAM and NVMe SSD; multi-GPU execution.
- Tenant and user isolation, encrypted sessions, governance and auditable access.
- https://qml.kpst.co.kr
- https://youtube.com/@kpst-lab

## Recent updates

| Date | Update |
|---|---|
| 2027-01-02 | **Agnes 3.1 Flash** (42B mixture of experts, the layer structure of Qwen4) runs from its GGUF Q4_K_M file: Jetson AGX Thor 53 tok/s, 62 tok/s with `--mtp-tokens 1`; image input with its mmproj file. Source build; not in the pip package 0.1.9 ([devices.md](docs/manual/devices.md)) |
| 2026-12-31 | **Release 0.1.9:** the updates since release 0.1.8 in one version: Muse Glimmer 1.5 30B SubFP4 (2-bit) on the engine's own kernels, the chat template of Qwen4-35B-A3B, the server tool `qml__read_chat`, `--tool-rounds`; in the source build more tokens for several users on the NVIDIA A100 ([release notes](CHANGELOG.md)) |
| 2026-12-31 | **Muse Glimmer 1.5 30B SubFP4** (`ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`, 2-bit E8 lattice codes) runs from its Hugging Face folder on the engine's own kernels: 10.4 GB of weights; one user RTX A6000 72 tok/s, H200 117 tok/s; 16 users 550 and 1,129 tok/s ([devices.md](docs/manual/devices.md)) |
| 2026-12-31 | **Long-term memory test, our own run:** 451 questions about long records of earlier work, 365 right (80.9 %), run with the benchmark's own program and judged by GPT-5.2; finding the evidence takes 20 s a question on average, median 14 s (Qwen4-35B-A3B, B200). Not on the benchmark's leaderboard ([memory.md](docs/manual/memory.md) section 9) |
| 2026-12-31 | **NVIDIA A100, ten models:** Qwen3.5-35B-A3B, Qwen3-30B-A3B, gpt-oss-20b, Nemotron-Labs Cascade-3 30B-A3B, GLM-4.7-Flash, Gemma 4 26B and 31B, Muse Glimmer 1.5 30B and Llama 3.1 8B beside Qwen4-35B-A3B; more tokens with 8 users: Llama 3.1 8B 448 -> 738 tok/s, Qwen4 482 -> 520-540 tok/s ([devices.md](docs/manual/devices.md)) (source build) |
| 2026-12-31 | **Jetson AGX Thor:** DeepSeek-V4.1-Flash with its experts on the SSD, and Qwen4-35B-A3B UD-Q4_K_XL at 60 tok/s (8 users 142-144 tok/s), in the speed table |
| 2026-12-31 | **Chats:** Qwen4-35B-A3B runs with its own chat template (`reasoning_effort` low and high, its tool call format); the server tool `qml__read_chat` reads the full text of an earlier chat ([memory.md](docs/manual/memory.md)); `--tool-rounds N`; dates follow the time zone of the server |
| 2026-12-30 | **Release 0.1.8:** the updates since release 0.1.7 in one version: `--draft-lookup on`, Qwen4-35B-A3B over two GPUs, Muse Glimmer 1.5 30B on a 10 GB GPU, songs continued and corrected, long conversations imported without holding up other requests ([release notes](CHANGELOG.md)) |
| 2026-12-30 | **NVIDIA A100:** tested with Qwen4-35B-A3B Q8_0 on the 40 GB PCIe card (`QML_SM=80`): one user 179-186 tok/s with `--mtp-tokens 1`, 8 users 482 tok/s; 500 of 500 facts of a 20,000-turn conversation ([devices.md](docs/manual/devices.md)) (source build) |
| 2026-12-30 | **Long conversations:** other requests are answered while a long conversation is imported or forked; of a recalled turn longer than `--rig-budget` the matching part goes in by default ([memory.md](docs/manual/memory.md) section 5.3) |
| 2026-12-30 | **Answers that repeat text of the conversation** (`--draft-lookup on`), such as a file given back with one name changed: 2.0-2.3 times as fast (H200, Qwen3-30B-A3B), with `--mtp-tokens 1` 3.8-5.1 times (B200, Qwen4-35B-A3B BF16, one user), the same answers ([install.md](docs/manual/install.md)) |
| 2026-12-29 | **Qwen4-35B-A3B:** split over two GPUs (`--gpus 2`; 2 x RTX A6000 limited to 24 GB each: 118-121 tok/s, one: 77-93) ([multi-gpu.md](docs/manual/multi-gpu.md)); multi-token prediction for the NVFP4 model (B200, one user 224 -> 289-356 tok/s); its DFlash-2 drafter |
| 2026-12-29 | **Muse Glimmer 1.5 30B on 10 GB:** the 2-bit GGUF (IQ2_XXS) with all layers on an RTX 3080, 43-44 tok/s |
| 2026-12-29 | **Songs continued and corrected:** a part of an earlier song made new, or the song made longer, in the API, a chat and the web UI ([generation.md](docs/manual/generation.md) section 8.3) |
| 2026-12-29 | **Muse Glimmer 1.5 30B:** the DFlash-2 drafter also with the model's own sampling (temperature, top-k, top-p, min-p) and character blocking, the same answers; chat, one user: H200 94 -> 148 tok/s, RTX 4090 52 -> 98 tok/s |
| 2026-12-28 | **Release 0.1.7:** songs with lyrics and a singing voice (ACE-Step 1.5): `lyrics` in the music API, the music model beside a language model that writes the lyrics, songs from a chat with a player in the web UI ([generation.md](docs/manual/generation.md) section 8); stored Muse Glimmer conversations show their answers again ([release notes](CHANGELOG.md)) |
| 2026-12-28 | **Release 0.1.6:** Mistral 5 Nano Preview 95B on one GPU (H200 185 tok/s, RTX A6000 90, RTX 4090 56-71); Qwen4-35B-A3B UD-Q2_K_XL on an RTX 3080 with 10 GB at 103-115 tok/s; faster memory (RIG) with recurrent models and PostgreSQL ([release notes](CHANGELOG.md)) |
| 2026-12-27 | **Release 0.1.5:** long conversations with conversation memory (RIG): only the new part of the KV cache is saved after a turn. 20,000 turns, H200, Qwen3-30B-A3B: median time of a question 3.33 -> 0.074 s, the same answers, far less written to the SSD ([release notes](CHANGELOG.md)) |
| 2026-12-27 | **Release 0.1.4:** `pip install qml-engine` and the set-up command `qml_setup`; nothing is compiled ([release notes](CHANGELOG.md)) |
| 2026-12-27 | **Release 0.1.3:** the updates below in one version ([release notes](CHANGELOG.md)) |
| 2026-12-26 | **Qwen4-35B-A3B on the B200:** a new expert kernel; 64 users 5,758 -> 5,891 tok/s, one user 279 -> 291 tok/s, the same answers |
| 2026-12-26 | **Muse Glimmer 1.5 30B:** the DFlash-2 drafter for up to 4 requests at once (H200, one user 60 -> 235 tok/s; RTX 4090 164 -> 187 tok/s); tool calls |
| 2026-12-26 | **Qwen4-35B-A3B UD-IQ4_XS on the RTX 4090:** the whole model in 24 GB; one user 185 tok/s, 272 tok/s with multi-token prediction |
| 2026-12-25 | **Database interface** (`--interface db`): questions from SQL, beside the HTTP API ([db-interface.md](docs/manual/db-interface.md)) |
| 2026-12-23 | **Long answers:** an answer that reaches the end of the context goes on instead of being cut ([memory.md](docs/manual/memory.md) section 4.2) |
| 2026-12-22 | **New models:** Nemotron-Labs Cascade-3 30B-A3B; multi-token prediction for Mistral 5 Flash Preview 422B (2 x B200, one user 7.85 -> 5.39 ms a token) |

All changes: [CHANGELOG.md](CHANGELOG.md)

## Measured highlights: conversations that outgrow the context window

A stock serving engine keeps a conversation only while it fits in the context window; the client resends the whole
history every turn, and the oldest turns are cut or the request is refused. QML Engine keeps each conversation on the
server: **TAWT** (turn-aligned window trim) moves the oldest whole turns to a per-session archive when the window is
full, and **RIG** (recall of archived turns) puts back, in front of the question, only the archived turns that question
needs, as they were spoken. Both are on by default and need no client change.

![When the window is full, the oldest turns move to the session archive; a question brings the turns it needs back](docs/images/memory-flow.png)

*TAWT and RIG: turns move between the context window and the archive as they were spoken, without summaries.*

| Claim | Measurement |
|---|---|
| Remembers far beyond the window | One conversation of **20,000 turns**, 500 questions about facts from anywhere in it: **500 / 500** on Qwen3-30B-A3B (B200 and H200, median 84 ms), Qwen3-32B, Gemma 4 31B, Qwen3-Coder 30B, DeepSeek-V4.1-Flash, Amazon Ergo 1.1T, and Qwen4-35B-A3B on an 8 GB laptop GPU |
| Where stock engines answer nothing | 500-turn conversation past a 32K window, 78 questions on facts already outside the window: llama.cpp, vLLM and SGLang **0 / 78** each; with archive and recall in front of the same engines **78 / 80**, **78 / 78** and **72 / 78** (Llama-3.2-3B, RTX 4090) |
| Same model, same questions | 20,000-turn conversation, 27 questions (Llama-3.3-70B FP8 on vLLM): stock **0 / 27** (130K tokens resent a turn, median 1,870 ms), window only **2 / 27**, with archive recall **27 / 27** (257 tokens recalled, median 182 ms) |
| Facts that change | 60 facts whose value changes over the conversation: the current value **60 / 60** |
| Less to send | The client sends only the new message: **259 tokens a request** against about **1,450** for vLLM and SGLang (Qwen3-VL-30B-A3B, H200, 128 users) |
| Continue, not recompute | Stored KV is restored on the next turn instead of computing the history again: Amazon Ergo 1.1T on 2 x B200, 12 users x 6 turns, later-turn median **73.7 s → 34.2 s** |
| Never another user's memory | 12 users sharing 4 slots, 6 turns each, each user's own code asked back: **24 / 24** own codes, **0** codes of another user, on every tested device |

Conditions:

| Row | Condition |
|---|---|
| 20,000 turns | The conversation is imported into one session (the last 100 turns stay in the window), questions and answers stay in the conversation, temperature 0. Engine options are the defaults (`--window` = context length, `--rig-k 3`, `--rig-budget 1024`, embedding model bge-m3) |
| 0 / 78 vs 72-78 | Same window rule for both: past 28,000 tokens the newest 16,000 are kept; stock loses the rest, the archive keeps it and recalls it. Facts planted at 25 points, asked only once they left the window, exact match. The archive and recall ran as a layer in front of each engine with the same TAWT and RIG logic (2026-09) |
| 0 / 27 vs 27 / 27 | Unmodified vLLM. Stock: the newest 4,369 messages (about 130K tokens) resent every turn; window only: the newest turns that fit, no recall; archive recall ran in front of vLLM with the same logic (2026-08) |
| 259 vs 1,450 tokens | Same model and the same conversations; the stock engines need the history in every request |
| Restore | `--slots 4 --ctx 16384`; the restore count and the times are from the engine's request trace |

What it does not solve yet: in a long robot operation log where every turn looks like the others (16 shifts of executor
reports), recall on every turn brings back look-alike reports and task completion drops to 77%. Recall that fires only
when a question needs it is the next step.

## Status

- Manuals: [`docs/manual/`](docs/manual/README.md)
- Devices: tested on NVIDIA B200, H200, A100, RTX A6000, RTX 4090, RTX 4070 Laptop, Jetson AGX Orin, Jetson AGX Thor, RTX 3080; in progress: V100, TITAN Xp (section 3)
- Security: verified on every device and store (2026-12-16) — [`docs/manual/security.md`](docs/manual/security.md)
- Web UI: the engine's own (sign-up with administrator approval, personal API keys); QMLV-STUDIO video tool: ready
- License: AGPL-3.0-only or a commercial license ([LICENSE](LICENSE), [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md))

## 1. Features

| Property | What the engine does |
|---|---|
| Identity | Every use of a session is checked against the authenticated tenant and user |
| Persistence | A conversation is stored as its token log and KV, one file per session, and continues after a restart |
| Continuity | TAWT moves the oldest turns to an archive when the context is full; RIG puts the archived turns a question needs back in front of it. On by default, no client change |
| Memory tiers | MoE experts in host RAM with a GPU cache (`--expert-host`) or in an SSD store (`--expert-store`); embedding tables read from SSD (`--ple-host file`); session KV on disk |
| Isolation | One session's KV is never used by another; the server decides which stored KV a request may reuse |
| Security | Encrypted sessions (AES-256-GCM), keys in a file or a PKCS#11 HSM, chained audit record |
| Governance | Per-tenant tool and model policies, tool-call approval, expiring API keys |

**Model formats.** Models run in the format their publishers released (BF16, FP8, the MXFP4 experts of gpt-oss,
DeepSeek-V4.1-Flash and Amazon Ergo); the engine never re-quantizes weights on its own. For small devices quantized
files run too: GGUF Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, Q3_K, IQ4_XS, IQ3_XXS, the NVFP4 experts of NVIDIA ModelOpt checkpoints,
and SubFP4 folders (2-bit E8 lattice codes) of Muse Glimmer 1.5.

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

One build per GPU generation (`QML_SM`). Hardware details and options per device:
[`docs/manual/devices.md`](docs/manual/devices.md); larger-than-GPU models: [`docs/manual/multi-gpu.md`](docs/manual/multi-gpu.md).

| Device | `QML_SM` | GPU memory | Models tested |
|---|---|---|---|
| 2 x B200 | 100 | 180 GB each | Amazon Ergo 1.1T, Mistral 5 Flash Preview 422B, Qwen4-35B-A3B, DeepSeek-V4.1-Flash, Qwen3-30B-A3B, Llama 3.1 70B |
| H200 (1 or 2) | 90 | 141 GB each | Qwen4-35B-A3B, DeepSeek-V4.1-Flash, Gemma 4 31B, Qwen3-VL-30B-A3B, gpt-oss-20b and 120b, Qwen3-30B-A3B, Qwen3.5-35B-A3B, GLM-4.7-Flash, Gemma 4 26B, Qwen3-32B, Llama-3.1-8B, Muse Glimmer 1.5 30B (BF16, INT4, SubFP4), Mistral 5 Nano Preview 95B; 2 GPUs: Amazon Ergo 1.1T, Mistral 5 Flash Preview 422B; generation models (section 4.3) |
| A100 PCIe 40 GB | 80 | 40 GB | Qwen4-35B-A3B, Qwen3.5-35B-A3B, Qwen3-30B-A3B, gpt-oss-20b, Nemotron-Labs Cascade-3 30B-A3B, GLM-4.7-Flash, Gemma 4 26B and 31B, Muse Glimmer 1.5 30B, Llama 3.1 8B, Llama 3.2 3B, Qwen3.5 0.8B (source build) |
| RTX A6000 | 86 | 48 GB | Qwen4-35B-A3B, Mistral 5 Nano Preview 95B, Muse Glimmer 1.5 30B SubFP4 and INT4; MiniMax-H3, Wan2.2 T2V-A14B |
| RTX 4090 | 89 | 24 GB | Qwen4-35B-A3B, Mistral 5 Nano Preview 95B, Muse Glimmer 1.5 30B (Meta INT4 GGUF), Nemotron-Labs Cascade-3 30B-A3B, Qwen3.5-35B-A3B, Gemma 4 E2B, GLM-4.7-Flash, gpt-oss-20b, Llama, Mistral and smaller Qwen models |
| RTX 4070 Laptop | 89 | 8 GB | Qwen4-35B-A3B, Qwen3-30B-A3B, Nemotron-Labs Cascade-3 30B-A3B |
| Jetson AGX Orin 32 GB | 87 | 32 GB shared | Qwen4-35B-A3B |
| Jetson AGX Thor | 110 | 128 GB shared | Qwen4-35B-A3B Q8_0 and UD-Q4_K_XL, Agnes 3.1 Flash, DeepSeek-V4.1-Flash, Mistral 5 Nano Preview 95B, Nemotron-Labs Cascade-3 30B-A3B, Muse Glimmer 1.5 30B SubFP4 |
| RTX 3080 | 86 | 10 GB | Qwen4-35B-A3B Q8_0, UD-Q4_K_XL and UD-Q2_K_XL, Qwen3-30B-A3B Q4_K_M, Nemotron-Labs Cascade-3 30B-A3B, Muse Glimmer 1.5 30B IQ2_XXS (16 GB host: the experts that fit neither the GPU nor the host are read from the model file) |

In progress: V100, TITAN Xp. Inputs: text, images and video into the same session.

Models larger than the GPU: the GPU keeps the recently used experts, the others wait in host RAM or on the SSD.

Speed (one user = time per generated token; concurrent = tokens per second of all requests; conditions in
[`docs/manual/devices.md`](docs/manual/devices.md) section 5):

| Device | Model | 1 user | Concurrent | vLLM, same device | Measured |
|---|---|---|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T (experts mostly in host memory) | 23.7-23.9 ms (42 tok/s) | 4, different prompts: 42-45 tok/s | | 2026-12-18 |
| 2 x B200 | Amazon Ergo 1.1T, dense matrices as Q8_0 at load (`--image-dtype q8_0`; answers differ from BF16, off by default) | 19.6-20.0 ms (50 tok/s) | 4, different prompts: 47-50 tok/s | | 2026-12-18 |
| B200 | Qwen4-35B-A3B BF16 | 291 tok/s, the time to the first token included | 32: 4,056 tok/s; 64: 5,891 tok/s | 1: 275-286 tok/s; 32: 4,013-4,340 tok/s; 64: 6,013-6,245 tok/s | 2026-12-26; vLLM 2026-12-09 |
| B200 | Qwen4-35B-A3B BF16, `--draft-lookup on --mtp-tokens 1`, answers that repeat a file or letter of the conversation | 0.76-0.91 ms (1,100-1,310 tok/s); 3.41-3.43 ms without both options; the same answers. Other answers: 1.44-2.45 ms | 4 file edits: 1,254 tok/s; 8 mixed: 1,384 tok/s | | 2026-12-29 |
| 2 x B200 | Mistral 5 Flash Preview 422B, dense matrices as Q8_0 at load (`--image-dtype q8_0`), multi-token prediction (`--mtp-tokens 1`), `--batch-invariant off` | 5.37 ms (186 tok/s) | 8: 12.30 ms a token (650 tok/s) | | 2026-12-22 |
| 2 x B200 | DeepSeek-V4.1-Flash | 5.63 ms; 3.29-3.53 ms with speculative decoding | | 5.50 ms | 2026-12-16; vLLM 2026-12-11 |
| B200 | Llama 3.1 70B Q4_K_M | 19.43 ms (51.5 tok/s) | | | 2026-12-16 |
| 2 x H200 | Mistral 5 Flash Preview 422B, `--image-dtype q8_0`, `--batch-invariant off` | 8.49 ms (118 tok/s); 5.75 ms (174 tok/s) with `--mtp-tokens 1` | 8: 15.0 ms a step (533 tok/s); 11.9 ms a token (672 tok/s) with `--mtp-tokens 1` | | 2026-12-22 |
| 2 x H200 | Amazon Ergo 1.1T | 53.4 ms (18.7 tok/s) | 4, one prompt: 25.9 tok/s | | 2026-12-17 |
| H200 | Qwen4-35B-A3B BF16, multi-token prediction | 2.64 ms (379 tok/s) | 32: 3,630 tok/s | 3,784 tok/s | 1 user 2026-12-16; 32 users 2026-12-09 |
| H200 | Qwen4-35B-A3B Q8_0, `--draft-lookup on --mtp-tokens 1`, answers that repeat a file or letter of the conversation | 1.87-2.23 ms (450-535 tok/s); 4.71-4.86 ms without both options; the same answers. Other answers: 2.84-3.44 ms | 4 file edits: 509 tok/s | | 2026-12-29 |
| H200 | DeepSeek-V4.1-Flash (GPU, host memory, SSD) | 12.74 ms; 11.1 ms with CPU expert threads | | | 2026-12-14 |
| H200 | Gemma 4 31B BF16 | 16.91 ms (59.1 tok/s) | | | 2026-12-15 |
| H200 | Muse Glimmer 1.5 30B, Meta INT4 GGUF, DFlash-2 drafter (`--draft-model`, `--mtp-tokens 15`) | 4.26 ms (235 tok/s), mean of 4 prompts, the same tokens as without the drafter (9.72 ms) | 2: 424 tok/s; 4: 418 tok/s; 8: 508 tok/s | | 2026-12-26 |
| H200 | the same with the model's own sampling (temperature 1.0) and `--block-char-china auto --block-char-other auto` | 6.8 ms (148 tok/s; by the question 104-226), chat questions; 10.6 ms (94 tok/s) without the drafter; the same answers | 2: 221 tok/s; 4: 298 tok/s; 8: 547 tok/s | | 2026-12-29 |
| H200 | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 8.58 ms (117 tok/s) | 4: 360 tok/s; 8: 683 tok/s; 16: 1,129 tok/s | | 2026-12-31 |
| H200 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 | 5.4 ms (185 tok/s) | | | 2026-12-28 |
| H200 | gpt-oss-120b MXFP4, experts in host memory (`--expert-host on`) | 7.0 ms (144 tok/s) | | | 2026-12-11 |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0, `--ple-host on` | 7.17-7.25 ms (138-139 tok/s); 5.37-5.60 ms (179-186 tok/s) with `--mtp-tokens 1`, the same answers | 8: 520-540 tok/s; 4 with `--mtp-tokens 1`: 406 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Qwen3.5-35B-A3B Q4_K_M | 5.61 ms (178 tok/s); 4.26-4.50 ms (222-235 tok/s) with `--mtp-tokens 1` | 8: 560 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Qwen3-30B-A3B Q8_0 | 5.41 ms (185 tok/s) | 8: 482 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | gpt-oss-20b MXFP4 | 3.78 ms (265 tok/s) | 4: 443 tok/s; 8: 578 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 | 4.82 ms (207 tok/s) | 8: 441 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | GLM-4.7-Flash Q8_0 | 7.80 ms (128 tok/s) | 8: 407 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Gemma 4 26B-A4B Q8_0 | 6.84 ms (146 tok/s) | 8: 413 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Gemma 4 31B Q8_0, `--prefill-batch 512` | 31.3-32.5 ms (31-32 tok/s) | 4: 95 tok/s; 8: 166 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Muse Glimmer 1.5 30B, Meta INT4 GGUF | 18.4-18.9 ms (53-54 tok/s) | 8: 233 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Llama 3.1 8B Q8_0 | 8.0-8.15 ms (123-125 tok/s) | 8: 738 tok/s | | 2026-12-30 |
| 2 x RTX A6000 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (`--gpus 2`) | 10.7 ms (93 tok/s) | | | 2026-12-28 |
| 2 x RTX A6000 | Qwen4-35B-A3B Q8_0, `--gpus 2 --ple-host on --mtp-tokens 1` | 6.0-7.6 ms (132-168 tok/s) | 8, without `--mtp-tokens`: 342 tok/s | | 2026-12-29 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 | 8.41 ms (119 tok/s) | 8: 313-316 tok/s | | 2026-12-16 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 with its DFlash-2 drafter (`--mtp-tokens 7`), code | 5.0-5.3 ms (187-200 tok/s); 8.3 ms (120 tok/s) without the drafter; the same answers | | | 2026-12-29 |
| RTX A6000 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (53 GB on 48 GB, `--expert-host lend`) | 11.1 ms (90 tok/s) | | | 2026-12-28 |
| RTX A6000 | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 13.9 ms (72 tok/s); Meta INT4 GGUF 28.0 ms | 4: 219 tok/s; 8: 372 tok/s; 16: 550 tok/s | | 2026-12-31 |
| RTX 4090 | Qwen4-35B-A3B Q8_0 (38 GB on 24 GB) | 9.00 ms (111 tok/s) | 8: 140.6 tok/s | | 2026-12-16 |
| RTX 4090 | Qwen4-35B-A3B UD-IQ4_XS, the whole model on the GPU (`--expert-host off`) | 5.4 ms (185 tok/s); 3.7 ms (272 tok/s) with `--mtp-tokens 1` | | | 2026-12-26 |
| RTX 4090 | Muse Glimmer 1.5 30B, Meta INT4 GGUF (the same text as llama.cpp, 18.24 ms) | 17.84 ms (56 tok/s) | | | 2026-12-21 |
| RTX 4090 | Muse Glimmer 1.5 30B, Meta INT4 GGUF, DFlash-2 drafter (`--draft-model`, `--mtp-tokens 15`) | 5.34 ms (187 tok/s), mean of 4 prompts; chat questions 6.1-10.2 ms (98-164 tok/s); the same tokens as without the drafter | 2: 305 tok/s; 4: 323 tok/s; 8: 316 tok/s | | 2026-12-26 |
| RTX 4090 | the same with the model's own sampling (temperature 1.0) and `--block-char-china auto --block-char-other auto` | 10.2 ms (98 tok/s; by the question 74-171), chat questions; 19.2 ms (52 tok/s) without the drafter; the same answers | 2: 176 tok/s; 4: 228 tok/s | | 2026-12-29 |
| RTX 4090 | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](docs/manual/convert.md); llama.cpp on the same file: 4.07 ms) | 3.77 ms (265 tok/s), 4 prompts | | | 2026-12-22 |
| RTX 4090 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (53 GB on 24 GB, `--expert-host lend`) | 17.7 ms English, 14.0 ms Korean (56-71 tok/s) | | | 2026-12-28 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q4_K_XL | 31 tok/s English, 38 tok/s Korean | | | 2026-12-16 |
| RTX 4070 Laptop | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](docs/manual/convert.md); most experts in host memory) | 38.4-39.4 ms English, 33.3-34.0 ms Korean (25-30 tok/s) | | | 2026-12-23 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q2_K_XL | 19.9 ms English, 17.3 ms Korean (50-58 tok/s) | | | 2026-12-28 |
| RTX 4070 Laptop | the same with the memory search (RIG) on | 22.4 ms English, 18.8 ms Korean (45-53 tok/s) | | | 2026-12-30 |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | 27.0 ms (37 tok/s) | | | 2026-12-16 |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0 | 17.7-18.1 ms (55-57 tok/s) | 8: 124.5 tok/s | | 2026-12-17 |
| Jetson AGX Thor | Qwen4-35B-A3B UD-Q4_K_XL | 16.6 ms (60 tok/s) | 8: 142-144 tok/s | | 2026-12-18 |
| Jetson AGX Thor | Agnes 3.1 Flash GGUF Q4_K_M | 18.8-19.1 ms (52-53 tok/s); 16.0-16.1 ms (62 tok/s) with `--mtp-tokens 1`, the same answer | 8: 110 tok/s | | 2027-01-01 |
| Jetson AGX Thor | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](docs/manual/convert.md)) | 14.4-14.6 ms (69 tok/s) | 8: 122-129 tok/s | | 2026-12-22 |
| Jetson AGX Thor | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 | 33.1 ms (30 tok/s) | | | 2026-12-28 |
| Jetson AGX Thor | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 51.9 ms (19 tok/s) | 4: 52 tok/s; 8: 99 tok/s; 16: 168 tok/s | | 2026-12-31 |
| Jetson AGX Thor | DeepSeek-V4.1-Flash (GPU cache of the shared memory, experts on the NVMe SSD) | 120.6 ms English, 110-112 ms Korean (8-9 tok/s); 63-64 ms and 90-91 ms (11-16 tok/s) with an experimental 3-bit expert store | | | 2026-12-23 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen4-35B-A3B UD-Q4_K_XL (experts read from the model file) | 60.8 ms English, 39.4 ms Korean (16-25 tok/s) | | | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen3-30B-A3B Q4_K_M (experts read from the model file) | 27.3 ms English, 19.7 ms Korean (37-51 tok/s) | | | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](docs/manual/convert.md); experts read from the model file) | 30.0 ms English, 26.4 ms Korean (33-38 tok/s) | | | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen4-35B-A3B UD-Q2_K_XL, `--ctx 16384` (all experts in GPU and host memory) | 9.7 ms English, 8.7 ms Korean (103-115 tok/s) | | | 2026-12-28 |
| RTX 3080 | Muse Glimmer 1.5 30B, IQ2_XXS GGUF (8.63 GB, all layers on the GPU), `--ctx 8192` | 23 ms (43-44 tok/s) | | | 2026-12-29 |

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
| ACE-Step 1.5 | Songs with lyrics and a singing voice, instrumental music | B200: a 3-minute song in 72-78 s; H200: 30 s of music in 5.1 s |

## 5. Security

![What the engine does when a session is opened by another user, a disk is stolen, stored KV is changed, the store is rolled back, a session is deleted, or the model calls a tool](media/qml-security-governance.png)

*Stored KV is user data, not a cache: each risk of keeping conversations, and what the engine does about it.*

A user reads and continues only their own sessions (others get 403). Encrypted sessions have a data key each
(AES-256-GCM) wrapped by a key in a file or a PKCS#11 HSM; every chunk has a keyed MAC, a rolled-back store is
detected, deleting a session deletes its key, and access, keys and tool calls go to a chained audit record. Details:
[`docs/manual/security.md`](docs/manual/security.md).

## 6. Roadmap

- The OpenAI Responses API, with the engine's features behind its standard fields
- FP4 computation on NVIDIA Blackwell
- Amazon Ergo 1.1T on two B200 at 20 ms/token
- Release of executables and a container image

## 7. Build and run

With pip (Linux x86-64, glibc 2.35 or newer; RTX 30 / RTX 40 series, RTX A6000, H100, H200, B200; NVIDIA driver 580 or
newer). Nothing is compiled, and the CUDA and cuDNN libraries come with it from NVIDIA's own packages:

```
python3 -m venv qml              # Ubuntu: apt install python3-venv
qml/bin/pip install qml-engine
qml/bin/qml_setup                # asks for language, screen, model, memory and tools, then starts
```

Details: [install.md](docs/manual/install.md). From source (every device, also Jetson):

```
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # finds the GPU generation of this machine
cmake --build build
hf download CompendiumLabs/bge-m3-gguf bge-m3-f16.gguf --local-dir models   # embedding model for RIG
mkdir -p store
```

CMake asks `nvidia-smi` for the GPU and builds its kernels. To build for another GPU, or on a machine without one, add
`-DQML_SM=` with `86`, `87`, `89`, `90`, `100` or `110` (section 3).

**Plain run** (conversation memory off):

```
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --window 0 --embed-model none
```

**With TAWT and RIG** (the values shown are the defaults for `--ctx 4096`):

```
build/qml_serve --model models/Qwen3-8B-Q8_0.gguf --store ./store --ctx 4096 \
                --window 4096 --tawt-keep 2048 \
                --embed-model models/bge-m3-f16.gguf --rig-k 3 --rig-budget 1024 --rig-scope chat
```

| Option | Meaning |
|---|---|
| `--window` / `--tawt-keep` | TAWT: past this many tokens the oldest turns go to the archive; this many newest tokens stay. `--window 0` = off |
| `--embed-model` | RIG: embedding model that indexes every turn; `none` = off |
| `--rig-k` / `--rig-budget` | RIG: at most this many archived turns, and tokens, put back in front of a question |
| `--rig-scope` | RIG: search the same chat (`chat`) or all chats of the user (`user`) |
| `--rig-live-fact` | RIG: a fact asked about that is still in the context goes in again, alone, in front of the question (`on`, default) |

Clients use `base_url=http://127.0.0.1:8080/v1`; a response's `qml` object shows `archived_tokens` (TAWT) and
`injected_tokens` (RIG). Step by step with requests, every option, servers with API keys, large models and the web UI:
[`docs/manual/install.md`](docs/manual/install.md).

## Contact

KPST (Korea Platform Service Technology Co., Inc.)
https://qml.kpst.co.kr
