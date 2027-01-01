<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Devices

The machines the engine is built and tested on, how to build for each, and the options that fit them. Speeds by model
are in section 5; building is in [install.md](install.md), models larger than GPU memory in
[multi-gpu.md](multi-gpu.md).

## 1. Hardware

| Device | GPUs | SMs | GPU memory | Memory bandwidth | Host link (one way) | CPU | Host memory |
|---|---|---|---|---|---|---|---|
| NVIDIA B200 | 2, NVLink (NV18, 776 GB/s measured GPU to GPU) | 148 | 180 GB | 8,000 GB/s | PCIe 5.0 x16, 63 GB/s | Intel Xeon 6960P (AVX-512) | 2.2 TB |
| NVIDIA H200 | 1; or 2, NVLink (NV18) | 132 | 141 GB each | 4,800 GB/s | PCIe 5.0 x16, 63 GB/s | Intel Xeon Platinum 8570 (AVX-512, AMX) | |
| NVIDIA RTX A6000 | 2 (one used in the tests) | 84 | 48 GB | 768 GB/s | PCIe 4.0 x16, 31.5 GB/s | AMD EPYC 9224, 24 cores (AVX-512) | |
| NVIDIA A100 PCIe 40 GB | 1 | 108 | 40 GB | 1,555 GB/s | PCIe 3.0 x16 in the test host, 15.8 GB/s | 2 x Intel Xeon Silver 4210, 20 cores (AVX-512) | 251 GB |
| NVIDIA RTX 4090 | 1 | 128 | 24 GB | 1,008 GB/s | PCIe 3.0 x16, 15.8 GB/s | Intel Core i7-5820K (AVX2) | 62 GB |
| NVIDIA RTX 4070 Laptop | 1 | 36 | 8 GB | 256 GB/s | PCIe 4.0 x8, 11.7 GB/s measured | Intel Core i9-13905H (AVX2) | 31 GB (WSL2) |
| NVIDIA Jetson AGX Thor | integrated | 20 | 128 GB shared with the CPU (122 GB seen by the system) | 273 GB/s | none (shared memory) | 14-core Arm Neoverse-V3AE (aarch64) | the same 128 GB |
| NVIDIA RTX 3080 | 1 | 68 | 10 GB | 760 GB/s | PCIe 4.0 x16, 31.5 GB/s | Intel Core i7-13700K | 16 GB |
| NVIDIA Jetson AGX Orin 32 GB | integrated | 16 | 32 GB shared with the CPU | 204.8 GB/s | none (shared memory) | 12-core Arm Cortex-A78AE (aarch64) | the same 32 GB |

Values are the vendors' specifications unless marked as measured.

## 2. Build per device

Each build compiles the GPU kernels for one GPU generation, given by `QML_SM` (see [install.md](install.md)), and makes
one device library `libqml_device_sm<QML_SM>.so` from `src/device/sm<QML_SM>/` (its own kernels or its kind's). An engine
refuses a GPU of another generation.

| Device | `QML_SM` | Device kind (library) | Notes |
|---|---|---|---|
| B200 | 100 | `sm100` (`libqml_device_sm100.so`) | tensor memory (tcgen05) and cluster kernels |
| H200 | 90 | `sm90` (`libqml_device_sm90.so`) | |
| RTX A6000, RTX 3080 | 86 | `sm89` (`libqml_device_sm86.so`) | |
| A100 PCIe 40 GB | 80 | `sm89` (`libqml_device_sm80.so`) | source build (not in the pip package); Qwen4-35B-A3B Q8_0, gpt-oss-20b, Muse Glimmer 1.5 30B, Cascade-3 30B, Qwen3.5-35B-A3B, Llama 3.1 8B, Gemma 4 26B and 31B, Qwen3-30B-A3B and GLM-4.7-Flash measured (section 5) |
| RTX 4090, RTX 4070 Laptop | 89 | `sm89` (`libqml_device_sm89.so`) | |
| Jetson AGX Thor | 110 | `sm100` (`libqml_device_sm110.so`) | `sm_110a`; aarch64 host; the cuDNN frontend of the Jetson packages has no graph API: give newer headers (1.15 used) by `-DQML_CUDNN_FE_DIR`. With cuDNN older than 9.21.1 long prompts use the engine's own attention (log: `cuDNN refused`) |
| Jetson AGX Orin | 87 | `sm89` (`libqml_device_sm87.so`) | aarch64 host: the CPU tier `armv8` (CRC-32C with CRC32 / PMULL); cuDNN frontend headers given by `-DQML_CUDNN_FE_DIR`; the sm89 GPU table (the next token chosen on the GPU) |

## 3. Models and options that fit

| Device | Models tested | Options |
|---|---|---|
| 2 x H200 | Amazon Ergo 1.1T | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096`; the host had 480 GiB for the engine, so it kept 13 layers' experts on the GPUs by itself |
| 2 x B200 | Amazon Ergo 1.1T, DeepSeek-V4.1-Flash, Qwen4-35B-A3B, Llama 3.1 70B | Ergo: `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096`; DeepSeek-V4.1: `--gpus 2` with the expert store, `--mtp-tokens 5` for speculative decoding |
| 2 x B200, 2 x H200 | Mistral 5 Flash Preview 422B (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) | `--gpus 2 --slots 8 --ctx 4096 --batch 2048 --prefill-batch 2048 --image-dtype q8_0`; on 2 x H200 `--prefill-batch 1024` (the default prefill buffers do not fit beside the 217 GiB of weights); several users: `--batch-invariant off`. one user or a few: `--mtp-tokens 1` (multi-token prediction; writes a weight image of about 240 GB at the first start). Images: `--vision` with the model folder. Contexts past 2,048 tokens use the model's sparse-attention indexer |
| H200 | Gemma 4 31B, Qwen4-35B-A3B (with next-token prediction), Qwen3-30B-A3B, DeepSeek-V4.1-Flash, Muse Glimmer 1.5 30B (BF16, Meta INT4 GGUF with its DFlash-2 drafter, or SubFP4), video / image / music generation | DeepSeek-V4.1: `--expert-store` with `--expert-store-cpu 22` |
| H200, 2 x RTX A6000, RTX A6000, RTX 4090, Jetson AGX Thor | Mistral 5 Nano Preview 95B (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, converted once ([convert.md](convert.md) section 5.1)) | H200 and Thor: all weights in memory, no option; 2 x RTX A6000: `--gpus 2`; one RTX A6000 or RTX 4090: `--expert-host lend` (48 GB of pinned host memory; with a 62 GB host about 5 GB stay free, `--expert-host hybrid` leaves about 15 GB). Without `--mtp-tokens` |
| RTX A6000 | Qwen4-35B-A3B Q8_0, all weights on the GPU; Muse Glimmer 1.5 30B SubFP4 | |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0, all weights on the GPU (37-38 GB used), n-gram tables in host memory; gpt-oss-20b MXFP4, Muse Glimmer 1.5 30B INT4, Nemotron-Labs Cascade-3 30B-A3B, Qwen3.5-35B-A3B Q4_K_M, Llama 3.1 8B Q8_0, Llama 3.2 3B F16, Qwen3.5 0.8B Q8_0, Gemma 4 26B-A4B Q8_0, Gemma 4 31B Q8_0, Qwen3-30B-A3B Q8_0, GLM-4.7-Flash Q8_0 | Gemma 4 31B: `--prefill-batch 512` for several users (with the default only 7 of 8 chats of 535 tokens fit the GPU memory, the eighth user waits for another to end). Qwen4: `--ple-host on` with `--prefill-batch 1024` (one user) or `512` (8 users). Always give `--prefill-batch`: it leaves the GPU memory that long prompts need (about 3,600 tokens, one user: the first token after 0.83 s). With the memory search (RIG) the GPU is nearly full (40,237 of 40,441 MiB): at most 2 users with all weights on the GPU, 8 users with `--expert-host on`. `--mtp-tokens 1` with the file `mtp-Qwen4-35B-A3B-Q8_0.gguf` beside the model for up to 4 users (8 users are slower with it); with RIG only for one user (40,305 MiB used) |
| RTX 4090 | Qwen4-35B-A3B Q8_0 or NVFP4 (nvidia/Qwen4-35B-A3B-NVFP4) with its experts in host memory, Muse Glimmer 1.5 30B (Meta INT4 GGUF, with or without its DFlash-2 drafter), Nemotron-Labs Cascade-3 30B-A3B GGUF, Qwen3.5-35B-A3B, smaller models | one user: `--slots 1 --expert-host on --ple-host file`; several users or a full host: `--expert-host hybrid` (one host-memory budget for the experts and the n-gram tables) |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q2_K_XL (recommended) or UD-Q4_K_XL, Nemotron-Labs Cascade-3 30B-A3B GGUF | `--expert-host lend --ple-host file --batch 256 --prefill-batch 1024` (Cascade-3 has no n-gram tables: without `--ple-host`). UD-Q2_K_XL is 1.5-1.6 times as fast as UD-Q4_K_XL and leaves about 16 GB of host memory instead of 8 GB; in our tests it was not less accurate (HumanEval 152 against 147 of 164, 30 MATH-500 level 5 questions 29 against 29) |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0 or UD-Q4_K_XL, Agnes 3.1 Flash GGUF Q4_K_M, Nemotron-Labs Cascade-3 30B-A3B GGUF, Muse Glimmer 1.5 30B SubFP4, all weights in the shared memory | no `--expert-host` needed |
| Jetson AGX Thor | DeepSeek-V4.1-Flash, its experts in an expert store on the NVMe SSD (289 GB of experts, [convert.md](convert.md) section 4) | `--expert-store STORE --engram eng.bin --slots 4 --ctx 16384 --embed-model none`; about 5,400 of its experts stay in the shared memory |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | see section 4 |
| RTX 3080 10 GB | Muse Glimmer 1.5 30B, IQ2_XXS GGUF (8.63 GB), all layers on the GPU | `--slots 1 --ctx 8192 --batch 256 --prefill-batch 256 --embed-model none`: 43-44 tok/s |
| RTX 3080 10 GB (16 GB host) | Qwen4-35B-A3B Q8_0, UD-Q4_K_XL or UD-Q2_K_XL, Qwen3-30B-A3B Q4_K_M, Nemotron-Labs Cascade-3 30B-A3B GGUF | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 1024 --expert-host hybrid` (UD-Q4_K_XL: `--prefill-batch 4096`; Cascade-3: `--prefill-batch 512`; UD-Q2_K_XL: `--ctx 16384 --prefill-batch 512`, all experts in GPU and host memory): the experts that fit neither the GPU cache nor the host budget stay in the model file and are copied in as needed; one user only (several users fill the SSD reads: 12 users on 4 slots timed out on a SATA SSD) |

The conversation memory works with the option sets above: TAWT is on by itself, RIG with the embedding model, given with
`--embed-model bge-m3-f16.gguf` or put next to the model ([install.md](install.md) section 5). The Jetson AGX Orin
32 GB has no memory left for the embedding model (section 4): TAWT stays on there, RIG needs the 64 GB model.

### Commands to start from

`MODEL` is the model file or folder, `STORE` an existing folder for the sessions. The commands work as they are, with the archive
(TAWT) on. For the memory search (RIG) add the option of the last column, `bge-m3-f16.gguf` being the path of the embedding model.
When a file of that name lies next to the model, RIG is on without the option; `--embed-model none` turns it off.

| Device | Model | Command | Memory search (RIG) on: add |
|---|---|---|---|
| B200, many users | Qwen4-35B-A3B BF16 | `QML_DEC_BF16_MMA=1 qml_serve --model MODEL --store STORE --slots 64 --ctx 4096 --batch 8192 --batch-invariant off` | `--embed-model bge-m3-f16.gguf` |
| 2 x B200, 8 users | Mistral 5 Flash Preview 422B | `qml_serve --model MODEL --store STORE --gpus 2 --slots 8 --ctx 16384 --batch 2048 --prefill-batch 2048 --image-dtype q8_0` | `--embed-model bge-m3-f16.gguf` |
| H200, many users | Qwen4-35B-A3B BF16 | `QML_DEC_BF16_MMA=1 qml_serve --model MODEL --store STORE --slots 8 --ctx 16384 --batch 8192 --ple-host on --block-char-china on --batch-invariant off` | `--embed-model bge-m3-f16.gguf` |
| H200, up to 8 users | Qwen3-30B-A3B Q4_K_M | `qml_serve --model MODEL --store STORE --slots 8 --ctx 4096` | `--embed-model bge-m3-f16.gguf` |
| RTX A6000 | Qwen4-35B-A3B Q8_0 | `qml_serve --model MODEL --store STORE --slots 1 --ctx 4608 --ple-host on` | `--embed-model bge-m3-f16.gguf` |
| A100 PCIe 40 GB, 8 users | Qwen4-35B-A3B Q8_0 | `qml_serve --model MODEL --store STORE --slots 8 --ctx 4096 --ple-host on --prefill-batch 512` | `--embed-model bge-m3-f16.gguf --expert-host on` (without `--expert-host on` requests fail for want of GPU memory) |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0 | `qml_serve --model MODEL --store STORE --slots 1 --ctx 4096 --ple-host on --prefill-batch 1024` | `--embed-model bge-m3-f16.gguf`; for 2 users with `--slots 2 --prefill-batch 512` in the command; `--mtp-tokens 1` for one user, faster |
| RTX 4090 | Qwen4-35B-A3B Q8_0 | `qml_serve --model MODEL --store STORE --slots 1 --ctx 4096 --expert-host on --ple-host file` | `--embed-model bge-m3-f16.gguf` |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q2_K_XL | `qml_serve --model MODEL --store STORE --slots 1 --ctx 4096 --batch 256 --prefill-batch 1024 --expert-host lend --ple-host file` | `--embed-model bge-m3-f16.gguf` |
| RTX 3080 (16 GB host) | Qwen4-35B-A3B Q8_0 | `qml_serve --model MODEL --store STORE --slots 1 --ctx 5120 --batch 256 --prefill-batch 1024 --expert-host hybrid` | `--embed-model bge-m3-f16.gguf` |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0 | `qml_serve --model MODEL --store STORE --slots 1 --ctx 4096` | `--embed-model bge-m3-f16.gguf` |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | `qml_serve --model MODEL --store STORE --slots 1 --ctx 4096 --batch 256 --prefill-batch 512 --expert-host on --ple-host file` | not with 32 GB: no memory left for the embedding model (section 4) |

`--batch-invariant` is `on` when it is not given: a request's results depend as little as possible on the requests
beside it ([install.md](install.md), `--batch-invariant`). On a GPU that holds the whole model `--batch-invariant off` is faster,
most with many users (Qwen4-35B-A3B, 32 users: B200 3,144 -> 3,886 tokens/s, H200 2,473 -> 3,032); with the experts in host memory
(RTX 4090) keep `on`. The speeds of section 5 were measured with the options listed there, not with this table's.

## 4. Jetson AGX Orin 32 GB: memory limits

The GPU and the CPU share 32 GB. Qwen4-35B-A3B UD-Q4_K_XL needs about 27.3 GB whatever the expert mode (experts 21.9 GB,
GPU weights 2.3 GB, prefill buffers about 3 GB) while about 26.8 GB is available after start, so the margin is about
1 GB. A 16K context with an embedding model loaded beside it stalled the device (no out-of-memory kill: the kernel kept
reclaiming memory).

Safe range on the 32 GB model: `--expert-host on --ple-host file`, `--ctx` 4096 to 8192, `--prefill-batch 512`, no
`--embed-model`, no `--expert-host hybrid`. Longer contexts need the 64 GB model.

Speed in the safe range (2026-12-16, `--slots 1 --ctx 4096 --batch 256 --prefill-batch 512 --expert-host on --ple-host file`,
one user, 256-token answers):

| | 1 user |
|---|---|
| decode, temperature 0 | 27.0 ms/token (37 tok/s) |
| decode, the model's sampling (temperature 1.0, top_p 0.95, top_k 20) | 27.5 ms/token (36 tok/s) |
| 3,643-token prompt, first token | 6.2 s (4.6 s with `--prefill-batch 1024`) |

The NVMe disk of the test device sometimes loses a completion until its 30 s timeout (`nvme ... I/O tag ... timeout,
completion polled` in the kernel log); with `--ple-host file` an answer that meets one takes those 30 s longer.

## 5. Speeds and how they were measured

One user = time per generated token; concurrent = tokens per second of all requests.

| Device | Model | 1 user | Concurrent | vLLM, same device | Measured |
|---|---|---|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T (experts mostly in host memory) | 23.7-23.9 ms (42 tok/s) | 4, different prompts: 42-45 tok/s | | 2026-12-18 |
| 2 x B200 | Amazon Ergo 1.1T, dense matrices as Q8_0 at load (`--image-dtype q8_0`; answers differ from BF16, off by default) | 19.6-20.0 ms (50 tok/s) | 4, different prompts: 47-50 tok/s | | 2026-12-18 |
| B200 | Qwen4-35B-A3B BF16 | 291 tok/s, the time to the first token included | 32: 4,056 tok/s; 64: 5,891 tok/s | 1: 275-286 tok/s; 32: 4,013-4,340 tok/s; 64: 6,013-6,245 tok/s | 2026-12-26; vLLM 2026-12-09 |
| B200 | Qwen4-35B-A3B BF16, `--draft-lookup on --mtp-tokens 1`, answers that repeat a file or letter of the conversation (temperature 0.7, thinking off) | 0.76-0.91 ms (1,100-1,310 tok/s); 3.41-3.43 ms without both options, 2.08-2.18 ms with `--mtp-tokens 1`; the same answers. Other answers: 1.44-2.45 ms, 2.15-2.45 ms with `--mtp-tokens 1` | 2 file edits: 1,126 tok/s (345 without, 542 with `--mtp-tokens 1`); 4: 1,254 tok/s (570, 880); 8 mixed: 1,384 tok/s (915, 1,337) | | 2026-12-29 |
| 2 x B200 | Mistral 5 Flash Preview 422B, dense matrices as Q8_0 at load (`--image-dtype q8_0`), multi-token prediction (`--mtp-tokens 1`), `--batch-invariant off` | 5.37 ms (186 tok/s) | 8: 12.30 ms a token (650 tok/s) | | 2026-12-22 |
| 2 x B200 | DeepSeek-V4.1-Flash | 5.63 ms; 3.29-3.53 ms with speculative decoding | | 5.50 ms | 2026-12-16; vLLM 2026-12-11 |
| B200 | Llama 3.1 70B Q4_K_M | 19.43 ms (51.5 tok/s) | | | 2026-12-16 |
| 2 x H200 | Mistral 5 Flash Preview 422B, `--image-dtype q8_0`, `--batch-invariant off` | 8.49 ms (118 tok/s); 5.75 ms (174 tok/s) with `--mtp-tokens 1` | 8: 15.0 ms a step (533 tok/s); 11.9 ms a token (672 tok/s) with `--mtp-tokens 1` | | 2026-12-22 |
| 2 x H200 | Amazon Ergo 1.1T | 53.4 ms (18.7 tok/s) | 4, one prompt: 25.9 tok/s | | 2026-12-17 |
| H200 | Qwen4-35B-A3B BF16, multi-token prediction | 2.64 ms (379 tok/s) | 32: 3,630 tok/s | 3,784 tok/s | 1 user 2026-12-16; 32 users 2026-12-09 |
| H200 | DeepSeek-V4.1-Flash (GPU, host memory, SSD) | 12.74 ms; 11.1 ms with CPU expert threads | | | 2026-12-14 |
| H200 | Gemma 4 31B BF16 | 16.91 ms (59.1 tok/s) | | | 2026-12-15 |
| H200 | Qwen3-30B-A3B Q4_K_M, `--draft-lookup on`, answers that repeat a file or letter of the conversation (temperature 0.7, thinking off) | 1.49-1.74 ms (575-670 tok/s); 3.38-3.53 ms without the option; the same answers. Chat, summary, translation: 3.34-3.43 ms, 3.35-3.37 ms without | 2 file edits: 633 tok/s (353 without); 4: 640 tok/s (507 without) | | 2026-12-29 |
| H200 | Qwen4-35B-A3B Q8_0, `--draft-lookup on`, answers that repeat a file or letter of the conversation (temperature 0.7, thinking off) | 1.94-2.43 ms (410-515 tok/s); 4.71-4.86 ms without the option, 2.81-3.04 ms with `--mtp-tokens 1`; the same answers. Other answers: 3.98-4.74 ms, 2.81-3.44 ms with `--mtp-tokens 1` | 2 file edits: 455 tok/s (255 without, 383 with `--mtp-tokens 1`); 4: 499 tok/s (411, 491) | | 2026-12-29 |
| H200 | the same with `--draft-lookup on --mtp-tokens 1` | 1.87-2.23 ms (450-535 tok/s); the same answers. Other answers: 2.84-3.44 ms | 2 file edits: 468 tok/s; 4: 509 tok/s; 8 mixed: 527 tok/s (568 without both) | | 2026-12-29 |
| H200 | Muse Glimmer 1.5 30B, Meta INT4 GGUF, DFlash-2 drafter (`--draft-model`, `--mtp-tokens 15`) | 4.26 ms (235 tok/s), mean of 4 prompts, the same tokens as without the drafter (9.72 ms) | 2: 424 tok/s; 4: 418 tok/s; 8: 508 tok/s | | 2026-12-26 |
| H200 | the same with the model's own sampling (temperature 1.0) and `--block-char-china auto --block-char-other auto` | 6.8 ms (148 tok/s; by the question 104-226), chat questions; 10.6 ms (94 tok/s) without the drafter; the same answers | 2: 221 tok/s; 4: 298 tok/s; 8: 547 tok/s | | 2026-12-29 |
| H200 | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 8.58 ms (117 tok/s) | 4: 360 tok/s; 8: 683 tok/s; 16: 1,129 tok/s | | 2026-12-31 |
| H200 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 | 5.4 ms (185 tok/s) | | | 2026-12-28 |
| H200 | gpt-oss-120b MXFP4, experts in host memory (`--expert-host on`) | 7.0 ms (144 tok/s) | | | 2026-12-11 |
| 2 x RTX A6000 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (`--gpus 2`) | 10.7 ms (93 tok/s) | | | 2026-12-28 |
| 2 x RTX A6000 | Qwen4-35B-A3B Q8_0, `--gpus 2 --ple-host on` | 8.3 ms (120 tok/s); 6.0-7.6 ms (132-168 tok/s) with `--mtp-tokens 1` | 8: 342 tok/s | | 2026-12-29 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 | 8.41 ms (119 tok/s) | 8: 313-316 tok/s | | 2026-12-16 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 with its DFlash-2 drafter (`--mtp-tokens 7`), code | 5.0-5.3 ms (187-200 tok/s); 8.3 ms (120 tok/s) without the drafter; the same answers | | | 2026-12-29 |
| RTX A6000 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (53 GB on 48 GB, `--expert-host lend`) | 11.1 ms (90 tok/s) | | | 2026-12-28 |
| RTX A6000 | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 13.9 ms (72 tok/s); Meta INT4 GGUF 28.0 ms | 4: 219 tok/s; 8: 372 tok/s; 16: 550 tok/s | | 2026-12-31 |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0 | 7.48 ms (134 tok/s) | 8: 420 tok/s | | 2026-12-29 |
| A100 PCIe 40 GB | the same with the memory search (RIG) on | 7.42 ms (135 tok/s) | 2: 203 tok/s; 8 (`--expert-host on`): 385 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0 with the kernel changes of 2026-12-30 | 7.17 ms (139 tok/s); 5.37-5.60 ms (179-186 tok/s) with `--mtp-tokens 1`, RIG on or off; the same answers | 2: 226 tok/s, 4: 346, 8: 482; with `--mtp-tokens 1` 2: 271, 4: 374, 8: 431; RIG on, 8 (`--expert-host on`): 430 | | 2026-12-30 |
| A100 PCIe 40 GB | gpt-oss-20b MXFP4 | 3.78 ms (265 tok/s) | 2: 336 tok/s; 4: 443-470; 8: 578 | | 2026-12-30 |
| A100 PCIe 40 GB | Muse Glimmer 1.5 30B, Meta INT4 GGUF | 18.4-18.9 ms (53-54 tok/s) | 8: 233 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | the same with its DFlash-2 drafter (`--mtp-tokens 7`) | English 14.2 ms (70 tok/s), Korean 21.7 ms (46 tok/s: slower than without it); the same tokens | | | 2026-12-30 |
| A100 PCIe 40 GB | Nemotron-Labs Cascade-3 30B-A3B Q4_0 / Q8_0 | 4.82 ms (207 tok/s) | 8: 441 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Qwen3.5-35B-A3B Q4_K_M | 5.61 ms (178 tok/s); 4.26-4.50 ms (222-235 tok/s) with `--mtp-tokens 1` | 8: 560 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Llama 3.1 8B Q8_0 | 8.0-8.15 ms (123-125 tok/s) | 8: 453 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Llama 3.2 3B F16 / Qwen3.5 0.8B Q8_0 | 6.04 ms (166 tok/s) / 1.85 ms (541 tok/s) | 8: 545 / 2,330 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Gemma 4 26B-A4B Q8_0 | 6.84 ms (146 tok/s) | 8: 413 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Qwen3-30B-A3B Q8_0 | 5.41-5.44 ms (184-185 tok/s) | 8: 482-488 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | GLM-4.7-Flash Q8_0 | 7.80 ms (128 tok/s) | 8: 407-413 tok/s | | 2026-12-30 |
| A100 PCIe 40 GB | Gemma 4 31B Q8_0 | 31.3-32.5 ms (31-32 tok/s) | 4: 95 tok/s; 8: 166 tok/s, with `--prefill-batch 512` | | 2026-12-30 |
| A100 PCIe 40 GB | with the several-row kernel for Q8_0 weights (3 users or more): Qwen4-35B-A3B / Llama 3.1 8B / Qwen3.5 0.8B; the same answers | | 8: 520-541 / 738 / 2,970-2,990 tok/s (before: 484 / 448 / 2,330); Qwen4, 4 users: 373 tok/s, with `--mtp-tokens 1` 4: 406, 8: 514 | | 2026-12-30 |
| RTX 4090 | Qwen4-35B-A3B Q8_0 (38 GB on 24 GB) | 9.00 ms (111 tok/s) | 8: 140.6 tok/s | | 2026-12-16 |
| RTX 4090 | Qwen4-35B-A3B UD-IQ4_XS, the whole model on the GPU (`--expert-host off`) | 5.4 ms (185 tok/s); 3.7 ms (272 tok/s) with `--mtp-tokens 1` | | | 2026-12-26 |
| RTX 4090 | Muse Glimmer 1.5 30B, Meta INT4 GGUF (the same text as llama.cpp, 18.24 ms) | 17.84 ms (56 tok/s) | | | 2026-12-21 |
| RTX 4090 | Muse Glimmer 1.5 30B, Meta INT4 GGUF, DFlash-2 drafter (`--draft-model`, `--mtp-tokens 15`) | 5.34 ms (187 tok/s), mean of 4 prompts; chat questions 6.1-10.2 ms (98-164 tok/s); the same tokens as without the drafter | 2: 305 tok/s; 4: 323 tok/s; 8: 316 tok/s | | 2026-12-26 |
| RTX 4090 | the same with the model's own sampling (temperature 1.0) and `--block-char-china auto --block-char-other auto` | 10.2 ms (98 tok/s; by the question 74-171), chat questions; 19.2 ms (52 tok/s) without the drafter; the same answers | 2: 176 tok/s; 4: 228 tok/s | | 2026-12-29 |
| RTX 4090 | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](convert.md); llama.cpp on the same file: 4.07 ms) | 3.77 ms (265 tok/s), 4 prompts | | | 2026-12-22 |
| RTX 4090 | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 (53 GB on 24 GB, `--expert-host lend`) | 17.7 ms English, 14.0 ms Korean (56-71 tok/s) | | | 2026-12-28 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q4_K_XL | 31 tok/s English, 38 tok/s Korean | | | 2026-12-16 |
| RTX 4070 Laptop | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](convert.md); most experts in host memory) | 38.4-39.4 ms English, 33.3-34.0 ms Korean (25-30 tok/s) | | | 2026-12-23 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q2_K_XL | 19.9 ms English, 17.3 ms Korean (50-58 tok/s) | | | 2026-12-28 |
| RTX 4070 Laptop | the same with the memory search (RIG) on | 22.4 ms English, 18.8 ms Korean (45-53 tok/s) | | | 2026-12-30 |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | 27.0 ms (37 tok/s) | | | 2026-12-16 |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0 | 17.7-18.1 ms (55-57 tok/s) | 8: 124.5 tok/s | | 2026-12-17 |
| Jetson AGX Thor | Qwen4-35B-A3B UD-Q4_K_XL | 16.6 ms (60 tok/s) | 8: 142-144 tok/s | | 2026-12-18 |
| Jetson AGX Thor | Agnes 3.1 Flash GGUF Q4_K_M | 18.8-19.1 ms (52-53 tok/s); 16.0-16.1 ms (62 tok/s) with `--mtp-tokens 1`, the same answer | 8: 110 tok/s | | 2027-01-01 |
| Jetson AGX Thor | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](convert.md)) | 14.4-14.6 ms (69 tok/s) | 8: 122-129 tok/s | | 2026-12-22 |
| Jetson AGX Thor | Mistral 5 Nano Preview 95B, dense matrices as Q8_0 | 33.1 ms (30 tok/s) | | | 2026-12-28 |
| Jetson AGX Thor | Muse Glimmer 1.5 30B SubFP4 (2-bit E8 codes, HF folder) | 51.9 ms (19 tok/s) | 4: 52 tok/s; 8: 99 tok/s; 16: 168 tok/s | | 2026-12-31 |
| Jetson AGX Thor | DeepSeek-V4.1-Flash (GPU cache of the shared memory, experts on the NVMe SSD) | 120.6 ms English, 110-112 ms Korean (8-9 tok/s); 63-64 ms and 90-91 ms (11-16 tok/s) with an experimental 3-bit expert store | | | 2026-12-23 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen4-35B-A3B UD-Q4_K_XL (experts read from the model file) | 60.8 ms English, 39.4 ms Korean (16-25 tok/s) | | | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen3-30B-A3B Q4_K_M (experts read from the model file) | 27.3 ms English, 19.7 ms Korean (37-51 tok/s) | | | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Nemotron-Labs Cascade-3 30B-A3B, GGUF Q4_0 ([26 tensors converted](convert.md); experts read from the model file) | 30.0 ms English, 26.4 ms Korean (33-38 tok/s) | | | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen4-35B-A3B UD-Q2_K_XL, `--ctx 16384` (all experts in GPU and host memory) | 9.7 ms English, 8.7 ms Korean (103-115 tok/s) | | | 2026-12-28 |
| RTX 3080 | Muse Glimmer 1.5 30B, IQ2_XXS GGUF (8.63 GB, all layers on the GPU) | 23 ms (43-44 tok/s) | | | 2026-12-29 |

### How they were measured

One user: one request with a fixed prompt and a fixed answer length, the decode time divided by the generated tokens
after the first (the engine's own `qml.decode_ms`). Concurrent: that many requests at once, all generated tokens divided
by the time until the last one ends. Temperature 0 unless named; the engine runs alone on the GPU; no profiler.

| Device | Model | Engine options and environment | Requests | Checked |
|---|---|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096 --slots 4 --ctx 4096 --batch-invariant off` | 1 user; 4 users with 4 different prompts; 256-token answers | 2026-12-18 |
| 2 x B200 | Amazon Ergo 1.1T, dense Q8_0 | the options above with `--image-dtype q8_0` (dense matrices as Q8_0 at load; answers differ from BF16: on 6 prompts the top token matched at 167 of 173 positions before the first difference) | 1 user (median of 3 runs), 4 users with 4 different prompts; 256-token answers | 2026-12-18 |
| 2 x H200 | Amazon Ergo 1.1T | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096 --slots 4 --ctx 4096 --batch-invariant off`; host memory limit 480 GiB; built without the cuDNN frontend | streamed completions, temperature 0, 256-token answers to a 465-token prompt; 1 user: the median time between tokens; 4 users: the same prompt with only a request number different (not 4 different prompts) | 2026-12-17 |
| B200 | Qwen4-35B-A3B BF16 | `--slots 64 --ctx 4096 --batch 8192 --embed-model none --date-line off`, no environment variables | 1, 32 and 64 users, 256-token answers, all generated tokens divided by the time from the send to the last token; vLLM with the same client | 2026-12-26; vLLM 2026-12-09 |
| B200 | Qwen4-35B-A3B BF16 with `--draft-lookup on --mtp-tokens 1` | `--slots 8 --ctx 8192 --embed-model none --date-line off`, no environment variables | 1 user, 10 tasks (file edits, corrections, questions, summary, translation, chat) at fixed seeds; 2, 4 and 8 of them at once; two runs of each setting | 2026-12-29 |
| 2 x B200 | Mistral 5 Flash Preview 422B | `--gpus 2 --slots 8 --ctx 4096 --batch 2048 --prefill-batch 2048 --image-dtype q8_0 --mtp-tokens 1 --batch-invariant off` | 1 user and 8 users, greedy, 256-token answers, mean time per token; a 7-turn chat 7 / 7 and two users on one slot 2 / 2 | 2026-12-22 |
| 2 x H200 | Mistral 5 Flash Preview 422B | `--gpus 2 --image-dtype q8_0 --batch-invariant off --slots 8 --batch 1024 --prefill-batch 1024 --ctx 32768`; `--mtp-tokens 1` for the second values | 1 user and 8 users, greedy; 256-token answers | 2026-12-22 |
| 2 x B200 | DeepSeek-V4.1-Flash | `--expert-store … --engram … --gpus 2 --slots 8 --ctx 32768`; speculative decoding `--mtp-tokens 5` | 1 user, English and Korean prompts | 2026-12-16 |
| B200 | Llama 3.1 70B Q4_K_M | `--slots 4 --ctx 8192 --batch-invariant off --embed-model none` | 1 user | 2026-12-16 |
| H200 | Qwen4-35B-A3B BF16 | `QML_DEC_BF16_MMA=1`; `--slots 12 --ctx 65536 --batch 8192 --batch-invariant off --ple-host on --block-char-china on --mtp-tokens 1` | 1 user (2026-12-16); 8 and 32 users (2026-12-09) | 2026-12-16 |
| H200 | DeepSeek-V4.1-Flash | `--expert-store … --engram … --slots 8 --ctx 32768`; `--expert-store-cpu 22` for the second value | 1 user | 2026-12-14 |
| H200 | Gemma 4 31B BF16 | `QML_DEC_BF16_MMA=1`; `--slots 12 --ctx 65536 --batch-invariant off --prefill-batch 1280` | 1 user | 2026-12-15 |
| H200 | Muse Glimmer 1.5 30B, Meta `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `QML_DEC_GPU_SAMPLE=1`; `--slots 1 --ctx 4096 --embed-model none --batch-invariant on --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mtp-tokens 15`; concurrent: `--slots 8` | 1 user, temperature 0, 4 prompts (English and Korean, raw and chat) x 256 tokens; 2, 4 and 8 users with the 4 prompts in turn (8: the drafter is not used) | 2026-12-26 |
| H200 | Muse Glimmer 1.5 30B INT4 with its drafter, own sampling | `--slots 8 --ctx 65536 --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mtp-tokens 15 --block-char-china auto --block-char-other auto`, embedding model on | 1 user, 12 questions (Korean and English) x 500 tokens at fixed seeds, whole-request time; 2, 4 and 8 of them at once (8: the drafter is not used) | 2026-12-29 |
| H200 | Muse Glimmer 1.5 30B SubFP4, `ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4` | `QML_DEC_GPU_SAMPLE=1`; `--slots 16 --ctx 8192 --embed-model none --date-line off` | 1 user: 8 questions (English and Korean), up to 256-token answers, temperature 0, `reasoning_effort` low; 4, 8 and 16 different questions at once, the sum while answers are written (with the prompts 16 users 757 tok/s); the same answers alone and together; 64 questions beside the RTX A6000: GSM8K 40 of 40 (40), MMLU-Pro 18 of 24 (17); 19.7 GB of GPU memory at the start | 2026-12-31 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 | `--ple-host on --slots 8 --ctx 16384` | 1 user (400-token answer), 8 users | 2026-12-16 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 with its DFlash-2 drafter | `--slots 4 --ctx 16384 --ple-host on --draft-model Qwen4-35B-A3B-DFlash2-Q8_0.gguf --mtp-tokens 7` | 1 user, a code question, the mean of 3 runs; English text 136-138 tok/s, Korean 109-111 (without the drafter 121): for those `--mtp-tokens 1` alone is faster (156 / 133) | 2026-12-29 |
| RTX A6000 | Muse Glimmer 1.5 30B SubFP4, `ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4` | `QML_DEC_GPU_SAMPLE=1`; `--slots 16 --ctx 8192 --embed-model none --date-line off` | the same questions; with the prompts 8 users 273 tok/s, 16 users 388 tok/s; first token 0.87-1.06 s (INT4 GGUF 0.44-0.63 s); 4 of 8 answers the same alone and together (INT4 GGUF 2 of 8); 614 questions, SubFP4 / INT4 GGUF: HumanEval 157 / 160 of 164, GSM8K 144 / 144 of 150, MATH-500 with integer answers 97 / 100 of 100, MMLU-Pro 158 / 174 of 200 (the checkpoint's card, other questions and scoring: HumanEval+ 91.5 %, GSM8K 98.0 %, MATH-500 87.0 %, MMLU-Pro 75.0 %) | 2026-12-31 |
| 2 x RTX A6000 | Qwen4-35B-A3B Q8_0 | `--gpus 2 --slots 8 --ctx 16384 --ple-host on --embed-model none` | 1 and 8 users, temperature 0, 256-token answers | 2026-12-29 |
| H200, 2 x RTX A6000, RTX A6000, RTX 4090, Jetson AGX Thor | Mistral 5 Nano Preview 95B, `qml_convert --dtype q8_0` | `--slots 1 --ctx 16384 --embed-model none --date-line off` (H200 `--slots 2`), with `--gpus 2` on two RTX A6000 and `--expert-host lend` on one RTX A6000 or RTX 4090 | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen4-35B-A3B UD-Q2_K_XL | `--slots 1 --ctx 16384 --batch 256 --prefill-batch 512 --expert-host hybrid --embed-model none --date-line off`; about 14.7 GB of host memory free at the start | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs | 2026-12-28 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q2_K_XL | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 1024 --expert-host lend --ple-host file --embed-model none --date-line off` | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs | 2026-12-28 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q2_K_XL, RIG on | the line above with `--embed-model bge-m3-f16.gguf`, the date line on | as the line above | 2026-12-30 |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0 | `--ctx 4096 --ple-host on --embed-model none`; 1 user `--slots 1 --prefill-batch 1024`, 8 users `--slots 8 --prefill-batch 512`; no environment variables | 1 user, 400-token answers in Korean and English; 8 users, 256-token answers, the time to the first token included; temperature 0, thinking off | 2026-12-29 |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0, RIG on | `--ctx 4096 --ple-host on --embed-model bge-m3-f16.gguf`; 1 user `--slots 1 --prefill-batch 1024`, 2 users `--slots 2 --prefill-batch 512`, 8 users `--slots 8 --prefill-batch 512 --expert-host on`; no environment variables | 1 user, 400-token answers in Korean and English; 2 and 8 users, 256-token answers, one round, the time to the first token included; temperature 0, thinking off. Memory: a chat of 20,000 imported turns, 500 questions about its facts: 500 right, median 0.21 s for a whole short answer | 2026-12-30 |
| A100 PCIe 40 GB | Qwen4-35B-A3B Q8_0 with the kernel changes of 2026-12-30 | `--ctx 4096 --ple-host on --embed-model none --date-line off`; 1 user `--slots 1 --prefill-batch 1024`, 2, 4 and 8 users `--slots N --prefill-batch 512`, with and without `--mtp-tokens 1`; no environment variables. RIG on: as the line above | 1 user, 400-token answers in Korean and English; 2, 4 and 8 users, 256-token answers, 3 rounds after a first one, the time to the first token included (8 users before the changes, measured the same way: 443 tok/s); temperature 0, thinking off. RIG on, 8 users: one round | 2026-12-30 |
| A100 PCIe 40 GB | gpt-oss-20b, Muse Glimmer 1.5 30B, Cascade-3 30B, Qwen3.5-35B-A3B, Llama 3.1 8B, Llama 3.2 3B, Qwen3.5 0.8B | `--ctx 4096 --embed-model none --date-line off` (gpt-oss and Llama 3.1 8B `--ctx 8192`); 1 user `--slots 1` (gpt-oss `--slots 8`), 8 users `--slots 8`; drafter: `--draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mtp-tokens 7 --batch-invariant on`; no environment variables | 1 user, 256-token answers in Korean and English, three times each; several users: different questions at once, 256-token answers, the time to the first token included, two rounds after a first one; temperature 0, thinking off. The 250 W power limit lowers the clock in long runs (Muse 18.4 ms cold, 18.9 ms warm) | 2026-12-30 |
| A100 PCIe 40 GB | Gemma 4 26B-A4B, Qwen3-30B-A3B, GLM-4.7-Flash, Gemma 4 31B, and the several-row kernel for Q8_0 weights | `--ctx 4096 --embed-model none --date-line off`, `--slots 1`, `4` or `8`; Gemma 4 31B with `--prefill-batch 512`; Qwen4 `--ple-host on --prefill-batch 512`; no environment variables | as the line above; the date line off | 2026-12-30 |
| RTX 4090 | Qwen4-35B-A3B Q8_0 | `--slots 1 --ctx 4096 --expert-host on --ple-host file` | 1 user, 400-token answer, thinking off | 2026-12-16 |
| RTX 4090 | Qwen4-35B-A3B UD-IQ4_XS | `--slots 1 --ctx 133120 --expert-host off --prefill-batch 1024 --ple-host file --embed-model none --date-line off`; the second value with `--mtp-tokens 1` | 1 user, the mean over conversation, structured, prose and chat requests | 2026-12-26 |
| RTX 4090 | Muse Glimmer 1.5 30B, Meta `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `QML_DEC_GPU_SAMPLE=1`; `--slots 1 --ctx 4096 --embed-model none --batch-invariant off`; drafter row: `--batch-invariant on --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mtp-tokens 15` | 1 user, temperature 0, 4 prompts (English and Korean, raw and chat) x 256 tokens; llama.cpp 6a72ead `-ngl 99 -c 4096 -np 1` on the same prompts: the same text, 18.24 ms. Drafter row, concurrent: `--slots 8`, the 4 prompts in turn, 256-token answers; the drafter works with up to 4 requests at once | 2026-12-21; drafter row 2026-12-26 |
| RTX 4090 | Muse Glimmer 1.5 30B INT4 with its drafter, own sampling | `--slots 4 --ctx 4096 --embed-model none --date-line off --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mtp-tokens 15 --block-char-china auto --block-char-other auto` | 1 user, 12 questions (Korean and English) x 500 tokens at fixed seeds, whole-request time; 2 and 4 of them at once | 2026-12-29 |
| RTX 4090 | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 4096 --embed-model none`, all weights on the GPU | 1 user, temperature 0, 4 prompts x 256 tokens; llama.cpp 6a72ead `-ngl 99 -c 4096 -np 1` on the same file and prompts: 4.07 ms | 2026-12-22 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q4_K_XL | `--slots 1 --ctx 4096 --expert-host lend --ple-host file --batch 256 --prefill-batch 1024` | 1 user, 256-token answers in English and Korean | 2026-12-16 |
| RTX 4070 Laptop | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 1024 --expert-host lend --embed-model none --date-line off`, no environment variables | 1 user, answers in English and Korean, two measurements; first token 1.7-1.8 s (127-token prompt), 1.8 s (647 tokens) and 5.5 s (2,662 tokens) | 2026-12-23 |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | section 4 | 1 user, 256-token answers | 2026-12-16 |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0 | RIG off (`--embed-model none`); 8 users: `--slots 8 --ctx 4096`; all weights in the shared memory | 1 user, 400-token answers (the range of runs at different times); 8 users, 256-token answers | 2026-12-17 |
| Jetson AGX Thor | Qwen4-35B-A3B UD-Q4_K_XL | `--slots 1 --ctx 8192 --embed-model none --date-line off`, 8 users `--slots 8`; all weights in the shared memory | 1 and 8 users | 2026-12-18 |
| Jetson AGX Thor | Agnes 3.1 Flash GGUF Q4_K_M (`Preyazz/Agnes-3.1-Flash-GGUF`) | `--slots 1 --ctx 4096 --embed-model none --date-line off`, 8 users `--slots 8`, no environment variables; images: `--vision mmproj-Agnes-3.1-Flash-F16.gguf`; all weights in the shared memory | 1 user, 400-token answer, temperature 0; 8 users at once; first token of a 3,913-token prompt 2.2-2.5 s; answers in Korean can hold single Chinese words: `--block-char-china auto` keeps them out | 2027-01-01 |
| Jetson AGX Thor | DeepSeek-V4.1-Flash | `--expert-store STORE --engram eng.bin --slots 4 --ctx 16384 --embed-model none --date-line off`, no environment variables | 1 user, 256-token answers in English and Korean; first token of a 4,968-token prompt 61 s, with the 3-bit store 49 s; 24 of 24 check questions right with both stores | 2026-12-23 |
| Jetson AGX Thor | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 4096 --embed-model none --date-line off`, no environment variables; 8 users: `--slots 8 --ctx 4096`; all weights in the shared memory | 1 user, 256-token chat answers in English and Korean (thinking on), temperature 0, three measurements; first token 0.18 s (27-token prompt) and 0.22 s (34 tokens); 8 users at once, 256-token answers, two runs | 2026-12-22 |
| Jetson AGX Thor | Muse Glimmer 1.5 30B SubFP4, `ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4` | `QML_DEC_GPU_SAMPLE=1`; `--slots 16 --ctx 8192 --embed-model none --date-line off` | the same questions; 16 users with the prompts 128 tok/s; the same answers alone and together; the 64 questions: GSM8K 40 of 40, MMLU-Pro 17 of 24, every verdict as on the RTX A6000; 19.2 GB used at the start | 2026-12-31 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen4-35B-A3B UD-Q4_K_XL | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 4096 --expert-host hybrid --embed-model none --date-line off`, no environment variables | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs; first token of a 3,621-token prompt 16.2 s | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen3-30B-A3B Q4_K_M | `--slots 1 --ctx 8192 --batch 256 --prefill-batch 1024 --expert-host hybrid --embed-model none --date-line off`, no environment variables (`--ctx 8192`: the long prompt is 5,425 tokens with this tokenizer) | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs; first token of the 5,425-token prompt 26.7 s | 2026-12-28 |
| RTX 3080 (16 GB host, SATA SSD) | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 8192 --batch 256 --prefill-batch 512 --expert-host hybrid --embed-model none --date-line off`, no environment variables | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs; first token of a 4,228-token prompt 32.0 s | 2026-12-28 |

With the model's own sampling (temperature 1.0 and its top_p / top_k) one user decodes 0.2-0.3 ms a token slower on
the GPUs above (the token is chosen on the GPU). Models whose defaults give no top_k (Amazon Ergo: top_p 0.99, top_k 0)
take the top-p bound over the ids near the largest logits; Amazon Ergo on two B200 samples about 2-3 ms a token slower
than at temperature 0 (seeded, 2026-12-17).
Concurrent numbers with sampling depend on the answers: answers that end early leave fewer requests running.

