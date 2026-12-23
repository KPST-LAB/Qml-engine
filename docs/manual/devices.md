<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Devices

The machines the engine is built and tested on, how to build for each, and the options that fit them. Speeds by model
are in the README (section 3); building is in [install.md](install.md), models larger than GPU memory in
[multi-gpu.md](multi-gpu.md).

## 1. Hardware

| Device | GPUs | SMs | GPU memory | Memory bandwidth | Host link (one way) | CPU | Host memory |
|---|---|---|---|---|---|---|---|
| NVIDIA B200 | 2, NVLink (NV18, 776 GB/s measured GPU to GPU) | 148 | 180 GB | 8,000 GB/s | PCIe 5.0 x16, 63 GB/s | Intel Xeon 6960P (AVX-512) | 2.2 TB |
| NVIDIA H200 | 1; or 2, NVLink (NV18) | 132 | 141 GB each | 4,800 GB/s | PCIe 5.0 x16, 63 GB/s | Intel Xeon Platinum 8570 (AVX-512, AMX) | |
| NVIDIA RTX A6000 | 2 (one used in the tests) | 84 | 48 GB | 768 GB/s | PCIe 4.0 x16, 31.5 GB/s | AMD EPYC 9224, 24 cores (AVX-512) | |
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
| RTX 4090, RTX 4070 Laptop | 89 | `sm89` (`libqml_device_sm89.so`) | |
| Jetson AGX Thor | 110 | `sm100` (`libqml_device_sm110.so`) | `sm_110a`; aarch64 host; the cuDNN frontend of the Jetson packages has no graph API: give newer headers (1.15 used) by `-DQML_CUDNN_FE_DIR`. With cuDNN older than 9.21.1 long prompts use the engine's own attention (log: `cuDNN refused`) |
| Jetson AGX Orin | 87 | `sm89` (`libqml_device_sm87.so`) | aarch64 host: the CPU tier `armv8` (CRC-32C with CRC32 / PMULL); cuDNN frontend headers given by `-DQML_CUDNN_FE_DIR`; the sm89 GPU table (the next token chosen on the GPU) |

## 3. Models and options that fit

| Device | Models tested | Options |
|---|---|---|
| 2 x H200 | Amazon Ergo 1.1T | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096`; the host had 480 GiB for the engine, so it kept 13 layers' experts on the GPUs by itself |
| 2 x B200 | Amazon Ergo 1.1T, DeepSeek-V4.1-Flash, Qwen4-35B-A3B, Llama 3.1 70B | Ergo: `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096`; DeepSeek-V4.1: `--gpus 2` with the expert store, `--mtp-tokens 5` for speculative decoding |
| 2 x B200, 2 x H200 | Mistral 5 Flash Preview 422B (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) | `--gpus 2 --slots 8 --ctx 4096 --batch 2048 --prefill-batch 2048 --image-dtype q8_0`; on 2 x H200 `--prefill-batch 1024` (the default prefill buffers do not fit beside the 217 GiB of weights); several users: `--batch-invariant off`. one user or a few: `--mtp-tokens 1` (multi-token prediction; writes a weight image of about 240 GB at the first start). Images: `--vision` with the model folder. Contexts past 2,048 tokens use the model's sparse-attention indexer |
| H200 | Gemma 4 31B, Qwen4-35B-A3B (with next-token prediction), Qwen3-30B-A3B, DeepSeek-V4.1-Flash, Muse Glimmer 1.5 30B BF16, video / image / music generation | DeepSeek-V4.1: `--expert-store` with `--expert-store-cpu 22` |
| RTX A6000 | Qwen4-35B-A3B Q8_0, all weights on the GPU | |
| RTX 4090 | Qwen4-35B-A3B Q8_0 or NVFP4 (nvidia/Qwen4-35B-A3B-NVFP4) with its experts in host memory, Muse Glimmer 1.5 30B (Meta INT4 GGUF, with or without its DFlash-2 drafter), Nemotron-Labs Cascade-3 30B-A3B GGUF, Qwen3.5-35B-A3B, smaller models | one user: `--slots 1 --expert-host on --ple-host file`; several users or a full host: `--expert-host hybrid` (one host-memory budget for the experts and the n-gram tables) |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q4_K_XL, Nemotron-Labs Cascade-3 30B-A3B GGUF | `--expert-host lend --ple-host file --batch 256 --prefill-batch 1024` (Cascade-3 has no n-gram tables: without `--ple-host`) |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0, Nemotron-Labs Cascade-3 30B-A3B GGUF, all weights in the shared memory | no `--expert-host` needed |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | see section 4 |
| RTX 3080 10 GB (16 GB host) | Qwen4-35B-A3B Q8_0 or UD-Q4_K_XL, Qwen3-30B-A3B Q4_K_M, Nemotron-Labs Cascade-3 30B-A3B GGUF | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 1024 --expert-host hybrid` (Cascade-3: `--prefill-batch 512`): the experts that fit neither the GPU cache nor the host budget stay in the model file and are copied in as needed; one user only (several users fill the SSD reads: 12 users on 4 slots timed out on a SATA SSD) |

The conversation memory (TAWT and RIG) is on with the option sets above: give the embedding model with
`--embed-model bge-m3-f16.gguf` or put it next to the model ([install.md](install.md) section 5). The Jetson AGX Orin
32 GB has no memory left for the embedding model (section 4): TAWT stays on there, RIG needs the 64 GB model.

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

## 5. How the speeds in the README were measured

One user: one request with a fixed prompt and a fixed answer length, the decode time divided by the generated tokens
after the first (the engine's own `qml.decode_ms`). Concurrent: that many requests at once, all generated tokens divided
by the time until the last one ends. Temperature 0 unless named; the engine runs alone on the GPU; no profiler.

| Device | Model | Engine options and environment | Requests | Checked |
|---|---|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096 --slots 4 --ctx 4096 --batch-invariant off` | 1 user; 4 users with 4 different prompts; 256-token answers | 2026-12-18 |
| 2 x B200 | Amazon Ergo 1.1T, dense Q8_0 | the options above with `--image-dtype q8_0` (dense matrices as Q8_0 at load; answers differ from BF16: on 6 prompts the top token matched at 167 of 173 positions before the first difference) | 1 user (median of 3 runs), 4 users with 4 different prompts; 256-token answers | 2026-12-18 |
| 2 x H200 | Amazon Ergo 1.1T | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096 --slots 4 --ctx 4096 --batch-invariant off`; host memory limit 480 GiB; built without the cuDNN frontend | streamed completions, temperature 0, 256-token answers to a 465-token prompt; 1 user: the median time between tokens; 4 users: the same prompt with only a request number different (not 4 different prompts) | 2026-12-17 |
| B200 | Qwen4-35B-A3B BF16 | `QML_DEC_BF16_MMA=1`; `--slots 64 --ctx 4096 --batch 8192 --batch-invariant off` | 1, 32 and 64 users | 2026-12-16 |
| 2 x B200 | Mistral 5 Flash Preview 422B | `--gpus 2 --slots 8 --ctx 4096 --batch 2048 --prefill-batch 2048 --image-dtype q8_0 --mtp-tokens 1 --batch-invariant off` | 1 user and 8 users, greedy, 256-token answers, mean time per token; a 7-turn chat 7 / 7 and two users on one slot 2 / 2 | 2026-12-22 |
| 2 x H200 | Mistral 5 Flash Preview 422B | `--gpus 2 --image-dtype q8_0 --batch-invariant off --slots 8 --batch 1024 --prefill-batch 1024 --ctx 32768`; `--mtp-tokens 1` for the second values | 1 user and 8 users, greedy; 256-token answers | 2026-12-22 |
| 2 x B200 | DeepSeek-V4.1-Flash | `--expert-store … --engram … --gpus 2 --slots 8 --ctx 32768`; speculative decoding `--mtp-tokens 5` | 1 user, English and Korean prompts | 2026-12-16 |
| B200 | Llama 3.1 70B Q4_K_M | `--slots 4 --ctx 8192 --batch-invariant off --embed-model none` | 1 user | 2026-12-16 |
| H200 | Qwen4-35B-A3B BF16 | `QML_DEC_BF16_MMA=1`; `--slots 12 --ctx 65536 --batch 8192 --batch-invariant off --ple-host on --block-char-china on --mtp-tokens 1` | 1 user (2026-12-16); 8 and 32 users (2026-12-09) | 2026-12-16 |
| H200 | DeepSeek-V4.1-Flash | `--expert-store … --engram … --slots 8 --ctx 32768`; `--expert-store-cpu 22` for the second value | 1 user | 2026-12-14 |
| H200 | Gemma 4 31B BF16 | `QML_DEC_BF16_MMA=1`; `--slots 12 --ctx 65536 --batch-invariant off --prefill-batch 1280` | 1 user | 2026-12-15 |
| RTX A6000 | Qwen4-35B-A3B Q8_0 | `--ple-host on --slots 8 --ctx 16384` | 1 user (400-token answer), 8 users | 2026-12-16 |
| RTX 4090 | Qwen4-35B-A3B Q8_0 | `--slots 1 --ctx 4096 --expert-host on --ple-host file` | 1 user, 400-token answer, thinking off | 2026-12-16 |
| RTX 4090 | Muse Glimmer 1.5 30B, Meta `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `QML_DEC_GPU_SAMPLE=1`; `--slots 1 --ctx 4096 --embed-model none --batch-invariant off`; drafter row: `--batch-invariant on --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mtp-tokens 15` | 1 user, temperature 0, 4 prompts (English and Korean, raw and chat) x 256 tokens; llama.cpp 6a72ead `-ngl 99 -c 4096 -np 1` on the same prompts: the same text, 18.24 ms | 2026-12-21 |
| RTX 4090 | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 4096 --embed-model none`, all weights on the GPU | 1 user, temperature 0, 4 prompts x 256 tokens; llama.cpp 6a72ead `-ngl 99 -c 4096 -np 1` on the same file and prompts: 4.07 ms | 2026-12-22 |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q4_K_XL | `--slots 1 --ctx 4096 --expert-host lend --ple-host file --batch 256 --prefill-batch 1024` | 1 user, 256-token answers in English and Korean | 2026-12-16 |
| RTX 4070 Laptop | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 1024 --expert-host lend --embed-model none --date-line off`, no environment variables | 1 user, answers in English and Korean, two measurements; first token 1.7-1.8 s (127-token prompt), 1.8 s (647 tokens) and 5.5 s (2,662 tokens) | 2026-12-23 |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | section 4 | 1 user, 256-token answers | 2026-12-16 |
| Jetson AGX Thor | Qwen4-35B-A3B Q8_0 | RIG off (`--embed-model none`); 8 users: `--slots 8 --ctx 4096`; all weights in the shared memory | 1 user, 400-token answers (the range of runs at different times); 8 users, 256-token answers | 2026-12-17 |
| Jetson AGX Thor | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 4096 --embed-model none --date-line off`, no environment variables; 8 users: `--slots 8 --ctx 4096`; all weights in the shared memory | 1 user, 256-token chat answers in English and Korean (thinking on), temperature 0, three measurements; first token 0.18 s (27-token prompt) and 0.22 s (34 tokens); 8 users at once, 256-token answers, two runs | 2026-12-22 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen4-35B-A3B UD-Q4_K_XL | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 1024 --expert-host hybrid --embed-model none --date-line off`, no environment variables | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs | 2026-12-18 |
| RTX 3080 (16 GB host, SATA SSD) | Qwen3-30B-A3B Q4_K_M | `--slots 1 --ctx 8192 --batch 256 --prefill-batch 1024 --expert-host hybrid --embed-model none --date-line off`, no environment variables (`--ctx 8192`: the long prompt is 5,425 tokens with this tokenizer) | 1 user, 256-token answers in English and Korean, temperature 0, the second of two runs | 2026-12-18 |
| RTX 3080 (16 GB host, SATA SSD) | Nemotron-Labs Cascade-3 30B-A3B GGUF Q4_0, its Q4_1 and Q5_0 tensors as Q4_0 and Q8_0 ([convert.md](convert.md) section 7) | `--slots 1 --ctx 4096 --batch 256 --prefill-batch 512 --expert-host hybrid --embed-model none --date-line off`, no environment variables | 1 user, 256-token chat answers in English and Korean (thinking on), temperature 0, two measurements; first token 1.12 s (27-token prompt), 1.37-1.38 s (34 tokens) and 23.0-24.0 s (2,548 tokens) | 2026-12-23 |

With the model's own sampling (temperature 1.0 and its top_p / top_k) one user decodes 0.2-0.3 ms a token slower on
the GPUs above (the token is chosen on the GPU). Models whose defaults give no top_k (Amazon Ergo: top_p 0.99, top_k 0)
take the top-p bound over the ids near the largest logits; Amazon Ergo on two B200 samples about 2-3 ms a token slower
than at temperature 0 (seeded, 2026-12-17).
Concurrent numbers with sampling depend on the answers: answers that end early leave fewer requests running.

