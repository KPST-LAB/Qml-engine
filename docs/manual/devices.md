<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc. All rights reserved.
-->
# Devices

The machines the engine is built and tested on, how to build for each, and the options that fit them. Speeds by model
are in the README (section 3); building is in [install.md](install.md), models larger than GPU memory in
[multi-gpu.md](multi-gpu.md).

## 1. Hardware

| Device | GPUs | SMs | GPU memory | Memory bandwidth | Host link (one way) | CPU | Host memory |
|---|---|---|---|---|---|---|---|
| NVIDIA B200 | 2, NVLink (NV18, 776 GB/s measured GPU to GPU) | 148 | 180 GB | 8,000 GB/s | PCIe 5.0 x16, 63 GB/s | Intel Xeon 6960P (AVX-512) | 2.2 TB |
| NVIDIA H200 | 1 | 132 | 141 GB | 4,800 GB/s | PCIe 5.0 x16, 63 GB/s | Intel Xeon Platinum 8570 (AVX-512, AMX) | |
| NVIDIA RTX A6000 | 2 (one used in the tests) | 84 | 48 GB | 768 GB/s | PCIe 4.0 x16, 31.5 GB/s | AMD EPYC 9224, 24 cores (AVX-512) | |
| NVIDIA RTX 4090 | 1 | 128 | 24 GB | 1,008 GB/s | PCIe 3.0 x16, 15.8 GB/s | Intel Core i7-5820K (AVX2) | 62 GB |
| NVIDIA RTX 4070 Laptop | 1 | 36 | 8 GB | 256 GB/s | PCIe 4.0 x8, 11.7 GB/s measured | Intel Core i9-13905H (AVX2) | 31 GB (WSL2) |
| NVIDIA Jetson AGX Orin 32 GB | integrated | 16 | 32 GB shared with the CPU | 204.8 GB/s | none (shared memory) | 12-core Arm Cortex-A78AE (aarch64) | the same 32 GB |

Values are the vendors' specifications unless marked as measured.

## 2. Build per device

Each build compiles the GPU kernels for one GPU generation, given by `QML_SM` (see [install.md](install.md)), and makes
one device library `libqml_device_<kind>.so`. An engine refuses a GPU of another generation.

| Device | `QML_SM` | Device kind (library) | Notes |
|---|---|---|---|
| B200 | 100 | `sm100` | tensor memory (tcgen05) and cluster kernels |
| H200 | 90 | `sm90` | |
| RTX A6000 | 86 | `sm89` | |
| RTX 4090, RTX 4070 Laptop | 89 | `sm89` | |
| Jetson AGX Orin | 87 | `sm89` | aarch64 host: the CPU tier `armv8` (CRC-32C with CRC32 / PMULL); cuDNN frontend headers given by `-DQML_CUDNN_FE_DIR`; the sm89 GPU table (the next token chosen on the GPU) |

## 3. Models and options that fit

| Device | Models tested | Options |
|---|---|---|
| 2 x B200 | Amazon Ergo 1.1T, DeepSeek-V4.1-Flash, Qwen4-35B-A3B, Llama 3.1 70B | Ergo: `--gpus 2 --expert-host on --expert-peer on` (or `--expert-host lend`); DeepSeek-V4.1: `--gpus 2` with the expert store, `--mtp-tokens 5` for speculative decoding |
| H200 | Gemma 4 31B, Qwen4-35B-A3B (with next-token prediction), Qwen3-30B-A3B, DeepSeek-V4.1-Flash, video / image / music generation | DeepSeek-V4.1: `--expert-store` with `--expert-store-cpu 22` |
| RTX A6000 | Qwen4-35B-A3B Q8_0, all weights on the GPU | |
| RTX 4090 | Qwen4-35B-A3B Q8_0 with its experts in host memory, Qwen3.5-35B-A3B, smaller models | one user: `--slots 1 --expert-host on --ple-host file`; several users or a full host: `--expert-host hybrid` (one host-memory budget for the experts and the n-gram tables) |
| RTX 4070 Laptop | Qwen4-35B-A3B UD-Q4_K_XL | `--expert-host lend --ple-host file --batch 256 --prefill-batch 1024` |
| Jetson AGX Orin 32 GB | Qwen4-35B-A3B UD-Q4_K_XL | see section 4 |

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
