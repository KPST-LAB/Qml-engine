# Changelog

## 0.1.2 — Mistral 5 Flash Preview, RTX 3080 experts from the model file, Amazon Ergo on two B200

- **Mistral 5 Flash Preview 422B** (`mistral5`, text) on two B200 or two H200: tekken tokenizer, gated delta product layers,
  three-lane residual, latent MoE. Two B200 with `--image-dtype q8_0`: 9.7-9.9 ms/token for one user, 298 tokens/s for 8
  users with `--batch-invariant off`. Not yet: the sparse-attention indexer, multi-token prediction, image input.
- **RTX 3080 10 GB with 16 GB of host memory:** Qwen4-35B-A3B Q8_0 and UD-Q4_K_XL start with `--expert-host hybrid`;
  the experts that fit neither the GPU cache nor the host budget stay in the model file and are copied in as needed.
  UD-Q4_K_XL one user: 65.5 ms/token English, 40.3 ms/token Korean (SATA SSD). Qwen3-30B-A3B Q4_K_M: 48.4 / 25.7 ms/token.
- **Amazon Ergo 1.1T on two B200:** one user 24.67 -> 23.73 ms/token (42 tokens/s) with the same answers: Q, K and V
  in one launch, the norms and residual blends in one launch, ReLU^2 in the shared expert's up projection.
  With `--image-dtype q8_0` the dense matrices become Q8_0 at load: 19.6-20.0 ms/token (50 tokens/s); the answers
  differ from BF16, so it is off by default (B200 only).
- **Fixes:** `--ctx 16384` with `--expert-host` no longer returns HTTP 500 late in long chats; TAWT cuts the history of
  a session restored by recomputation instead of failing with "context full"; stored KV restores for Qwen4 (n-gram
  embedding state) and for `--gpus N`.
- **GGUF:** the n-gram table in IQ4_NL (the current Qwen4-35B-A3B UD-Q4_K_XL files).

## 0.1.1 — per-device builds, Jetson AGX Thor, NVFP4

### Highlights

- **One device folder per GPU target.** Each `QML_SM` now builds its own `src/device/sm<N>/` folder into
  `libqml_device_sm<N>.so`: `sm86` (RTX A6000, RTX 30 series), `sm87` (Jetson AGX Orin), `sm89` (RTX 40 series),
  `sm90` (H200), `sm100` (B200), `sm110` (Jetson AGX Thor). Device-specific choices live in each folder's device
  set; the shared kernels no longer branch on the compute capability.
- **Jetson AGX Thor** (`QML_SM=110`, `sm_110a`): Qwen4-35B-A3B Q8_0 at 17.7-18.3 ms/token for one user
  (55-57 tokens/s), 124.5 tokens/s for 8 users, all weights in the shared memory.
- **NVFP4 experts** of NVIDIA ModelOpt checkpoints (`nvidia/Qwen4-35B-A3B-NVFP4`), read as released.
  On an RTX 4090 with the experts in host memory: 8.10 ms/token against 10.13 for Q8_0, the same accuracy on our
  checks (needle 100/100, 30/30 questions with known answers).
- **GGUF IQ3_S** blocks.
- **DeepSeek-V4.1-Flash** expert store (SSD tier) on GPUs that share their memory with the CPU.
- **Amazon Ergo 1.1T on two B200:** a matrix-vector kernel for 2-8 rows; 4 users with different prompts
  102.13 / 95.05 ms per step (was 111.75 / 104.72).

### Tested devices

Each device built this release from a fresh clone and ran the same checks: build, unit tests, a 14-turn
conversation past the context (TAWT), 12 users on 4 slots (no answer holds another user's code), session
encryption (restore with the right key; another key 403, no key 409, deleted 404; no plain text of an encrypted
session in the store), and access control.

| Device | `QML_SM` | Model | Result |
|---|---|---|---|
| 2 x B200 | 100 | Qwen4-35B-A3B BF16 | pass |
| 2 x H200 | 90 | Qwen4-35B-A3B BF16 | pass |
| RTX A6000 | 86 | Qwen4-35B-A3B Q8_0 | pass |
| RTX 4090 | 89 | Qwen4-35B-A3B Q8_0 (experts in host memory) | pass |
| RTX 4070 Laptop | 89 | Qwen4-35B-A3B UD-Q4_K_XL | pass |
| Jetson AGX Orin 32 GB | 87 | Qwen4-35B-A3B UD-Q4_K_XL | pass |
| Jetson AGX Thor | 110 | Qwen4-35B-A3B Q8_0 | pass |
| RTX 3080 10 GB | 86 | — | builds and passes the unit tests; model runs in progress |

### Upgrade notes

- **Rebuild per device.** The device library is now named after the build target
  (`libqml_device_sm86.so`, `libqml_device_sm87.so`, `libqml_device_sm110.so`, ...). A build runs only on its own
  target: an `sm89` build no longer starts on an RTX A6000 or a Jetson AGX Orin; build with `-DQML_SM=86` / `87`.
- No API, option or stored-format changes.

### Known limits

- NVFP4 checkpoints keep their dense layers in BF16. Where every weight fits on the GPU (RTX A6000: 10.79 against
  8.42 ms/token for Q8_0), Q8_0 is faster; NVFP4 pays off where the experts sit in host memory.
- The current Hugging Face `Qwen4-35B-A3B-UD-Q4_K_XL` stores its n-gram table as IQ4_NL, which this release does
  not read yet; the earlier file with a Q8_0 table runs.
- GPUs with 10 GB and 16 GB of host memory cannot hold Qwen4-35B-A3B Q8_0 yet (RTX 3080).

## 0.1.0 — first public release

First public release of qml-engine: a C++17 / CUDA inference server on its own kernels, with conversation
memory kept on the server.

- Sessions on the server: a client sends only the new message; sessions continue after a restart.
- Conversations longer than the context: TAWT keeps the front of the history in the store and RIG brings back
  the turns a question needs (on by default).
- Many users on one server: per-user sessions, AES-256-GCM session encryption, audit records, a web UI with
  accounts.
- Devices: B200, H200, RTX A6000, RTX 4090, RTX 4070 Laptop, Jetson AGX Orin.
- Models in their released formats (BF16, FP8, MXFP4) and GGUF quantized files; video, image and music generation.

License: AGPL-3.0-only, or a commercial license (LICENSE-COMMERCIAL.md).
