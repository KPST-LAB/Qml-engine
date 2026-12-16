<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc. All rights reserved.
-->
# Installing qml-engine

How to build qml-engine from source: what the build host needs, the CMake settings, what the build produces, and how
to run the tests. Starting the server is described in [run.md](run.md).

## 1. Requirements

### 1.1 GPUs

The engine runs its own CUDA kernels. Kernels that use the instructions of one GPU generation are grouped in a
*device kind* (`src/device/<kind>/`). **A build is for one GPU generation:** CMake takes it as `QML_SM`, compiles every
library's CUDA code for that generation alone, and builds only its kind into one `libqml_device_<kind>.so`. The other
kinds are not built. At start the engine checks that every GPU it uses is of that generation and refuses otherwise.

| GPU generation | Example GPUs | Compute capability | `QML_SM` | CUDA target | Device kind (`.so`) |
|---|---|---|---|---|---|
| Blackwell (data center) | B200 | 10.0 | `100` | `sm_100a` | sm100 (`libqml_device_sm100.so`) |
| Hopper | H200 | 9.0 | `90` | `sm_90a` | sm90 (`libqml_device_sm90.so`) |
| Ada Lovelace | RTX 4090, RTX 4070 Laptop | 8.9 | `89` | `sm_89` | sm89 (`libqml_device_sm89.so`) |
| Ampere (workstation) | RTX A6000, RTX 3090 | 8.6 | `86` | `sm_86` | sm89 (the same kind, Ampere instructions only) |
| Ampere (embedded) | Jetson AGX Orin | 8.7 | `87` | `sm_87` | sm89 |
| Pascal | TITAN Xp | 6.1 | `61` | `sm_61` | sm61 (not in the tree yet) |

Notes:

- `QML_SM` comes from `-DQML_SM=<n>`; else from a `CMAKE_CUDA_ARCHITECTURES` of one value; else from the build host's
  `nvidia-smi` (every GPU of the host the same generation). Several generations, or none seen, stop the configure step.
- A machine with GPUs of two generations needs one build per generation; one process uses GPUs of one generation.
- The DeepSeek-V4.1-Flash executor is built for `QML_SM` 90 and 100 only (see [convert.md](convert.md)).
- Models run on the CUDA backend only. A CPU backend exists (`--backend cpu`) but refuses to load a model.

### 1.2 Toolchain

| Item | Version |
|---|---|
| CMake | 3.22 or later |
| Build tool | Ninja (recommended) or Make |
| C++ compiler | C++17 (GCC); the warning set of the build is written for GCC |
| CUDA Toolkit | 13 (built and tested with 13.0) |
| Python 3 | only for one test (`calc`) |

### 1.3 Libraries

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

## 2. Building

### 2.1 Basic build

The CMake project is in `src/`. Configure and build in a separate folder:

```
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQML_SM=90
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

### 2.2 CMake variables

| Variable | Default | Meaning |
|---|---|---|
| `QML_SM` | the compute capability `nvidia-smi` reports on the build host (one generation); none seen: the configure step stops | the GPU generation of the build: `61`, `86`, `87`, `89`, `90`, `100` (section 1.1). It sets `CMAKE_CUDA_ARCHITECTURES` (one value) and the device kind |
| `CMAKE_CUDA_ARCHITECTURES` | set from `QML_SM` | given alone with one value, it gives `QML_SM` (`100`, `100a`, `90a`, `89` ...); several values stop the configure step |
| `CMAKE_BUILD_TYPE` | `RelWithDebInfo` | `Release`, `RelWithDebInfo` or `Debug` |
| `QML_CUDNN_ROOT` | empty | cuDNN 9 folder (with `include/` and `lib/` or `lib64/`). Empty: the `CUDNN_ROOT` environment variable, the CUDA Toolkit and the system folders are searched |
| `QML_CUDNN_FRONTEND_INCLUDE` | empty | folder that holds `cudnn_frontend.h`. Empty: the `CUDNN_FRONTEND_INCLUDE` environment variable, the cuDNN include folder and the system folders are searched |
| `LMDB_LIB`, `LMDB_INCLUDE` | found by CMake | the LMDB library file and the folder of `lmdb.h`, when LMDB is not in a standard place |
| `QML_CUDA_LINEINFO` | `ON` | source line tables in the GPU code, for profilers. No run-time cost; larger binaries |
| `QML_TEST_MODEL_DIR_DEFAULT` | `<source>/../models` | model folder of the tests when `QML_TEST_MODEL_DIR` is not set at test time |
| `QML_FUZZ` | `OFF` | development: build the parser fuzz targets with clang, AddressSanitizer and UndefinedBehaviorSanitizer |

The libraries of section 1.3 are found with the standard CMake modules (`OpenSSL`, `SQLite3`, `PostgreSQL`,
`CUDAToolkit`); their usual variables such as `OPENSSL_ROOT_DIR` or `CMAKE_PREFIX_PATH` apply.

### 2.3 Build summary

At configure time, and again at every build, CMake prints a summary and writes it to `build/qml_build_summary.txt`:
compiler, CUDA Toolkit version, the GPU architectures, which device kinds were built, whether cuDNN was found, and the
GPU and CPU of the build host. Check it after the first configure:

- `device kinds`: the one kind of the build (`QML_SM`, its CUDA target and `.so`); it must be your GPU's (section 1.1).
- `cuDNN`: `found` when cuDNN, its library and the frontend headers were all found.
- `CPU tiers`: the CPU code is built for several instruction sets (`scalar`, `sse42`, `avx2`, `avx512`); the widest one
  the running CPU supports is chosen at run time.

CMake also prints a line when libevent is missing (`server, qml_serve and test_m7_server not built`) and a line for
cuDNN (`qml_attention: cuDNN ...`).

## 3. What gets built

### 3.1 Programs

| Program | What it does |
|---|---|
| `qml_serve` | the engine with its HTTP server (OpenAI-compatible API plus session, memory and administration endpoints). Needs libevent |
| `qml_cli` | a chat with a model on the console, without the server |
| `qml_convert` | converts a Hugging Face folder into a weight image ahead of time ([convert.md](convert.md)) |

The build also produces the test programs (`test_*` and others), which are not needed to run the engine.

### 3.2 Shared libraries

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
| `libqml_device_<kind>.so` | the kernels of the build's GPU generation: one of `libqml_device_sm100.so`, `libqml_device_sm90.so`, `libqml_device_sm89.so` (section 1.1) |
| `libqml_runner.so` | decode steps and prefill passes of a model, layer by layer |
| `libqml_model.so` | model files, model specs, tokenizers, chat formats |
| `libqml_rig.so` | conversation memory search |
| `libqml_engine.so` | the engine: scheduler, sessions, KV pool, tools, generation models |
| `libqml_server.so` | the HTTP server (only with libevent) |

The store kinds are loaded by `libqml_store.so` when a store opens, so keep them next to the other libraries when you
copy a build to another folder.

### 3.3 Installing

The build has no install step. Copy the programs and all `libqml_*.so` files of the build folder together to the target
folder. If the external libraries (cuDNN, LMDB, libevent) are not in system folders on the target host, add their folders
to `LD_LIBRARY_PATH`.

## 4. Tests

The tests are registered with CTest and run in the build folder:

```
ctest --test-dir build
ctest --test-dir build -R m5_store          # one test by name
ctest --test-dir build --output-on-failure
```

| Kind | Examples | Needs |
|---|---|---|
| Tests without a model | `m0_common_identity`, `m5_store`, `m7_sched`, `auth`, `grammar`, `cpu_tiers`, `bus_topic` | CPU only |
| GPU tests without a model | `m2_kv_pool`, `tensor_kernels` | a GPU |
| Model tests | `m1_gguf_model`, `m7_engine`, `m7_server`, `embed_bge_m3`, `vision_gemma3`, `arch_models` | a GPU and the model files |
| Fuzz input replay | `fuzz_<name>` | nothing; replays the stored inputs of the parser fuzz targets |
| cuDNN check | `attention_sdpa` | cuDNN; reported as skipped in a build without it |

Model tests read their models from the folder in the environment variable `QML_TEST_MODEL_DIR`, else from
`QML_TEST_MODEL_DIR_DEFAULT` (section 2.2). A model test whose file is missing is skipped, not failed.

```
QML_TEST_MODEL_DIR=/data/models ctest --test-dir build
```

Notes:

- Tests that open a store write it into the build folder. Some model tests write large stores; keep enough free disk
  space (tens of GB for a full run with models) or run the tests one at a time and delete the stores between them.
- Run the tests when no other GPU program is using the GPU; model tests need most of the GPU memory.
