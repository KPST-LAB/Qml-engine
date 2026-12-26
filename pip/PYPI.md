# QML Engine

An LLM inference engine for NVIDIA GPUs, in C++ and CUDA, with an OpenAI-compatible HTTP API, a console chat and a web UI.

- **Conversations stay on the server** (token log and KV cache) and go on after a restart.
- **Memory beyond the context window:** the oldest turns are archived, and the turns a question needs are brought back as they were.
- **Mixture-of-experts models larger than the GPU:** the experts stay in host memory or in the model file, the ones in use on the GPU.
- **Several people:** accounts, sessions kept apart by user, encrypted sessions.

## Install and start

```bash
python3 -m venv qml
qml/bin/pip install qml-engine
qml/bin/qml_setup
```

`qml_setup` asks a few questions (language, web UI or command line, characters to keep out of answers, conversation memory,
model, tools), works out the engine options for the GPU and the model, and starts. Later:

```bash
qml/bin/qml_setup start
```

On Ubuntu the first line needs `apt install python3-venv`; `uv venv qml` and `uv pip install` work as well.

## What it needs

| | |
|---|---|
| System | Linux x86-64 with glibc 2.35 or newer (Ubuntu 22.04 or newer, also under WSL2) |
| GPU | NVIDIA RTX 30 and RTX 40 series, RTX A6000, H100, H200, B200 |
| Driver | one that supports CUDA 13 (580 or newer) |
| Disk | about 2 GB, and the model |
| Model | a GGUF file or a Hugging Face folder of a supported model; `qml_setup` finds files in `./models`, or downloads one from its list |

The CUDA runtime, cuBLAS, NVRTC and cuDNN are not in this package: pip fetches them from NVIDIA's own packages, under NVIDIA's
license terms. NVIDIA Jetson devices build from source.

H100, H200 and B200 have no video encoder: to make videos there, `qml_setup` offers to download OpenH264 from Cisco ("OpenH264
Video Codec provided by Cisco Systems, Inc."). Videos made with this package have no sound track; a build from source with
FFmpeg has it.

A video in a question is read with the `ffmpeg` and `ffprobe` programs when they are installed.

## Commands

| Command | What it does |
|---|---|
| `qml_setup` | questions, then the start; `qml_setup start` starts with the kept answers, `qml_setup show` prints them |
| `qml_serve` | the HTTP server, with every engine option |
| `qml_cli` | a chat on the console |
| `qml_convert` | makes a model file smaller or readable for the engine |

## More

- [Manuals](https://github.com/KPST-LAB/Qml-engine/tree/main/docs/manual) and [devices with measured speeds](https://github.com/KPST-LAB/Qml-engine/blob/main/docs/manual/devices.md)
- [Source](https://github.com/KPST-LAB/Qml-engine): every version of this package is the source tag of the same number; a `.post` version changes
  only the Python files, which are in the package
- License: AGPL-3.0-only, or a [commercial license](https://github.com/KPST-LAB/Qml-engine/blob/main/LICENSE-COMMERCIAL.md);
  the licenses of the libraries in the package are in its `licenses` folder
