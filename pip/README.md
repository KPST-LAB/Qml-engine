# The pip package

`pip install qml-engine` brings the engine's programs, the web UI and the tool servers. NVIDIA's libraries (CUDA runtime,
cuBLASLt, NVRTC, cuDNN) are not in the package: they are its requirements, and pip fetches them from NVIDIA's own packages.
On PyPI the packages come from `.github/workflows/pypi.yaml`: the `.whl` files attached to a GitHub release,
put there by trusted publishing. PyPI knows the workflow and one environment a package: `pypi`, `pypi-sm86-sm89`, `pypi-sm90-sm100`.

| Package | Contents |
|---|---|
| `qml-engine` | launcher, `qml_setup`, web UI, tool servers, third-party libraries; requires the two below and NVIDIA's packages |
| `qml-engine-sm86-sm89` | the programs for the GPU generations sm_86 and sm_89 |
| `qml-engine-sm90-sm100` | the programs for sm_90 and sm_100 |

Two generations to a package keep every file under PyPI's limit of 100 MB.

| File | What it is |
|---|---|
| `build.py` | makes the wheels from finished builds: `python3 pip/build.py --build BUILD [--build BUILD2 ...] --out dist` |
| `build.py`: `PATCH` | `.post1`, `.post2` ... on `qml-engine` alone, when the engine did not change: PyPI never takes a file twice |
| `PYPI.md` | the text of the package's page |
| `licenses/` | the license texts of the third-party code in the packages |
| `qml_engine/launch.py` | `qml_serve`, `qml_cli`, `qml_convert`: pick the build of the machine's GPU generation, set the library folders |
| `qml_engine/setup.py` | `qml_setup`: the questions, the start of the engine and the web UI |
| `qml_engine/plan.py` | engine options for a model on this machine (GPUs, MoE placement, sessions, context), after `docs/manual/devices.md` |
| `qml_engine/model.py`, `device.py` | what a model file holds; the GPUs and the memory of the machine |

## Building

- Build on the oldest system the package has to run on: the wheel asks for the glibc of the build machine (Ubuntu 22.04: 2.35).
  One x86-64 machine builds every generation (`-DQML_SM=86`, `89`, `90`, `100`); aarch64 (Jetson) is built on such a machine.
- Targets: `qml_serve qml_cli qml_convert qml_store_lmdb qml_store_sqlite qml_store_pg`. `LD_LIBRARY_PATH` has to name the
  CUDA and cuDNN folders when `ldd` does not find them.
- Line information off (`-DQML_CUDA_LINEINFO=OFF`): it is 40 % of the size.
- Without FFmpeg, which would bring its own set of libraries: `-DAV_INCLUDE_DIR=OFF -DAV_CODEC_INCLUDE_DIR=OFF
  -DAV_FORMAT_LIB=OFF -DAV_CODEC_LIB=OFF -DAV_SCALE_LIB=OFF -DAV_UTIL_LIB=OFF`. A video in a question is then read with the
  `ffmpeg` and `ffprobe` programs, and generated videos have no sound.
- Third-party libraries the programs link (OpenSSL, SQLite, LMDB, libevent) are copied into the package; `build.py` stops at one
  without a text in `licenses/`. PostgreSQL stores use the system's `libpq.so.5`.

- OpenH264 (videos on a GPU without NVENC: sm_90, sm_100) must not go into the package: Cisco's patent license covers only the
  binary the user downloads from Cisco. `qml_setup` asks and downloads it to `~/.qml/lib`, where the launcher lets the engine
  find it; the answer no removes it. A new version: address and sha256 in `setup.py` (`H264`).

## Use

```
python3 -m venv qml && qml/bin/pip install dist/*.whl            # Ubuntu: apt install python3-venv, or use uv
qml/bin/qml_setup            # language, screen, use, characters, RIG, model, tools; the rest is worked out
qml/bin/qml_setup start      # until Ctrl-C
```

The answers, the sessions and downloaded models are in `~/.qml`. `qml_setup` looks for models in `~/.qml/models`, `./models`
and the current folder. A port in use is passed over (8080 and 8120 are tried first).
