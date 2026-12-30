<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Model files and conversion

How each kind of model file is opened by `qml_serve`, when a conversion is needed, and how to make one. The engine reads
GGUF files as they are; Hugging Face (safetensors) folders are turned into a weight image (`.qimg`), either on the first
open or ahead of time with `qml_convert`. DeepSeek-V4.1-Flash has its own layout (dense folder, expert store, engram
table).

## 1. Which path a model takes

| Model file | What to do | Opened by |
|---|---|---|
| GGUF (one file, or split `-00001-of-0000N.gguf`) | Nothing: the file is read as it is (Q4_1 or Q5_0 tensors: section 7) | `qml_serve --model M.gguf` (the first part of a split file) |
| Hugging Face folder (`*.safetensors`, `config.json`, tokenizer files) | Nothing, or convert ahead with `qml_convert` (section 3) | `qml_serve --model HF_DIR`: the first open writes a weight image (section 2) |
| Folder made by `qml_convert` (`model.qimg` + non-weight files) | Nothing | `qml_serve --model DIR` |
| DeepSeek-V4.1-Flash | Build the dense folder, the expert store and the engram table (section 4) | `qml_serve --model DENSE_DIR --expert-store STORE_DIR --engram eng.bin` |
| Video model folder (Wan2.2 T2V-A14B: `high_noise_model/`, `low_noise_model/`) | Nothing, or convert each expert folder with `qml_convert` (bf16; a step-distillation LoRA can be merged with `--adapter`) | `qml_serve --model DIR` (the server then serves the Videos API only) |

The supported architectures and the files of each model are listed in the model table of the README.

## 2. Weight image made on the first open (Hugging Face folders)

A safetensors folder is not read tensor by tensor at every start. The first open writes a weight image: every tensor in
the engine's own layout, one file, keyed by a hash (fingerprint) of `config.json`, the shard headers and the engine's
conversion rules. Later starts open the image directly; when the folder or the rules change, a new image is written.

| Item | Default | Setting |
|---|---|---|
| Where the image is kept | `<model folder>/.qml/<fingerprint>.qimg` | environment variable `QML_IMAGE_DIR` |
| Matrix type in the image | as stored (FP8 matrices become BF16) | environment variable `QML_IMAGE_DTYPE` = `f16`, `bf16` or `q8_0` |
| Time | tens of seconds to minutes (disk speed and model size) | — |

The image is as large as the weights (BF16 matrices: 2 bytes a value; `q8_0`: about half of that). Keep enough free disk
space next to the model folder, or point `QML_IMAGE_DIR` to another disk.

## 3. `qml_convert`: convert ahead of time

`qml_convert` does the first-open conversion outside the service and writes a folder that opens without the safetensors
files. It runs on the CPU (no GPU) and uses only the model library.

```
qml_convert --model SRC --name NAME [--dir D] [--dtype keep|f16|bf16|q8_0] [--adapter PATH]
```

| Option | Meaning |
|---|---|
| `--model SRC` | Hugging Face model folder (`*.safetensors`). GGUF files are refused: they open as they are |
| `--name NAME` | Name of the folder to write |
| `--dir D` | Where to write `NAME/` (default: the current folder) |
| `--dtype` | Matrix type: `keep` (default; FP8 becomes BF16), `f16`, `bf16`, `q8_0` |
| `--adapter PATH` | A LoRA merged into the weights before rounding: a file, or a folder holding `<SRC folder name>.safetensors` or `adapter_model.safetensors`. Wan2.2 expert folders only for now; their image is BF16 (`--dtype keep` or `bf16`) |

Result: `D/NAME/model.qimg` and every file of `SRC` that is not a weight file (config, tokenizer, chat template, generation
config, license and README files). Weight files (`.safetensors`, `.gguf`, `.bin`, `.pt`) are not copied. At the end the
tool opens the new folder once and prints the image size, the number of tensors and the times. It refuses to overwrite an
existing `model.qimg`.

Run the result with `qml_serve --model D/NAME`.

### 3.1 Examples (measured)

| Model | Command | Result | Time |
|---|---|---|---|
| Llama-3.1-8B-Instruct (BF16) | `qml_convert --model Llama-3.1-8B-Instruct --name llama8b` | `model.qimg` 16.13 GB | 384 s (CPU, source on network storage) |
| Same, 8-bit | `qml_convert --model Llama-3.1-8B-Instruct --name llama8b-q8 --dtype q8_0` | `model.qimg` 8.57 GB | 47 s |
| Amazon Ergo (1.1T, MXFP4 experts, BF16 dense) | `qml_convert --model Ergo --name Ergo --dir /data/ergo` | `model.qimg` 626 GB (1,277 tensors), 9 other files | 2,460 s |

Converted folders start in about 2 s instead of 13-48 s for the source folder (8B model, H200); the answers and the image
bytes are the same as those of the image the engine writes on a first open.

### 3.2 Disk space

| Step | Space |
|---|---|
| Source folder | the checkpoint |
| Conversion | the source plus the new `model.qimg` (about the weights' size with `keep`; about half of BF16 with `q8_0`) |
| After | the converted folder alone is enough; the source can be moved or deleted |

## 4. DeepSeek-V4.1-Flash

DeepSeek-V4.1-Flash runs on its own executor. Its routed experts (289 GB) are kept in an expert store (LMDB) on a local
disk and loaded into GPU slots and pinned host memory at start; the dense weights stay in their original safetensors
form.

| Part | What it holds | Made by |
|---|---|---|
| Dense folder (`DENSE_DIR`) | dense tensors as safetensors, `model.safetensors.index.json` for them, config, tokenizer, chat template, `encoding/` | the conversion below |
| Expert store (`STORE_DIR/data.mdb`, about 458 GiB) | every routed expert in the layout the kernels read, and the engram embedding tables; each value page-aligned for direct reads | the conversion below |
| Engram table (`eng.bin`) | the engram hash tables (token map, multipliers, primes, offsets) | the engram preparation script, from the model folder |

The conversion takes the checkpoint shard by shard: each shard's experts and engram tables go into the store and its dense
tensors into a dense-only shard, so the disk never has to hold the whole checkpoint at once (48 shards, about 510 GB, about
6 s a shard to convert after download). Every expert of one shard was checked byte for byte against the source.

The tools for this step are not part of this release.

Run:

```
qml_serve --model DENSE_DIR --expert-store STORE_DIR --engram eng.bin [--expert-store-cpu N]
```

`--expert-store-cpu N`: N CPU threads compute the experts that are in host memory instead of copying them to the GPU.

An experimental 3-bit expert store (221 GB, one GPU, tested on the Jetson AGX Thor only) reads less from the SSD: speeds in
[devices.md](devices.md) section 5.

## 5. Large models that do not fit in GPU memory

Converting does not decide where the weights live at run time; the run options do. For a model larger than the GPU
memory (for example Amazon Ergo), start with `--expert-host on` (experts in host memory with a GPU expert cache) and, on
two or more GPUs, `--gpus N` (layers split over the GPUs) with `--expert-peer on` (expert copies over both GPUs' PCIe
links). See [multi-gpu.md](multi-gpu.md) and [install.md](install.md).

### 5.1 Mistral 5 Nano Preview

The downloaded folder (`params.json`, `tekken.json`, safetensors) becomes one folder with a 53 GB `model.qimg`: experts as they
are (MXFP4), dense matrices as Q8_0.

```
qml_convert --model NemoChonk-Nano-95B-A7B-Preview --name nano-q8 --dir OUT_DIR --dtype q8_0
qml_serve --model OUT_DIR/nano-q8 --store STORE --slots 1 --ctx 16384 --expert-host lend
```

`--expert-host lend` is for a GPU with less than about 60 GB; leave it out on an H200 or a Jetson AGX Thor.

## 6. Checking a conversion

| Check | How |
|---|---|
| The folder opens | `qml_convert` opens it at the end; `qml_serve --model D/NAME` logs the image it opened |
| Same answers | ask the source folder and the converted folder the same questions at temperature 0 and compare |
| Not the same image | a new engine version with other conversion rules writes a new image on the first open of a source folder; converted folders made by earlier versions still open |

## 7. GGUF files with Q4_1 or Q5_0 tensors (Nemotron-Labs Cascade-3)

The engine has no Q4_1 and no Q5_0 kernels. Some GGUF files hold a few such tensors: of the 401 tensors of
`Nemotron-Labs-Cascade-3-30B-A3B-Q4_0.gguf` (bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) 2 are Q4_1 and 24 are Q5_0.
The server does not start with that file:

```
QML_ERR_UNSUPPORTED ... the runner does not take the model: ReLU^2 expert or shared expert weight type or shape
```

llama.cpp's `llama-quantize` changes those tensors to Q4_0 and Q8_0 and copies the others. `make_types.py` below writes
the list it needs (Python standard library only):

```python
# make_types.py IN.gguf OUT.txt: every quantized tensor keeps its type, except Q4_1 -> q4_0 and Q5_0 -> q8_0
import struct, sys
f = open(sys.argv[1], 'rb')
def u32(): return struct.unpack('<I', f.read(4))[0]
def u64(): return struct.unpack('<Q', f.read(8))[0]
def s(): return f.read(u64())
f.read(4); u32(); nt = u64(); nkv = u64()
sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def skip(t):
    if t == 8: s(); return
    if t == 9:
        at = u32(); n = u64()
        for _ in range(n): skip(at)
        return
    f.read(sz[t])
for _ in range(nkv): s(); skip(u32())
name = {2: 'q4_0', 3: 'q4_0', 6: 'q8_0', 8: 'q8_0', 1: 'f16', 30: 'bf16'}
out = []
for _ in range(nt):
    n = s().decode(); nd = u32(); [u64() for _ in range(nd)]; ty = u32(); u64()
    if ty != 0:
        out.append('^' + n.replace('.', r'\.') + '$=' + name[ty])
open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
```

```
python3 make_types.py Nemotron-Labs-Cascade-3-30B-A3B-Q4_0.gguf tensor_types.txt
llama-quantize --allow-requantize --tensor-type-file tensor_types.txt \
    Nemotron-Labs-Cascade-3-30B-A3B-Q4_0.gguf Cascade-3-30B-A3B-Q4_0-Q8_0.gguf Q4_0 8
qml_serve --model Cascade-3-30B-A3B-Q4_0-Q8_0.gguf --store STORE --slots 1 --ctx 4096 --embed-model none
```

On a 10 GB GPU add `--batch 256 --prefill-batch 512 --expert-host hybrid`: with the default prefill buffers no GPU memory
is left for the expert cache and the server does not start.

The script knows Q4_0, Q4_1, Q5_0, Q8_0, F16 and BF16 tensors; it stops at any other type. The new file is 18.3 GB.
