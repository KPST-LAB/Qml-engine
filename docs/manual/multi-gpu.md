<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Large models and several GPUs

How `qml_serve` runs a model whose weights do not fit in one GPU: split its layers over several GPUs (`--gpus N`), keep
the experts of a mixture-of-experts (MoE) model in host memory with a GPU expert cache (`--expert-host`), or both.
DeepSeek-V4.1-Flash has its own expert tiers (`--expert-store`, `--engram`).

The basic start-up options (`--model`, `--store`, `--slots`, `--ctx`, `--batch`, `--prefill-batch`) are in
[install.md](install.md). How model files are opened and converted is in [convert.md](convert.md).

## 1. Which setting for which case

| Case | Options |
|---|---|
| The model fits in one GPU with room for the KV pool | none (one GPU is the default) |
| Dense or MoE model larger than one GPU, several GPUs in the machine | `--gpus N` |
| MoE model larger than the GPU(s); the experts fit in host memory | `--expert-host on` (with `--gpus N` when there are several GPUs) |
| As above, two or more GPUs, and you want faster expert copies | add `--expert-peer on` |
| As above, small GPU (for example 8 or 24 GB) and long prompts | `--expert-host lend` |
| As above, many idle CPU cores on the GPU's NUMA node | add `--expert-host-cpu N` |
| MoE experts larger than host memory | `--expert-host on` on one GPU: the engine chooses resident layers or GPU / RAM tiers (section 3.3) |
| DeepSeek-V4.1-Flash | `--expert-store STORE --engram eng.bin` (one GPU), optionally `--expert-store-cpu N`; on two GPUs add `--gpus 2` |

## 2. Layers over several GPUs: `--gpus N`

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--gpus` | `N` (1..16) | `1` | Split the model's layers over GPUs 0 .. N - 1. Each GPU holds the weights, the KV and the buffers of its own layers. At a boundary the hidden state is handed on to the next GPU (over NVLink, or PCIe where the GPUs have no NVLink). `1` = one GPU |

How the layers are split:

- The split is by weight bytes. Each GPU gets about the same bytes of weights. The token table counts on GPU 0; the
  final norm and the output layer count on the last GPU.
- With `--expert-host`, the experts are in host memory, so they do not count. The split then balances the dense weights.
- A cut never separates a layer from the layer whose KV it reads (models whose layers share KV). The cut is moved to the
  nearest place where no later layer reads the KV of an earlier GPU.
- Each GPU gets at least one layer.

The start-up log shows the split, one line per GPU:

```
[qml][exec] INFO: --gpus: GPU 0 runs layers 0 .. 27 (… GB of weights on it)
[qml][exec] INFO: --gpus: GPU 1 runs layers 28 .. 63 (… GB of weights on it)
```

The model cannot be split, and the engine reports why, when:

| Reason in the log | Meaning |
|---|---|
| `--gpus: an output layer tied to the token table …` | the output layer shares the token table; the table is on GPU 0 and the logits on the last GPU |
| `--gpus: a model-level tensor other than token_embd, output_norm and output …` | the model has other model-level tensors (RoPE factors, a per-layer embedding at model level) |
| `layers whose KV comes from a layer of another GPU at every cut` | no legal cut exists |

For one request the GPUs work one after another, layer by layer. `--gpus` gives memory for larger models; it is not
tensor parallelism.

Qwen4-35B-A3B runs with `--gpus 2` too: its recurrent states and n-gram states are on the GPU of their layer, and all four
residual streams of a row are handed on. `--ple-host on` keeps the n-gram tables (22 GB) in host memory, `--mtp-tokens 1`
works as on one GPU, and `--expert-host on` gives each GPU an expert cache for its own layers. Two RTX A6000, Q8_0, 1 user,
greedy, 2026-12-29 (the 24 GB and 12 GB rows: the same GPUs with the rest of their memory taken):

| GPUs | Options | Decode |
|---|---|---|
| 1 x 48 GB | `--ple-host on` | 120 tok/s |
| 2 x 48 GB | `--gpus 2` | 120 tok/s |
| 2 x 48 GB | `--gpus 2 --ple-host on --mtp-tokens 1` | 132–168 tok/s |
| 1 x 24 GB | `--ple-host on --expert-host on --slots 2` | 77–93 tok/s |
| 2 x 24 GB | `--gpus 2 --ple-host on --slots 2` | 118–121 tok/s |
| 1 x 12 GB | `--ple-host on --expert-host on --slots 1` | 30–40 tok/s |
| 2 x 12 GB | `--gpus 2 --ple-host on --expert-host on --slots 1` | 53–69 tok/s |

The BF16 checkpoint with `--ple-host on` on large GPUs, 1 user, the same requests: 2 x B200 293–302 tok/s (one B200 293–311),
2 x H200 218–226 tok/s (one H200 217–221). Two GPUs do not make a model faster that already fits one.

```
qml_serve --model Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --store /data/qml/store --gpus 2 --ple-host on \
          --slots 2 --ctx 16384 --embed-model none
```

Example (two GPUs, a dense model too large for one):

```
qml_serve --model /data/models/big-dense --store /data/qml/store --gpus 2 \
          --embed-model /data/models/bge-m3-f16.gguf
```

## 3. Experts in host memory: `--expert-host`

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--expert-host` | `on` / `off` / `lend` | `off` | The experts of the MoE layers stay in pinned host memory. The GPU keeps a cache of the experts used last, in the device memory left after the KV pool. A MoE model larger than the GPU runs with the same answers; decode speed then follows the cache hits and PCIe. `lend`: the same, and the prefill buffers live in the cache's memory (section 3.2) |

### 3.1 The expert cache

- The cache is one pool of slots shared by all cached layers. Each slot holds one expert (gate, up and down rows).
- Replacement is least recently used (LRU).
- An expert that is not in the cache is copied from host memory over PCIe when a step needs it.
- Before the cache is sized, the engine reserves the prefill buffers for passes of `max(--batch, --prefill-batch)` rows,
  plus `--weight-cache-mb` and 1 GiB for buffers that grow later. The cache takes the rest.
- With `--gpus N` each GPU has its own cache for its own layers.
- With `--vision`, room for the vision encoder is lent from the cache's last slots while it encodes.

Start-up log lines:

| Log line | Meaning |
|---|---|
| `--expert-host: … GiB kept free past the buffers of prefill passes of N rows; the expert cache takes the rest` | memory kept outside the cache |
| `--expert-host: prefill buffers for N rows before the expert cache: … GiB` | the prefill buffers, allocated before the cache |
| `--expert-host: device cache of N experts shared by L layers (x of E a layer, … GiB, LRU); the rest read from host memory` | cache size: N slots for L layers, on average x of each layer's E experts |
| `--expert-host: … GiB of device memory hold no cache (… slots); every expert is read over PCIe` | warning: too little device memory for a cache |

### 3.2 Lending: `--expert-host lend`

With `lend`, the prefill buffers are not kept apart. Their memory becomes the last slots of the expert cache. A prefill
pass borrows those slots, and the next decode step takes them back. Decode gets a larger cache; a prefill pass runs
with a smaller one.

Log lines with `lend`:

| Log line | Meaning |
|---|---|
| `--expert-host lend: … GiB of them in the expert cache's lendable part (a prefill pass borrows them)` | prefill buffer memory moved into the cache |
| `--expert-host: the cache's last N slots (… GiB) can be lent` | the lendable part of the cache |
| `--expert-host lend: a prefill pass could not borrow the cache's slots` | warning |

### 3.3 Experts larger than host memory

The engine reads the host memory limit of the process: the container's limit (cgroup), else the machine's memory. It
keeps a margin of 48 GiB, or a quarter of the limit when that is smaller. When the experts do not fit in the rest, one
of two modes is chosen at start:

| Mode | When | What happens | Log line |
|---|---|---|---|
| GPU / RAM tiers | one GPU, no `--expert-host-cpu`, no `--expert-peer`, no `lend`, all experts of one size per kind | Every expert lives in exactly one place: a GPU slot or a RAM slot in pinned host memory. Experts are swapped between the two tiers as they are used | `--expert-host: … GB of experts, host memory limit … GB: GPU / RAM tiers, N RAM slots (…)` and `--expert-host: GPU / RAM tiers: N device slots and M RAM slots (k of each spare for the swaps)` |
| Resident layers | otherwise | The experts of some layers stay on the GPU (no host copy, no cache entries); the rest are in host memory as usual. With `--gpus`, each next resident layer goes to the GPU with the most free memory per cached layer | `--expert-host: … GB of experts, host memory limit … GB: the experts of N layers (… GB) stay on the GPU(s)` |

If neither fits, the start fails with `--expert-host: the experts do not fit in host memory even with every layer's on
the GPU`.

### 3.4 Copies over a second PCIe link: `--expert-peer`

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--expert-peer` | `on` / `off` | `off` | With `--expert-host` and `--gpus 2` or more: the next GPU reads half of the experts a GPU's cache lacks from host memory over its own PCIe link, and writes them into that GPU's cache over NVLink. Two PCIe links serve one GPU's copies. Same answers |

It needs `--expert-host on` (or `lend`) and `--gpus 2` or more; otherwise the server refuses to start. It is not used
together with `--expert-host-cpu`. Log line: `--expert-peer: GPU 1 copies half of GPU 0's expert cache copies over its
own PCIe`.

### 3.5 CPU workers for uncached experts: `--expert-host-cpu`

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--expert-host-cpu` | `N` (0..1024) | `0` | With `--expert-host`: N CPU threads on the GPU's NUMA node compute the experts the GPU cache lacks, where they are in host memory. A decode step still copies at most two of them a layer into the cache. Only activations cross PCIe. Answers are nearly the same: the CPU's sums follow the GPU's order, its exp / tanh may differ in the last bit. `0` = off |

It needs `--expert-host on` or `lend`. It applies to decode calls of up to 64 tokens and to layers whose expert types the
CPU workers can read; otherwise it switches itself off with the warning `--expert-host-cpu: no MoE layer whose expert
types the CPU workers decode; off`. Log line when active: `--expert-host-cpu: K of L layers, decode calls of up to N
tokens; at most 2 uncached experts a call copied into the cache, the rest computed by the CPU`.

### 3.6 Examples

The conversation memory (TAWT and RIG, [install.md](install.md) section 5) works the same with every setup here;
the examples name its embedding model with `--embed-model`.

One 24 GB GPU, a MoE model of about 38 GB:

```
qml_serve --model /data/models/moe-35b-q8_0.gguf --store /data/qml/store --expert-host on \
          --embed-model /data/models/bge-m3-f16.gguf
```

One 8 GB laptop GPU, long prompts:

```
qml_serve --model /data/models/moe-30b-q4_k_m.gguf --store /data/qml/store --expert-host lend \
          --embed-model /data/models/bge-m3-f16.gguf
```

Two GPUs, most experts in host memory, copies over both PCIe links:

```
qml_serve --model /data/models/ergo --store /data/qml/store --gpus 2 --expert-host lend \
          --expert-peer on --batch 4096 --prefill-batch 4096 --embed-model /data/models/bge-m3-f16.gguf
```

The engine pins the experts' host memory on the NUMA node of GPU 0 first (the node in
`/sys/bus/pci/devices/<bus>/numa_node`; the nearest nodes next when it is full). Before, it landed where the loading
thread happened to run, on some starts on the other socket, and one user decoded about 0.9 ms (3.5%) a token slower.
A memory policy set at the start (`numactl --membind` or `--preferred`) is kept as it is.

A model with n-gram embedding tables (Qwen4) can also keep those tables in host memory with `--ple-host on`; see
[install.md](install.md).

## 4. DeepSeek-V4.1-Flash: `--expert-store`, `--engram`

DeepSeek-V4.1-Flash runs on its own executor. `--model` is its dense safetensors folder. The routed experts come from an
LMDB expert store, and the engram hash table from its own file. How to build the dense folder, the store and the table
is in [convert.md](convert.md).

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--expert-store` | `PATH` | none | The LMDB store of the routed experts. At start the executor fills GPU slots and a pinned RAM tier from it. Needs `--engram` |
| `--engram` | `PATH` | none | The engram hash table (`eng.bin`). Needs `--expert-store` |
| `--expert-store-cpu` | `N` (0..1024) | `0` | N CPU workers compute the routed experts in the RAM tier, instead of swapping them into GPU slots over PCIe in decode passes. Answers are not the same bits (the CPU's sums). Needs a CPU with AVX-512 BF16. `0` = off |

Rules checked at start:

- `--expert-store` and `--engram` go together.
- `--expert-store` runs on one GPU, or on two with `--gpus 2` (tensor parallel: every layer on both GPUs with half of the query heads, of each expert's width, of the shared expert and of the vocabulary; every expert on the GPUs, no RAM tier). `--gpus` above 2 is refused.
- `--expert-store-cpu` is refused with `--gpus 2`.
- `--mtp-tokens 5` with `--gpus 2`: DSpark. The model's three drafter layers propose 5 tokens a step; one verification pass of 6 rows keeps them up to the first one the model does not pick (greedy), so the answer is the plain greedy answer. It runs for a decode step of one greedy request (temperature 0, no `block_char_*`); other steps decode one token as without it. Any other `--mtp-tokens` value above 1 is refused.
- `--expert-store` keeps its own tiers: `--expert-host` is refused.
- `--expert-store-cpu` needs `--expert-store`.

Start-up log lines:

| Log line | Meaning |
|---|---|
| `expert tiers: GPU free … of … GB after the dense weights -> N GPU slots` | GPU slots for experts after the dense weights |
| `expert tiers: N GPU slots (… GB) + k spare, M RAM slots (… GB pinned) + k spare, filled from the store in … s` | the two tiers, filled from the store |
| `expert tiers: N CPU workers compute the experts in RAM …` | `--expert-store-cpu` is active |
| `DeepSeek-V4.1 loaded in … s; free GPU memory … GB` | load finished (one GPU) |
| `DeepSeek-V4.1 loaded on two GPUs (tensor parallel) in … s; free GPU memory … / … GB` | load finished (`--gpus 2`) |

Example:

```
qml_serve --model /data/models/ds41/dense --store /data/qml/store \
          --expert-store /data/models/ds41/store --engram /data/models/ds41/eng.bin --expert-store-cpu 22 \
          --embed-model /data/models/bge-m3-f16.gguf
```

## 5. Reading the start-up log

Engine lines have the form `[qml][<tag>] <LEVEL>: <text>`. `QML_LOG_LEVEL` sets the least level printed (0 debug,
1 info, 2 warn, 3 error; default 1). `--log-file F` appends the log to a file instead of stderr. The last line,
`qml_serve: <model> on http://<host>:<port> (<N> slots, ctx <C>)`, means the server takes requests.

Checks to make after a start with these options:

1. `--gpus`: one `runs layers` line per GPU, and the weight bytes are close to equal.
2. `--expert-host`: a `device cache of N experts` line. A warning that the memory holds no cache means every expert is
   read over PCIe: lower `--slots`, `--ctx` or `--prefill-batch` to leave more memory.
3. Host memory: a `GPU / RAM tiers` or `stay on the GPU` line means the experts did not fit in host memory.
4. `--expert-peer` / `--expert-host-cpu`: their own line appears only when they are active.

## 6. Measured results

| Device | Model | Settings | Result |
|---|---|---|---|
| 2 x H200 | Amazon Ergo 1.1T (575 GB of experts; the host memory limit of 480 GiB held 456 GB of them, so the engine kept the experts of 13 layers, 118.7 GB, on the GPUs) | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096` | 53.4 ms/token (18.7 tok/s, median time between tokens) for one user; 25.9 tok/s for 4 users with one prompt that differs only in a request number (temperature 0, 2026-12-17); first token of a 465-token prompt 3.4 s |
| 2 x B200 | Amazon Ergo 1.1T (64 layers, 256 MXFP4 experts a layer, 575 GB of experts; most of them in host memory) | `--gpus 2 --expert-host lend --expert-peer on --batch 4096 --prefill-batch 4096` | 24.8-25.0 ms/token (40 tok/s) for one user; 36-40 tok/s for 4 users with different prompts (98.6-111.9 ms a step, typically 105 ms: with `--batch-invariant off` the answers, and so the experts used, differ from run to run; 62-64 tok/s when the 4 prompts are the same text, as the users then route to the same experts); with `--expert-host on` and the default batches 26.4 ms/token and 34-36 tok/s (temperature 0, 2026-12-17); first token of a 465-token prompt 1.95 s |
| 2 x B200 | DeepSeek-V4.1-Flash (every expert on the two GPUs, tensor parallel) | `--expert-store … --engram … --gpus 2` | 5.64-5.67 ms/token (177 tok/s) for one user; first token of a 4,982-token prompt 7.1 s |
| 2 x B200 | DeepSeek-V4.1-Flash with DSpark | `--expert-store … --engram … --gpus 2 --mtp-tokens 5` | 3.29-3.53 ms/token (283-304 tok/s, by the answer; 2.68 ms/token mean over 12 other prompts) for one greedy user, 2.27-2.62 tokens a step |
| H200 | DeepSeek-V4.1-Flash (experts in GPU memory and host memory, filled from the LMDB store) | `--expert-store … --engram …` | 12.7 ms/token (78 tok/s) for one user; 11.1 ms/token (90 tok/s) with `--expert-store-cpu 22` |

## 7. Choosing settings

| Situation | Try | Watch |
|---|---|---|
| Model barely misses one GPU, second GPU present | `--gpus 2` | the `runs layers` lines |
| MoE model larger than the GPU | `--expert-host on` | cache size line; decode speed follows the cache hit rate |
| Short of device memory for both cache and prefill | `--expert-host lend` | a prefill pass borrows part of the cache; decode gets the whole cache |
| Two or more GPUs with `--expert-host` | `--expert-peer on` | the `--expert-peer` line |
| Free CPU cores on the GPU's NUMA node | `--expert-host-cpu N` | answers may differ in the last bit; not combined with `--expert-peer` |
| Many users | smaller `--slots` / `--ctx` leave more memory for the cache | KV pool size against cache size |
| DeepSeek-V4.1-Flash | `--expert-store` + `--engram`, then `--expert-store-cpu N` | CPU-heavy jobs on the same host slow the CPU workers |

See also [storage.md](storage.md) for the session store and [api.md](api.md) for the requests.
