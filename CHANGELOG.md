# Changelog

## Unreleased

Source build; not in the pip package.

**New**

- **Agnes 3.1 Flash** (`Agnes-AI/Agnes-3.1-Flash`) from its GGUF Q4_K_M file: the per-layer n-gram table is read in Q4_0 too. No
  new option. Jetson AGX Thor: 18.8-19.1 ms a token, 16.0-16.1 ms with `--mtp-tokens 1`; images with `--vision` and its mmproj file.

## 0.1.9 — Muse Glimmer SubFP4, Qwen4 chats, A100 with several users

`pip install -U qml-engine`; stored conversations are used as they are. The A100 (`QML_SM=80`) is a source build.

**Faster**

- **NVIDIA A100** (`QML_SM=80`), Q8_0 models with 3 or more users at once; 8 users, tokens/s: Llama 3.1 8B 448 -> 738, Gemma 4 26B
  335 -> 413, Qwen3-30B-A3B 419 -> 482, GLM-4.7-Flash 325 -> 407, Qwen4-35B-A3B 484 -> 520-540; gpt-oss-20b (MXFP4) 441 -> 578, Muse
  Glimmer 1.5 30B (INT4) 149 -> 233. One user: GLM-4.7-Flash 9.92 -> 7.80 ms a token, Qwen3-30B-A3B 5.98 -> 5.41 ms. Long prompts
  start sooner (GLM-4.7-Flash, 2,721 tokens: 5.7 -> 0.9 s). Other GPUs keep their kernels.

**New**

- **NVIDIA A100, ten models measured**, and more rows for the Jetson AGX Thor, RTX A6000, RTX 4090, RTX 4070 Laptop and H200, with
  the options of every row: `docs/manual/devices.md` section 5.
- **Muse Glimmer 1.5 30B SubFP4** (`ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`: 16-bit E8 lattice codes of 8 values, about 2 bits a
  value): `--model` takes the Hugging Face folder as released, 10.4 GB of weights, no new option. One user / 16 users: H200 8.6 ms a
  token / 1,129 tokens/s, RTX A6000 13.9 ms / 550 (Meta's INT4 GGUF there 28.0 ms / 394), Jetson AGX Thor 51.9 ms / 168. Fewer
  questions right than with INT4 (MMLU-Pro 158 against 174 of 200) and a later first token. Run on these three devices; on the
  RTX 4070 Laptop and Jetson AGX Orin only its kernels were checked, not the model;
  compiled but not run for the A100, RTX 4090 and B200.
- **Server tool `qml__read_chat`:** a model reads the full text of a turn that `qml__search_chats` found in another chat of the same
  user. A request gets it only by its own name in `server_tools` (`docs/manual/memory.md`).
- **`qml_serve --tool-rounds N`** (default 4, 1 to 64): how many times one request may call server tools and go on.
- **`reasoning_effort`** also works with models whose own chat template reads it (Qwen4: `low`, `high`).

**Measured**

- **Long-term memory test, our own run:** 365 of 451 questions right (80.9 %, judged by GPT-5.2), 20 s a question on average to find the
  evidence (Qwen4-35B-A3B, B200); not on the benchmark's leaderboard (`docs/manual/memory.md` section 9).

**Changed**

- **Qwen4-35B-A3B** runs with its own chat template: its effort line, tool definitions and tool call format.
- **`qml__search_chats`** gives the best matches first, each with its place in the chat.
- **Stored chats of Mistral 5** show in the message list and the export.
- **Dates** that a model reads follow the time zone of the server (`TZ` or `/etc/localtime`).

**Fixed**

- **Reasoning cut by `max_tokens`** comes only as `reasoning_content`, also in requests with tools or with `n` of 2 or more (models whose
  prompt ends with `<think>`: Qwen3.5, Qwen4); before, the unfinished reasoning was given as the answer (`content`).
- **INT4 GGUF models (Q4_K) with several users** on GPUs of compute capability 8.6 and 8.9 (RTX 30 / 40 series, RTX A6000): the first
  requests that ran 3 or more at once got HTTP 500. Only source builds made after 0.1.8 had this; 0.1.8 and the pip package do not.

## 0.1.8 — Faster repeated text, Qwen4 over several GPUs, songs corrected

`pip install -U qml-engine`; stored conversations are used as they are. In the pip package 0.1.8 also brings everything of 0.1.7.

**Faster**

- **Muse Glimmer 1.5 with its DFlash-2 drafter** (`--draft-model`): the drafter also runs with the model's own sampling
  (temperature, top-k, top-p, min-p) and with `--block-char-china` / `--block-char-other`; before, only at temperature 0
  without them. The answers are those without the drafter. Chat questions, one user: H200 94 -> 148 tokens/s, RTX 4090
  52 -> 98 tokens/s.

**New**

- **`qml_serve --draft-lookup on`** (default `off`): answers that repeat text of their conversation, such as a file with one
  name changed or a corrected letter, come 2.0-2.3 times as fast (H200, Qwen3-30B-A3B, one user, thinking off), and they are
  the answers without the option. It needs no second model. One GPU. Qwen4-35B-A3B: 2.0-2.4 times, with about 0.5 GB more
  GPU memory a slot; together with `--mtp-tokens 1` 2.2-2.5 times
  (the original BF16 model on the B200: 3.8-5.1 times), and its other answers as fast as with `--mtp-tokens 1`.
- **Qwen4-35B-A3B over several GPUs** (`--gpus N`), also with `--ple-host`, `--mtp-tokens 1` and `--expert-host`, for GPUs
  too small to hold it alone. Q8_0, one user, two RTX A6000 limited to 24 GB each: 118-121 tokens/s; one of them with its
  experts in host memory: 77-93. A GPU that holds the whole model is as fast alone.
- **Qwen4-35B-A3B with its DFlash-2 drafter** (`--draft-model Qwen4-35B-A3B-DFlash2-Q8_0.gguf`, one GPU): the same answers;
  RTX A6000, code 120 -> 187-200 tokens/s. For other answers `--mtp-tokens 1` is the faster choice.
- **Muse Glimmer 1.5 30B as IQ2_XXS GGUF** (8.63 GB): all layers on an RTX 3080 with 10 GB, 43-44 tokens/s with `--ctx 8192`.
- **NVIDIA A100** (`QML_SM=80`, source build). A100 PCIe 40 GB, Qwen4-35B-A3B Q8_0 with all weights on the GPU: one user
  7.17 ms a token (139 tokens/s), 5.37-5.60 ms (179-186 tokens/s) with `--mtp-tokens 1`; 8 users 482 tokens/s. With the memory
  search (RIG) 500 of 500 facts of a 20,000-turn conversation. Options: `docs/manual/devices.md`.
- **Songs can be continued and corrected:** `task_type: "repaint"` in `POST /v1/audio/music` makes some seconds of an earlier
  piece new or the piece longer and keeps the rest; in a chat the tool `music__edit`, in the web UI two buttons under each song.
  Songs made before this version cannot be changed.

**Fixed**

- With `--draft-model`, a prompt pass of more than 2,048 tokens ended with an error.
- `--mtp-tokens 1` works with Qwen4-35B-A3B-NVFP4: B200, one user, 224 -> 289-356 tokens/s, the same answers.
- `--gpus N`: storing the KV cache of a long conversation holds up the next request less.
- `POST /v1/qml/import` and `POST /v1/qml/sessions/{id}/fork` of long conversations: other requests are answered meanwhile, and
  the reply also comes when it takes longer than the connection's time limit. When the client leaves before the end, the new
  session is deleted.

**Changed**

- `--rig-long-turn` is `part` by default (before: `skip`): of a recalled turn longer than `--rig-budget`, the part that matches
  the question best goes into the context instead of nothing. `--rig-long-turn skip` brings the former behaviour back.

## 0.1.7 — Songs with lyrics, stored Muse Glimmer conversations

`pip install -U qml-engine`; stored conversations are used as they are.

**New**

- **Songs with lyrics** (ACE-Step 1.5): `lyrics` and `vocal_language` in `POST /v1/audio/music`. Without lyrics the piece is
  instrumental, as before. A 3-minute song takes 72-78 s on one B200.
- `--music-model` also beside a language model: one server writes the lyrics and sings them.
- **Songs from a chat:** the tool server `tools/mcp/music.py`; the web UI plays sound files under the answer.
- `GET /v1/audio/music/{id}/content` answers `Range` requests (206).

**Fixed**

- Muse Glimmer: `GET /v1/qml/sessions/{id}/messages` and exports give the answers, tool calls and tool results of stored
  conversations.

## 0.1.6 — Mistral 5 Nano on one GPU, faster large models on small GPUs

`pip install -U qml-engine`; stored conversations are used as they are.

**New**

- **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B, about 7B active) on one GPU. Dense matrices as
  Q8_0, one user:

| Device | Options | Time per token, English / Korean | First token, 6,520-token prompt |
|---|---|---|---|
| H200 | all weights on the GPU | 5.4 ms (185 tok/s) | 0.9 s |
| 2 x RTX A6000 | `--gpus 2` | 10.7 ms (93 tok/s) | 1.9 s |
| RTX A6000 | `--expert-host lend` | 11.1 ms (90 tok/s) | 6.0 s |
| RTX 4090 (62 GB host) | `--expert-host lend` | 17.7 / 14.0 ms (56 / 71 tok/s) | 9.3 s |
| Jetson AGX Thor | all weights in the shared memory | 33.1 ms (30 tok/s) | 47.7 s |

**Faster**

- **RTX 3080 (10 GB, 16 GB host), Qwen4-35B-A3B UD-Q2_K_XL at `--ctx 16384`:** all experts fit in GPU and host memory;
  9.7 / 8.7 ms a token in English / Korean, first token of a 3,621-token prompt 13.2 -> 3.5 s.
- **Experts read from the model file** (`--expert-host hybrid`): files with several quantization types, RTX 3080, Qwen4-35B-A3B Q4
  123.8 -> 58.4 ms a token; a long prompt reads the next layer's experts ahead, 27.9 -> 16.2 s.
- **Memory (RIG) with DeepSeek-V4.1 and other models with recurrent state:** bringing back older turns no longer computes the
  whole context again. The first question after a server restart: DeepSeek-V4.1 on one B200 19.1 -> 1.5 s.
- **PostgreSQL store:** 46 -> 12 round trips a question; after a restart the texts of a conversation come by one query (2,000
  turns, a server 20 ms away: 87.3 -> 6.0 s).

**Changed**

- **`--rig-live-fact` is on by default:** when a question names an identifier (a word with a digit, such as `P-107`) and the
  turn that matches it best is still in the context, that turn goes in again in front of the question. `off` gives the former
  behaviour.

**Fixed**

- Muse Glimmer: `tool_choice` `"required"` and a named function are followed.
- Text before a tool call the server runs (MCP) and the text after it are separate paragraphs.
- `grammar` (GBNF): `<|name|>` outside quotes is the control token of that name, as in llama.cpp.

## 0.1.5 — Faster long conversations, fewer SSD writes

An update for everyone who uses 0.1.3 or 0.1.4 with conversation memory (RIG). `pip install -U qml-engine`; stored
conversations are used as they are, and no option changes.

- **Fixed: the KV cache of a long conversation was saved whole again after every turn in which RIG brought back older
  turns**, and the next answer waited for it. Now the unchanged part stays as it is and only the new part is saved.
- H200, Qwen3-30B-A3B, a conversation of 20,000 turns, 500 questions, all answered correctly before and after with the
  same answers:

| | 0.1.4 | 0.1.5 |
|---|---|---|
| Time of a question, median | 3.33 s | 0.074 s |
| Time of a question, 95th percentile | 5.77 s | 0.085 s |
| Written to the SSD | about 1.2 GB a question | about 0.04 GB a question |

- Shorter conversations gain less: 2,000 turns, gpt-oss-20b 0.257 -> 0.168 s, Qwen4-35B-A3B 0.188 -> 0.170 s.

## 0.1.4 — Install with pip

- **`pip install qml-engine`** brings the engine for RTX 30 and RTX 40 series, RTX A6000, H100, H200 and B200, the web UI and the
  tool servers; pip fetches the CUDA and cuDNN libraries from NVIDIA's own packages. Nothing is compiled.
- **`qml_setup`** asks a few questions (language, web UI or command line, model, conversation memory, tools), works out the
  engine options for the GPU and the model, and starts the engine.
- **`qml_setup`, command line** (package 0.1.4.post1): answers use temperature 0, as in the web UI; `qml_cli --temp T` for another
  value.
- **Building from source:** CMake finds the GPU generation of the machine; `-DQML_SM` is only for building for another GPU.
- **Web UI:** `lang` in `config.json` sets the first language, `tools` the tool servers of the default tool policy
  ([web-ui.md](docs/manual/web-ui.md)).

## 0.1.3 — Database interface, Muse Glimmer 1.5 with DFlash-2, Nemotron Cascade-3, faster Qwen4 on the B200

QML Engine is a stateful LLM / VLM serving engine in C++ and CUDA: conversations keep their KV cache across restarts,
long-term conversation memory reaches beyond the context window, MoE experts live in host RAM or on SSD, and tenants
and users are isolated. This release adds two model families, a drafter for faster answers and an interface for SQL
programs, and answers go on when they reach the end of the context.

### Highlights

- **New models:** Meta Muse Glimmer 1.5 30B with its DFlash-2 drafter and tool calls (H200 235 tokens/s, RTX 4090
  187 tokens/s for one user, INT4 GGUF); Nemotron-Labs Cascade-3 30B-A3B, from an 8 GB laptop GPU to the B200.
- **Database interface** (`--interface db`): questions to the engine from SQL, beside the HTTP API.
- **Qwen4-35B-A3B:** B200, 64 users 5,758 -> 5,891 tokens/s with a new expert kernel; RTX 4090, the UD-IQ4_XS file wholly
  in 24 GB, 272 tokens/s for one user with multi-token prediction.
- **Mistral 5 Flash Preview 422B:** multi-token prediction, the model's sparse attention, image input; two B200, one user
  5.39 ms a token.
- **Answers that reach the end of the context go on** instead of being cut.
- **DeepSeek-V4.1-Flash on one GPU:** long prompts on the tensor cores; one B200, first token of 5,006 tokens
  14.45 -> 5.48 s.

### All changes

- **Database interface** (`--interface db`, or `rest,db` beside HTTP): a program asks from SQL through the engine's own SQLite
  database, with the functions of `qml_udf.so`, or through PostgreSQL (`--store-pg`) with `CALL qml_chat`; the answer comes
  whole or in rows while it is made.
  Sessions and conversation memory are the ones HTTP uses ([db-interface.md](docs/manual/db-interface.md)). HTTP alone stays
  the default. A store opened by this version is not opened by an earlier one.
- **Speeds in the answer:** `timings` beside `usage` (prompt and generation tokens, milliseconds and tokens a second, the
  proposals of multi-token prediction and those kept), with the names llama.cpp uses, so benchmark programs show them.
- **Qwen4-35B-A3B UD-IQ4_XS GGUF on the RTX 4090:** right answers, also from files that store the weights of one
  hyper-connection in different formats. The whole model fits in 24 GB (`--expert-host off --prefill-batch 1024`),
  also with `--mtp-tokens 1`: one user 185 -> 272 tokens/s, a 32K prompt at 6,400 tokens/s.
- **Memory search and the last answer:** exchanges found by the memory search go in before the last exchange, not between it and
  the question, so a question about the last answer is no longer answered from an older one.
- **Nemotron-Labs Cascade-3, long prompts:** better answers from the quantized GGUF file: long prompts now use the same
  arithmetic as the generated tokens. RTX 4090, 34 questions for the end of a long list: 17 -> 31 right.
- **Nemotron-Labs Cascade-3 on the B200 and the Jetson AGX Thor:** long prompts use an int8 kernel on the GPU's tensor cores.
  First token: B200, about 3,900 tokens 895 -> 682 ms; Thor, 4,669 tokens 5.6 -> 4.6 s.
- **Qwen4-35B-A3B on the B200** (`--batch-invariant off`): 64 users 5,631 -> 5,731 tokens/s, one user 276 -> 279 tokens/s.
- **Qwen4-35B-A3B on the B200, a new expert kernel:** with the default settings 64 users 5,758 -> 5,891 tokens/s, 32 users
  3,942 -> 4,056, one user 279 -> 291; the answers are the same bits.
- **Many requests at once:** the GPU waits less between the prompts of requests that start together. Qwen4-35B-A3B on the B200,
  64 users: all have their first token after 0.432 s instead of 0.444 s; the answers are the same.
- **Muse Glimmer with `enable_thinking` false** answers at once, without reasoning; before, it reasoned all the same and parts of
  the reasoning could stand in the answer.
- **Muse Glimmer calls tools:** one or several in an answer, also streamed; before, the tools of a request were ignored.
- **Qwen4 with `n` of 2 or more:** every answer comes; before, the second and later ones were empty.
- **Two servers that open the same model for the first time:** one converts it and the other waits for the result; before, both
  wrote one file and a server could stop.
- **Gemma 3 4B** opens with the default settings; before, the engine refused it ("sliding-window ring") on some pass sizes.
- **Muse Glimmer 1.5 INT4 GGUF with the DFlash-2 drafter:** new kernels multiply the 4-bit weights by up to 16 token rows at
  once, and the drafter now works for up to 4 requests at the same time. H200: one user 60 -> 235 tokens/s, 4 users
  217 -> 418. RTX 4090: one user 164 -> 187, 4 users 160 -> 323. One user gets the same tokens as without the drafter.
- **Muse Glimmer, Gemma and gpt-oss (sliding-window models):** answers end sooner and several users get more tokens. RTX 4090, Muse
  Glimmer INT4: each answer 0.13 to 0.26 s sooner, 8 users 217 -> 264 tokens/s; gpt-oss-20b, 8 users about 545 -> 595.
- **A client that sends the whole conversation:** a short question after an answer that filled the context no longer fails
  with HTTP 400. That answer goes to the archive, so the new answer does not know it.
- **Copied programs** load the `libqml_*.so` files beside them; before, they looked in the folder of the build.
- **A model folder without a chat template** is named in a warning at the start: the model would not see a request's tools.
- **Mistral 5, long reasoning at the end of the context:** the answer starts anew when the engine ends the reasoning; before, it could
  begin in the middle of a draft.
- **DeepSeek-V4.1 tool calls:** a call whose end tag the model left out is read when all its parameters and the block are closed.
- **Answers that reach the end of the context go on:** the engine takes the answer's finished reasoning out of the
  context, then moves earlier turns to the archive, and continues the same answer; it ended with `finish_reason` `length`
  before. The stream can pause once while the moved rows are computed again. An answer longer than the context by itself,
  `max_tokens`, `--window 0`, `n` above 1 and requests without a session end as before ([memory.md](docs/manual/memory.md)
  section 4.2).
- **A question about a long last answer:** the last exchange stays in the context when it fits beside the new question; it
  was archived when it was longer than half the window. When computing that answer again would take more than half a
  second, the engine does it ahead of the next question, while no request runs.
- **Mistral 5 Flash Preview, reasoning:** `[THINK]...[/THINK]` now comes out as `reasoning_content`, not in `content`.
  `"reasoning_format": "none"` in the request gives everything in `content` as before.
- **DeepSeek-V4.1-Flash on one GPU, long prompts** (`--expert-store`): the experts of long prompts run on the tensor cores.
  First token: Jetson AGX Thor, 4,968 tokens 138.5 -> 61.1 s; one B200, 5,006 tokens 14.45 -> 5.48 s. Answers to long
  prompts can be worded differently than before.
- **Documents and slides with pictures:** the `document` and `slide` tools take attached and generated pictures.
- **A short question after a long answer** no longer fails with HTTP 400 `context_length_exceeded`, or loses that answer:
  turns that the memory search puts back into the context take only the room that is left, and a conversation computed
  again from its start (another reasoning effort, tools or thinking mode) is archived first when it fills the window.
- **`GET /v1/qml/tenants/{tenant}/tools`** also gives `providers`, the connected tool servers, those without a rule too.
- **Web UI:** a screen for administrators to allow, ask for approval or block tool groups; files open in a viewer; copying
  works over plain HTTP.
- **`GET /v1/qml/sessions/{id}/messages`:** no copies of earlier turns that the memory search put into the context, and a
  DeepSeek-V4.1 answer with reasoning no longer comes attached to the user's message (also in `export`).
- **NVIDIA Nemotron-H MoE** (`nemotron_h`, GGUF; tested with Nemotron-Labs Cascade-3 30B-A3B): Mamba2 layers, attention
  without RoPE and gate-less ReLU^2 experts with a sigmoid router. RTX 4090, Q4_0: 3.77 ms/token (265 tokens/s) against
  4.07 for llama.cpp on the same file; two plain-text prompts gave the same 128 tokens as llama.cpp.
  RTX 3080 (10 GB, 16 GB host): 24.8-25.6 ms/token, experts pinned in host memory and read from the model file on a SATA
  SSD. RTX 4070 Laptop (8 GB): 33.3-39.4 ms/token. Jetson AGX Thor: 14.4-14.6 ms/token, 8 users 122-129 tok/s.
  GGUF only; files with Q4_1 or Q5_0 tensors are converted first ([convert.md](docs/manual/convert.md) section 7).
- **Mistral 5 Flash Preview, multi-token prediction** (`--mtp-tokens 1` with `--gpus 2`): two B200, one user 7.85 -> 5.39
  ms/token, the same answers as without it. The first start with the option writes a weight image of its own (about 240 GB).
- **Mistral 5 Flash Preview, both GPUs busy at once** (`--gpus 2 --batch-invariant off`): the next step is queued on one
  GPU while the other still computes. Two B200, 8 users: 22.1 -> 14.1 ms a step, 12.30 ms a token with `--mtp-tokens 1`
  (650 tokens/s). Two H200, 8 users: 15.0 ms a step (533 tokens/s).
- **Mistral 5 Flash Preview, `--image-dtype q8_0`:** four more dense matrices are Q8_0, so answers can differ from 0.1.2
  with this option.
- **Mistral 5 Flash Preview, contexts past 2,048 tokens:** the model's sparse-attention indexer picks the 2,048 rows each
  attention layer reads (tested to 16,384 tokens).
  The first start writes a new weight image, and stored Mistral 5 sessions are computed again from their token log.
- **Mistral 5 Flash Preview on two B200, long prompts** (compute capability 10): a new kernel for long passes. A list of 600
  items, first token 13.12 -> 3.04 s with 2,048-token passes, 2.65 s with the default passes. With `--mtp-tokens 1
  --batch-invariant off`: one user 6.2-6.3 ms/token after 11,548 tokens; 8 users 12.2 ms a token with short prompts, 23.2
  with 4,227 tokens each, 45.3-45.7 with 11,787. The sums are added in another order, so answers can be worded differently
  than before.
- **Mistral 5 Flash Preview, image input:** `--vision` with the model folder (the encoder's weights are in it).
- **Mistral 5 Flash Preview on two H200:** a 16,019-token prompt's first token 23.1 -> 3.65 s; `--mtp-tokens 1`: one user
  8.49 -> 5.75 ms/token, 8 users 11.9 ms a token.
- **`--expert-host hybrid`, experts that stay in the model file** (a GPU and host too small for them): as many as the host
  budget holds stay pinned in host memory. RTX 3080, Qwen4-35B-A3B Q8_0: 184 -> 138 ms/token English, 118 -> 92 Korean,
  a 3,621-token prompt's first token 113 -> 84.5 s.
- **`--expert-host`, long prompts of Nemotron-H models:** each layer's experts are copied to the GPU once a pass. RTX 4070
  Laptop, 2,662 tokens: 5.5 s to the first token (13.7 s before).
- **`--batch-invariant on` (default):** on GPUs with cuDNN a prompt's first token depends less on the prompts processed
  beside it. With this setting answers can be worded differently than
  before. First token: RTX A6000, 385 tokens 244 -> 183 ms; Jetson AGX Orin, 3,643 tokens
  6.24 -> 5.36 s; RTX 4090, 16 tokens 0.34 -> 0.36 s; RTX 4070 Laptop, 21 tokens 0.57 -> 0.67 s; long prompts up to 4%
  slower on other GPUs.
- **Tools:** a call refused by the budget is answered to the model with the reason; the default `per_session` budget is 256
  calls (was 64). The web UI's default tool policy also allows a request's own tools and the engine's.
- **Jetson AGX Thor, a server that stopped answering:** with cuDNN older than 9.21.1 a prompt of 1,024 tokens or more could
  leave the GPU busy without end (cuDNN 9.20: 11 of 20 starts with a first prompt of 2,389 tokens; 0 of 20 now). Such
  prompts use the engine's own attention there; the time to the first token is the same.
- **`--expert-host lend` under WSL2:** with `--slots 3` or more the expert cache could take the memory of the later slots'
  KV, and the third user's request failed (RTX 4070 Laptop, Cascade-3). The KV memory is now taken at the start; on every
  system a slot without device memory fails its own request (out of memory) and nothing else.
- **`--store`:** a missing folder is made.
- **Server log:** one warning line when a connection closes without a response: the side that closed it, the path or
  "request not read completely", the bytes read and the time since the first byte.
- **Meta Muse Glimmer 1.5 30B** (`muse_glimmer`, text): HF safetensors (BF16) and Meta's INT4 GGUF. H200 BF16: the same
  tokens as transformers on 4 prompts. RTX 4090 INT4 GGUF: the same text as llama.cpp, 17.84 ms/token (llama.cpp 18.24).
- **DFlash-2 drafter** (`--draft-model FILE` with `--mtp-tokens 2` .. `15`): Muse Glimmer's drafter proposes tokens that
  the model checks in one step; RTX 4090 6.12 ms/token (163 tokens/s), mean of 4 prompts, with the default
  `--batch-invariant on` the same tokens as without the drafter.
- **Mistral 5 Flash Preview on two H200:** 14.8 -> 8.5 ms/token for one user (the MXFP4 experts' dot products without
  decoding the signs, expert routing a warp per expert group).
- **`--store-budget-mb N`:** the stored KV of all sessions at most N MiB; the least recently used idle sessions lose their
  KV first and are computed again from their token log at their next turn. Default `0` = no limit.
- **Fixes:** a restored session whose stored KV ends before its log, or whose log fills the window, no longer gets HTTP 400:
  the remaining rows are computed first (or the log alone is cut) and TAWT archives the front as usual.

### Tested devices

| Device | `QML_SM` | Models | Build checked |
|---|---|---|---|
| B200 | 100 | Qwen4-35B-A3B BF16, Muse Glimmer 1.5 30B | 2026-12-26 |
| H200 | 90 | Qwen4-35B-A3B, Muse Glimmer 1.5 30B | 2026-12-26 |
| RTX 4090 | 89 | Qwen4-35B-A3B, Muse Glimmer 1.5 30B, Gemma 4 E2B, gpt-oss-20b | 2026-12-26 |
| RTX A6000 | 86 | Qwen4-35B-A3B Q8_0 | 2026-12-24 |
| RTX 3080 10 GB | 86 | Qwen4-35B-A3B, Nemotron-Labs Cascade-3 30B-A3B | 2026-12-24 |
| RTX 4070 Laptop | 89 | Qwen4-35B-A3B, Nemotron-Labs Cascade-3 30B-A3B | 2026-12-24 |
| Jetson AGX Thor | 110 | Qwen4-35B-A3B Q8_0, Nemotron-Labs Cascade-3 30B-A3B | 2026-12-24 |
| Jetson AGX Orin 32 GB | 87 | Qwen4-35B-A3B UD-Q4_K_XL | 2026-12-24 |

### Upgrade notes

- **Stores:** a store opened by 0.1.3 is not opened by an earlier version. Keep a copy of the store folder if you may go back.
- **Mistral 5 Flash Preview:** the first start writes a new weight image, and its stored sessions are computed again from
  their token log.
- **Answers** to long prompts can be worded differently than with 0.1.2 (see the changes above).
- Rebuild per device as before (`-DQML_SM=86`, `87`, `89`, `90`, `100` or `110`).

### Install

See [docs/manual/install.md](docs/manual/install.md). Build with the `QML_SM` of your GPU
(`86`, `87`, `89`, `90`, `100` or `110`).

## 0.1.2 — Mistral 5 and Amazon Ergo 1.1T on two B200, MoE experts from SSD on a 10 GB RTX 3080

QML Engine is a stateful LLM / VLM serving engine in C++ and CUDA: conversations keep their KV cache across restarts,
long-term conversation memory reaches beyond the context window, MoE experts live in host RAM or on SSD, and tenants
and users are isolated. This release adds two very large MoE models on two B200 (or two H200), runs 35B MoE models on
a 10 GB RTX 3080 by reading experts from the model file, and restores stored KV for Qwen4 sessions after a restart.

### Highlights

- **Mistral 5 Flash Preview 422B** (`mistral5`, text) on two B200 or two H200: tekken tokenizer and chat format,
  gated delta product layers, three-lane residual, latent MoE with clamped ReLU^2. Two B200 with `--image-dtype q8_0`:
  9.7-9.9 ms/token for one user, 298 tokens/s for 8 users with `--batch-invariant off`. Two H200: 14.8 ms/token,
  8 users 47.0 ms a step (needs `--prefill-batch 1024`).
- **Amazon Ergo 1.1T on two B200:** one user 24.67 -> 23.73 ms/token (42 tokens/s) with the same answers: Q, K and V
  in one launch, the norms and residual blends in one launch, ReLU^2 in the shared expert's up projection.
  `--image-dtype q8_0` now also applies to a BF16 model: the dense matrices become Q8_0 at load, 19.6-20.0 ms/token
  (50 tokens/s), 4 users 47-50 tokens/s; the answers differ from BF16, so it is off by default (compute capability 10 only).
- **RTX 3080 10 GB with 16 GB of host memory:** with `--expert-host hybrid` the experts that fit neither the GPU cache
  nor the host budget stay in the model file and are copied in as needed. Qwen4-35B-A3B UD-Q4_K_XL one user
  65.5 ms/token English, 40.3 ms/token Korean (SATA SSD); Qwen3-30B-A3B Q4_K_M 48.4 / 25.7 ms/token.
- **Stored KV for Qwen4:** the stored state now holds the per-layer n-gram embedding histories, so a Qwen4 session
  continues from its stored KV after a restart instead of being computed again. Stored KV is also captured and restored
  for a model split over GPUs (`--gpus N`).
- **GGUF:** the n-gram table in IQ4_NL is read, so the current Hugging Face Qwen4-35B-A3B UD-Q4_K_XL files start.
- **Jetson AGX Thor:** Q6_K expert down rows staged at their own offsets (17.49 -> 16.6 ms/token, the same bits); the
  shared expert added inside the hyper-connection mix (40 launches fewer a token); DeepSeek-V4.1-Flash long prompts
  run their (token, expert) pairs in expert order (4,968-token first token 146.8 -> 133.9 s, the same output).
- **Web UI skills:** Agent Skills folders (`SKILL.md`) registered per tenant or user; the enabled skills go into the
  first request of a new chat and into scheduled tasks. Scripts inside a skill are never run.
- **Documents:** the README shows the measured results of conversation memory (TAWT and RIG) with their conditions;
  `docs/index.md` is the front page for GitHub Pages.

### Fixes

- `--ctx 16384` with `--expert-host` no longer returns HTTP 500 late in long chats (640 MiB more GPU memory kept free
  when the context is longer than one prefill pass).
- TAWT cuts the history of a session restored by recomputation instead of failing with "context full" (HTTP 400).
- A `session_id` session keeps its own system text when the tools of a request change.
- Shared kernels widened for Mistral 5 give the same results for the existing models.

### Tested devices

Each device built this release's code from a fresh folder and ran the checks of 0.1.1: build, unit tests, the same
fixed requests as the previous build on the same day (identical answers) and their speed, a 14-turn conversation past
the context (TAWT), 12 users on 4 slots (no answer holds another user's code), session encryption, and access control.

| Device | `QML_SM` | Model | Result |
|---|---|---|---|
| 2 x B200 | 100 | Qwen4-35B-A3B BF16, Amazon Ergo 1.1T, Mistral 5 Flash Preview | pass |
| 2 x H200 | 90 | Qwen4-35B-A3B BF16 | pass |
| RTX A6000 | 86 | Qwen4-35B-A3B Q8_0 | pass |
| RTX 4090 | 89 | Qwen4-35B-A3B Q8_0 (experts in host memory), web UI | pass |
| Jetson AGX Thor | 110 | Qwen4-35B-A3B Q8_0 | pass |
| RTX 3080 10 GB | 86 | Qwen4-35B-A3B, Qwen3-30B-A3B GGUF (experts read from the model file) | pass |

### Upgrade notes

- **Stored sessions:** Qwen4 sessions stored by 0.1.1 hold no n-gram histories; they are computed again once from their
  token log, without error, and stored with the new state from then on. Other stored formats are unchanged.
- **New behaviour of existing options:** `--image-dtype q8_0` on a BF16 model (compute capability 10; other GPUs keep
  BF16 with a warning); `--expert-host hybrid` reads experts from the model file when the host budget is full.
- No API changes. Rebuild per device as in 0.1.1 (`-DQML_SM=86`, `87`, `89`, `90`, `100` or `110`).

### Known limits

- Mistral 5 Flash Preview: no sparse-attention indexer yet (every row is attended to), no multi-token prediction,
  no image input.
- Amazon Ergo with `--image-dtype q8_0`: the answers differ from BF16 (on 6 prompts the top token matched at 167 of 173
  positions before the first difference).

### Install

See [docs/manual/install.md](docs/manual/install.md). Build with the `QML_SM` of your GPU
(`86`, `87`, `89`, `90`, `100` or `110`).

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
