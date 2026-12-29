<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# Video, image and music generation

How `qml_serve` makes videos (with sound for MiniMax-H3), pictures and music. Videos come from a video model folder and are
requested through OpenAI's Videos API. A video server can hold an image model folder (Qwen-Image, OpenAI's Images API) and a
music model folder (ACE-Step 1.5, jobs like the videos') beside it (sections 7 and 8). Pictures also come from a language model
that has its own image generation layers, made by the server tool `image__create` (section 6).

Starting the server in general: [install.md](install.md). Model files and conversion: [convert.md](convert.md). The other
API paths: [api.md](api.md). Several GPUs: [multi-gpu.md](multi-gpu.md).

## 1. Supported models

| Model | Output | How it is served |
|---|---|---|
| MiniMax-H3 (the diffusers release) | Video with sound: from text, from a first and / or last frame, or from reference images | `qml_serve --model DIR` (video model server) |
| Wan2.2 T2V-A14B | Video from text (no sound) | `qml_serve --model DIR` (video model server) |
| Qwen-Image, Qwen-Image-2512 (the diffusers release) | Pictures from text | `--image-model DIR` on a video model server (section 7) |
| ACE-Step 1.5 base (or turbo) | Music from text, songs with lyrics, 48 kHz stereo | `--music-model DIR` on a video or language model server (section 8) |
| SenseNova U1.5 | Pictures, made on the model's own generation layers | `qml_serve --model HF_DIR --image-gen on` (chat server with the tool `image__create`) |

Not supported: SenseNova U1 image generation (its per-token head is not implemented), video edits, extensions,
characters and remixes.

## 2. Video model server

### 2.1 Start

```bash
qml_serve --model /data/models/MiniMax-H3 --port 8080
qml_serve --model /data/models/Wan2.2-T2V-A14B --port 8080 --api-key-file /data/keys/api.keys
```

- The server recognizes a video model folder by its contents (table below). It then runs this model only: no language
  model, no session store. `--store` is not needed.
- The server answers `/health`, `GET /v1/models` (one entry, the model's name), the documents and `/v1/videos`.
  Every other path is 404.
- There are no video-specific options. The folder and the machine decide the sampler, the steps and the GPUs.
- Common options still apply: `--host`, `--port`, `--api-key-file`, `--auth` and the other identity options,
  `--max-body-mb` (raise it for reference images and keyframes; the default is 4 MiB), `--log-file`.
- The model is loaded before the port opens. The log line `video ... loaded in N s` names the GPUs, the sampler, its
  steps and the largest video.

### 2.2 What the folder must hold

MiniMax-H3 (diffusers release):

| In the folder | Meaning |
|---|---|
| `transformer/` (`MiniMaxH3Transformer3DModel`), `text_encoder/`, `vae/`, `audio_vae/` | Required. Text and keyframe requests |
| `transformer_ref/` | Optional. Needed for reference images (`input_reference`) |
| `transformer_lora.safetensors` (+ `transformer_lora.json`) | Optional. A step-distilled LoRA, applied at run time. Its default steps come from `{"num_inference_steps": N}` in the JSON file, 9 without it |
| `transformer_ref_lora.safetensors` (+ `.json`) | Optional. The same for `transformer_ref/` |
| `scheduler/`, `audio_scheduler/scheduler_config.json` | Optional. The `shift` values (12 for video and 3 for audio without them) |

Wan2.2 T2V-A14B:

| In the folder | Meaning |
|---|---|
| `high_noise_model/`, `low_noise_model/` | Required. The two experts (official release layout: `config.json`, safetensors) |
| `text_encoder/`, `vae/` | The umT5 text encoder and the VAE (Diffusers release, safetensors) |
| `google/umt5-xxl/tokenizer.json` or `tokenizer/tokenizer.json` | The tokenizer |
| `high_noise_model.safetensors`, `low_noise_model.safetensors` | Optional. A step-distilled LoRA pair (as Wan2.2-Lightning ships it). It is merged at start. The experts can also be converted with the LoRA merged (`qml_convert --adapter`, see [convert.md](convert.md)) |

### 2.3 Sampler and GPUs

| Model | Sampler (default) | With a step-distilled LoRA | GPUs |
|---|---|---|---|
| MiniMax-H3 | Euler, 50 grid points, no guidance, video shift 12, audio shift 3 | The LoRA file's steps (9 grid points without `transformer_lora.json`) | Two GPUs that can reach each other: each pass split over both, the VAE every other clip. Else one GPU |
| Wan2.2 T2V-A14B | UniPC, 40 steps, guidance 4.0 / 3.0 with the negative prompt | Euler, 4 steps, shift 5, no guidance | Two GPUs that can reach each other: each pass (or each guidance branch) split over both, the VAE half of the height each. Else one GPU |

For MiniMax-H3, the layers of the text encoder and of the VAE stream from pinned host memory, so the host needs enough
RAM for them.

MiniMax-H3 keeps one transformer on the GPU at a time. A request with reference images needs `transformer_ref/`, the
others need `transformer/`. When the kind of request changes, the server swaps them, which takes about two minutes.

### 2.4 Tested devices

| Device | Video models |
|---|---|
| NVIDIA H200 (one GPU) | MiniMax-H3 |
| 2 x NVIDIA RTX A6000 (48 GB each) | Wan2.2 T2V-A14B, MiniMax-H3 |

No per-model GPU memory figure is published beyond these tested setups.

## 3. Videos API

### 3.1 Paths

| Method and path | Answer |
|---|---|
| `POST /v1/videos` | Creates a job and returns the Video object with `status: queued`. Body: JSON or `multipart/form-data` |
| `GET /v1/videos` | List: `{object: "list", data, first_id, last_id, has_more}`. Query: `after` (an id), `limit` (default 20, at most 100), `order` (`asc` or `desc`, default `desc`) |
| `GET /v1/videos/{id}` | The Video object (status and progress) |
| `GET /v1/videos/{id}/content` | The MP4 (`video/mp4`). `variant` may only be `video`. A job that is not completed answers 409 |
| `DELETE /v1/videos/{id}` | Removes a job and its file: `{id, object: "video.deleted", deleted: true}`. A job being made is cancelled: the answer comes at once, a MiniMax-H3 video stops at its next sampling step, and the id answers 404 |
| `.../edits`, `.../extensions`, `.../characters`, `/{id}/remix` | 400 |

Each job is visible to the user who created it, to a tenant administrator of its tenant, and to service and root
callers.

### 3.2 Request fields

OpenAI's fields:

| Field | Meaning |
|---|---|
| `prompt` | Required |
| `model` | Ignored: the server's model is used |
| `size` | `WIDTHxHEIGHT`. Default: MiniMax-H3 `1344x768`, Wan2.2 `832x480` |
| `seconds` | Length of the video (0 to 600 is parsed; the model limits below apply). Turned into frames at the model's frame rate and frame grid |
| `input_reference` | MiniMax-H3 with `transformer_ref/` only: a reference image as a multipart file part. Repeat the part for several images (up to 9), in the order the prompt names them (`Picture 1`, `Picture 2`, ...). JSON bodies cannot carry it. Wan2.2 answers 400 |

QML fields:

| Field | Meaning |
|---|---|
| `first_frame`, `last_frame` | MiniMax-H3: a keyframe image (PNG or JPEG) the video starts or ends on, as a multipart file part, one each. Not together with `input_reference` |

Fields of the same API in vLLM-Omni, also accepted:

| Field | Meaning |
|---|---|
| `negative_prompt` | Used by guided sampling only (Wan2.2 without LoRA). Empty: the release's negative prompt |
| `seed` | Seed of the initial noise. Without it a random seed is used (shown in the log) |
| `num_inference_steps` | Sampling steps, up to 100. MiniMax-H3 counts sigma grid points (passes + 1), 2 to 100 |
| `num_frames` | Frame count; takes precedence over `seconds` |
| `fps` | Frame rate of the MP4 (Wan2.2: default 16, up to 60; MiniMax-H3: 24 only) |
| `width`, `height` | Pixels (0 to 4096 parsed); `size` overrides them |

### 3.3 Limits per model

| Limit | MiniMax-H3 | Wan2.2 T2V-A14B |
|---|---|---|
| Width and height | Multiples of 32, at least 256 | Multiples of 16, at least 64 |
| Frame rate | 24 fps | 16 fps by default, up to 60 |
| Frame count | 17 n + 5 (rounded up), 5 to 15 seconds (124 to 345 frames) | 4 n + 1 (default 81 = 5 s at 16 fps; `seconds` goes to the nearest 4 n + 1) |
| Largest video | The rows of 1344 x 768 at 124 frames plus the text (on one GPU of 100 GB or more: at 243 frames, 10 s). A longer video needs a smaller size. `GET /v1/models` gives the server's values in each model's `limits` (`max_width`, `max_height`, `max_frames`, `max_rows`, `fps`, `default_steps`, `max_prompt_tokens`, `max_references`) | 32,760 patches: 832 x 480 or 480 x 832 at 81 frames |
| Prompt | Longer prompts are taken while the video leaves room (up to 8,192 text tokens) | |
| Reference images | Up to 9, PNG or JPEG, aspect ratio within 1:4 and 4:1. Short edge 2048, lowered by 32 until the rows fit | Not supported |

A request outside these limits answers 400 with the reason (for a too-large video, the row or patch count and the
maximum).

### 3.4 Examples

Text to video (JSON):

```bash
curl -s $URL/v1/videos -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"prompt": "A humpback whale breaching in the open sea at sunset", "size": "1344x768", "seconds": 5, "seed": 7}'
```

Keyframes (MiniMax-H3, multipart):

```bash
curl -s $URL/v1/videos -H "Authorization: Bearer $KEY" \
  -F prompt="The cat walks to the window and looks outside" \
  -F first_frame=@/data/in/start.png -F last_frame=@/data/in/end.png
```

Reference images (MiniMax-H3 with `transformer_ref/`):

```bash
curl -s $URL/v1/videos -H "Authorization: Bearer $KEY" \
  -F prompt="The dog from Picture 1 plays with the ball from Picture 2 in a park" \
  -F input_reference=@/data/in/dog.jpg -F input_reference=@/data/in/ball.png
```

Status and download:

```bash
curl -s $URL/v1/videos/video_0123... -H "Authorization: Bearer $KEY"
curl -s $URL/v1/videos/video_0123.../content -H "Authorization: Bearer $KEY" -o /data/out/video.mp4
```

## 4. Jobs, states and progress

- Job ids are `video_` followed by 32 hex digits.
- One worker makes the videos one at a time, in the order they came. Other jobs wait as `queued`.
- The Video object: `id`, `object: "video"`, `model`, `status`, `progress` (percent), `created_at`, `completed_at`
  (null until done), `expires_at` (null), `size`, `seconds`, `prompt`, `remixed_from_video_id` (null), `error`, and where the
  job is: `stage` (`queued`, `prepare`, `sampling`, `decode`, `encode`, `done`, `failed`), `step` and `steps` (the sampling
  pass and their count).

| `status` | Meaning |
|---|---|
| `queued` | Waiting for the worker. Can be deleted |
| `in_progress` | Being made. `progress` rises from 0 to 100 (10 to 80 over the sampling steps). `DELETE` cancels it |
| `completed` | The MP4 is ready at `/content` |
| `failed` | `error` is `{code: "generation_failed", message}` |

- Poll `GET /v1/videos/{id}` until `completed` or `failed`.
- Jobs and their files are kept in memory only. They are lost when the server stops.
- The server keeps the 64 most recent finished jobs. When a newer job finishes, the oldest finished one is removed.
  Download a video soon after it completes.
- The log line of a finished job gives the time of each stage (text, sampling, VAE, MP4).

## 5. Output format

| Item | Value |
|---|---|
| Container | MP4 (`video/mp4`) |
| Video | H.264, High profile, no B frames, constant quantizer |
| Encoder | The GPU's NVENC (driver library `libnvidia-encode.so.1`). On a GPU without NVENC (H200, H100) OpenH264 on the host (`libopenh264.so`), loaded at run time |
| Sound (MiniMax-H3) | AAC-LC, stereo, 32 kHz, in the same MP4. Needs a build with libavcodec |

On a GPU without NVENC, install OpenH264 (`libopenh264.so.8`, `.so.7` or `libopenh264.so` on the loader path). If
neither encoder loads, the job fails with both reasons in `error.message`.

## 6. Pictures on a model's own layers (SenseNova U1.5)

### 6.1 Start

```bash
qml_serve --model /data/models/SenseNova-U1.5-8B-MoT --store /data/qml-store --image-gen on
```

- `--image-gen on` adds the server tool `image__create`. It runs on the model's generation layers instead of an
  external image tool. The model must have those layers. The default is `off`.
- The server stays a normal chat server (with its session store, see [storage.md](storage.md)).
- With `--vision` and `--tool-images on`, the made picture is shown to the model in the next tool round, so it can check
  its own result.

### 6.2 Tool arguments

| Argument | Meaning |
|---|---|
| `prompt` | Required. A concrete English description: objects and their places, style, background, colors. Words in the picture only as short English labels in quotes. Cut at 2,000 bytes |
| `width`, `height` | Pixels, a multiple of 64 from 512 to 1536. Default 1024 |

The model's sampler is used: Euler, 50 steps, guidance 4.0. The seed is random and is given in the tool result
(`made a WxH image (seed N)`).

### 6.3 Calling it

- In a chat: the model calls `image__create` like any server tool, under the same tenant tool policy rules
  ([api.md](api.md)).
- Directly, without the chat model writing the prompt:

```bash
curl -s -X POST $URL/v1/qml/tools/image__create/call -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"arguments": {"prompt": "A red bicycle against a white wall, photo", "width": 1024, "height": 768}}'
```

The answer is `{name, content, is_error, ms, outputs}`. The tool goes through the tool gateway: without a tenant tool
policy it answers 403.

### 6.4 Output and resources

- The picture is a PNG. The server stores it as an attachment of the caller (of the chat, in a chat). `outputs` lists
  `{id, name, mime, bytes, url}`. Download it from `GET /v1/qml/attachments/{id}/content`.
- The file name is made from the first English words of the prompt and the time, for example
  `red-bicycle-against-a-white-wall-153012.png`.
- One picture uses two session slots of the server (the prompt and the empty prompt for guidance). Free slots are used
  first, then idle sessions are moved out (their state is stored). If two slots cannot be found, the call fails with
  `image generation: no two slots free of running requests`.
- Weights: SenseNova U1.5 8B has about 16.4 B parameters with both layer sets (about 33 GB in BF16).

## 7. Pictures from an image model folder (Qwen-Image)

```bash
qml_serve --model /data/models/MiniMax-H3 --image-model /data/models/Qwen-Image-2512 --port 8080
```

- The folder is the diffusers release (`model_index.json` names `QwenImagePipeline`; `transformer/`, `text_encoder/`, `vae/`).
  `text_encoder/` must hold `tokenizer.json`: the release has only `vocab.json` and `merges.txt` in `tokenizer/`; save it once
  with transformers (`AutoTokenizer.from_pretrained(".../tokenizer").save_pretrained(...)`) and copy `tokenizer.json`.
- `--image-model` is taken only with a video model folder as `--model`. The folder is opened at the first request (H200: 9 to
  20 s) and stays open (54 GB of GPU memory).
- `POST /v1/images/generations` (OpenAI's Images API form), JSON:

| Field | Value |
|---|---|
| `prompt` | Text, required |
| `model` | `qwen-image` (may be left out) |
| `size` | `WIDTHxHEIGHT`, multiples of 16, each side up to 2048; default `1024x1024` |
| `n` | 1 to 4 pictures, made with seed, seed + 1, ... |
| `seed` | Left out: random. The seed used is in the answer |
| `negative_prompt` | Left out: one space (the pipeline's default) |
| `num_inference_steps` | 1 to 200, default 50 |
| `response_format` | `b64_json` only |

- Answer: `{"created": ..., "data": [{"b64_json": "<PNG as base64>", "seed": 7}, ...]}`. The PNG is 8-bit RGB without
  compression (1024 x 1024: 3.1 MB). The request waits for its pictures (no job object).
- Videos, pictures and music are computed one at a time. A picture request that arrives while a video is being made or waits
  answers 503 with `Retry-After: 20`: send it again.
- H200: 1024 x 1024 at 50 steps about 20 s.

## 8. Music from a music model folder (ACE-Step 1.5)

```bash
qml_serve --model /data/models/MiniMax-H3 --music-model /data/models/ace-step --port 8080
```

- The folder holds `acestep-v15-base/` (or `acestep-v15-turbo/`), `Qwen3-Embedding-0.6B/` and `vae/` as the release names them.
  It is opened at the first job (about 3 s, 5 GB of GPU memory) and stays open.
- `--model` may also be a language model: one server writes the lyrics and sings them. The music model is then opened before the
  port opens, on the first GPU the language model's layers leave free (GPU 0 when there is none).
- An instrumental piece from a caption, or a song with `lyrics` (the release's text2music without its language-model planner).
- Jobs of the same form as the videos':

| Method and path | Answer |
|---|---|
| `POST /v1/audio/music` | Creates a job: the Music object with `status: queued` |
| `GET /v1/audio/music/{id}` | The Music object: `id` (`music_` + 32 hex digits), `object: "music"`, `model`, `status`, `progress`, `created_at`, `completed_at`, `seconds`, `seed`, `prompt`, `error` |
| `GET /v1/audio/music/{id}/content` | The WAV (`audio/wav`, 48 kHz stereo, 16-bit). 409 before it is completed. With `Range: bytes=FIRST-LAST` only that part (206) |
| `DELETE /v1/audio/music/{id}` | `{id, object: "music.deleted", deleted: true}`; a job being made stops at its next step |

| Field | Value |
|---|---|
| `prompt` | Text, required: instruments, tempo, dynamics; for a song also the voice |
| `lyrics` | The sung text, with section tags in brackets (`[Verse 1]`, `[Chorus]`, `[Bridge]` ...); at most 1,791 tokens. Left out: an instrumental piece |
| `vocal_language` | The language of the lyrics: `ko`, `en`, `ja` ... Left out: unknown |
| `model` | `ace-step-1.5` (may be left out) |
| `seconds` | 1 to 600, default 30 |
| `seed` | Left out: random |
| `num_inference_steps` | 1 to 200, default 50 |
| `response_format` | `wav` only |
| `task_type` | `text2music` (default), or `repaint`: a part of an earlier piece made new, or the piece made longer (section 8.3) |
| `src_audio`, `repainting_start`, `repainting_end` | With `repaint` only (section 8.3) |

- H200: 30 s of music at 50 steps about 5 s, 60 s about 12 s. B200: a song of 180 s in 72-78 s.

### 8.1 A song by the API

```bash
curl -s http://localhost:8080/v1/audio/music -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d '{
  "prompt": "warm Korean ballad, clear female voice, piano and strings, 80 BPM",
  "vocal_language": "ko", "seconds": 60,
  "lyrics": "[Verse 1]\n하얀 눈이 내리는 거리에\n너의 손을 잡고 걸었지\n\n[Chorus]\n첫눈 오는 날 너에게\n내 마음을 전할게"}'
curl -s http://localhost:8080/v1/audio/music/$ID -H "Authorization: Bearer $KEY"          # until "status": "completed"
curl -s http://localhost:8080/v1/audio/music/$ID/content -H "Authorization: Bearer $KEY" -o song.wav
```

`$ID` is the `id` of the first answer. Write the prompt in English and the lyrics in the language they are sung in.

### 8.2 Songs from a chat

The tool server `tools/mcp/music.py` lets a chat model write the lyrics and order the song; the answer carries the MP3, and the
web UI shows a player under it. The chat server and the music server may be one server or two on different machines:

```json
{"servers": [{"name": "music", "command": ["python3", "tools/mcp/music.py"], "timeout_s": 900,
  "env": {"QML_MUSIC_REMOTE_URL": "http://MUSIC_SERVER:8080", "QML_MUSIC_REMOTE_KEY_FILE": "/path/to/music.key"}}]}
```

Start the chat server with `--mcp-config` on this file and allow the tool `music` in the tenant's tool policy
([tools.md](tools.md)). QMLV-STUDIO uses the same API ([qmlv-studio.md](qmlv-studio.md)).

### 8.3 Continue a song, or make a part of it new

`task_type: "repaint"` makes the seconds `repainting_start` to `repainting_end` of an earlier piece new. The others are kept.

| Field | Value |
|---|---|
| `src_audio` | The WAV of an earlier job, as base64 or a `data:audio/wav;base64,` URL (start the server with a `--max-body-mb` that lets it in: 180 s of WAV are 46 MB as base64) |
| `repainting_start` | Seconds, default 0, at most the length of the earlier piece |
| `repainting_end` | Seconds, default the end of the earlier piece; past it the piece gets longer, up to 600 s |
| `prompt`, `lyrics`, `vocal_language` | Left out: those of the earlier piece. `lyrics` are the words of the whole new piece, not of the part alone |
| `seconds` | Not accepted: the length follows from the earlier piece and `repainting_end` |

- The WAV of every job carries what the model goes on from in a chunk of its own (`qmlM`) behind the samples: the piece's final
  latent, its seed, `prompt` and `lyrics`. Players skip it, but whoever gets the file can read the prompt and the words. A file
  without it (made before this version, elsewhere, or converted by another program) is refused with 400.
- The kept seconds stay the same except about half a second on each side of the new part, where both are mixed.
- To make a piece longer, start some seconds before its end: a song made to a fixed length ends there, and the new part then
  leads on from before that ending.
- 3 to 90 seconds at a time is what the model's documentation advises. The time is that of a new piece of the whole length.
- The words are not tied to seconds: when the part begins or ends inside a line, that line can be cut or run into the next.

In a chat the tool `music__edit` does this with the MP3 of an earlier answer, which carries the same data; the web UI has the
buttons "Make longer" and "Change a part" under each song.

## 9. Measurements and samples

The transformers, text encoders, VAEs and samplers of these models run on the engine's kernels; each part was compared
with the model's official implementation on the same inputs before the whole pipeline was.

| Model | Request | Against the official implementation | Time |
|---|---|---|---|
| MiniMax-H3 (video with sound from text, from a first / last frame, or from reference images) | 960 x 544, 5 s at 24 fps, 50 steps | transformer call: relative error 1.0% | H200: 112 s (1344 x 768: 320 s; up to 1344 x 768 at 10 s). 2 x RTX A6000: 353 s, 62 s with the 8-step LoRA |
| Wan2.2 T2V-A14B (video from text) | 832 x 480, 81 frames | | 2 x RTX A6000: 1,258 s at 40 steps, 45 s with the 4-step LoRA |
| Qwen-Image-2512 (picture from text) | 1024 x 1024, 50 steps | transformer call 0.4%; the picture from the same noise: PSNR 30.8 dB | H200: 20 s (sampling 19.5 s; official pipeline 17.7 s) |
| ACE-Step 1.5 base (songs with lyrics, instrumental music) | 30 s, 48 kHz stereo, 50 steps | transformer call 1.0%; latent after the first step 0.2% (instrumental) | H200: 5.1 s (official 3.2 s). B200: a song of 180 s in 72-78 s |

Tested on one H200 with the three models open together (101 GB of GPU memory idle, 111 GB at most during a
1344 x 768 video of 10 s): 27 API checks (keys, model list and limits, pictures, music jobs, video stage and cancel) and the
engine's unit tests passed. Not there yet: picture editing.

Samples made by the engine on H200 (MiniMax-H3 video frames; Qwen-Image-2512 pictures):

| Video from text ([MP4 with sound](../../media/qml-gen-video-minimax-h3.mp4)) | Video from text in QMLV-STUDIO, 10 s ([MP4 with sound](../../media/qml-gen-video-whale.mp4)) |
|---|---|
| ![MiniMax-H3 video frame](../../media/qml-gen-video-minimax-h3.jpg) | ![MiniMax-H3 whale video](../../media/qml-gen-video-whale.webp) |

| Picture from text (1344 x 768) | Character sheet (1024 x 1024) |
|---|---|
| ![Qwen-Image picture](../../media/qml-gen-image-qwen-image.jpg) | ![Qwen-Image character sheet](../../media/qml-gen-image-character-sheet.jpg) |

A production tool on these APIs: [qmlv-studio.md](qmlv-studio.md).
