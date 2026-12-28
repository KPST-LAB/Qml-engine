<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# QMLV-STUDIO

QMLV-STUDIO is a video production tool built on qml-engine (a separate project). It takes a script to a finished video
in steps — script, scenes, elements (characters, places, props), videos, review, export. A language model served by
qml-engine acts as the director, and a qml-engine generation server makes the videos, pictures and music.

## 1. How it uses the engine

| Part | Engine | API |
|---|---|---|
| Director: script, scenes, prompts, review of each scene | a chat server (for example Qwen4-35B-A3B on an RTX 4090) | `/v1/chat/completions` ([api.md](api.md)) |
| Videos with sound (MiniMax-H3) | a video model server (for example one H200) | OpenAI Videos API ([generation.md](generation.md) section 3) |
| Pictures of characters and places (Qwen-Image-2512) | the same server, `--image-model` | OpenAI Images API ([generation.md](generation.md) section 7) |
| Background music and songs (ACE-Step 1.5) | the same server, or the director's own server, `--music-model` | music jobs ([generation.md](generation.md) section 8) |
| State of the engines | both servers | `GET /v1/qml/monitor`, `GET /v1/models` |

## 2. Steps

| Step | What happens |
|---|---|
| Projects | A project holds one video: its script, settings and every generated file |
| Script | The story settings (length, style, language) and the script, written or drafted by the director |
| Scenes | The script split into scenes, each with a prompt the director writes |
| Elements | Characters, places and props with fixed descriptions and reference pictures, so they look the same in every scene |
| Music | Background music from a description, or a song: the director writes the title, the style and the lyrics, which can be edited before the song is made |
| Videos | Each scene made as a video with sound; jobs show their stage and step and can be cancelled |
| Review | The director checks each scene against its narration and its frames; a scene can be made again |
| Edit and export | Scenes in order with the preview and the render queue; the finished video exported as MP4 |

## 3. Screens

| Projects | Script and story settings |
|---|---|
| ![QMLV-STUDIO projects](../../media/qmlv-studio-projects.jpg) | ![QMLV-STUDIO script](../../media/qmlv-studio-script.jpg) |

| Elements (characters with fixed descriptions) | Editing (a scene playing in the preview, the render queue) |
|---|---|
| ![QMLV-STUDIO elements](../../media/qmlv-studio-elements.jpg) | ![QMLV-STUDIO editing](../../media/qmlv-studio-edit.jpg) |

| Flow (the project as nodes: inputs, the director, generation, review, output) | Review (narration match and frame checks per scene) |
|---|---|
| ![QMLV-STUDIO flow](../../media/qmlv-studio-flow.jpg) | ![QMLV-STUDIO review](../../media/qmlv-studio-review.jpg) |

A video made in QMLV-STUDIO: a humpback whale breaching in the open Pacific, 10 s
([MP4 with sound](../../media/qml-gen-video-whale.mp4)).

![MiniMax-H3 whale video](../../media/qml-gen-video-whale.webp)
