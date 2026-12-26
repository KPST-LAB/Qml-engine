<!--
SPDX-License-Identifier: AGPL-3.0-only
Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
-->
# qml-engine manuals

How to build, run and use qml-engine, one document a feature. The full API reference is the OpenAPI file
[../qml-openapi.yaml](../qml-openapi.yaml).

| Document | What it covers |
|---|---|
| [install.md](install.md) | **Start here.** Step by step from a new machine to a working server (build, model, keys, tools, web UI); requirements and host memory; every option of `qml_serve`, environment variables, `qml_cli`, example command lines |
| [convert.md](convert.md) | Model files: GGUF, Hugging Face folders and their weight images, `qml_convert`, DeepSeek-V4.1's expert store |
| [multi-gpu.md](multi-gpu.md) | Models larger than GPU memory and several GPUs: `--gpus`, `--expert-host`, `--expert-peer`, CPU expert workers |
| [api.md](api.md) | Using the server from OpenAI clients: chat, streaming, tools, images, generation endpoints, engine headers |
| [db-interface.md](db-interface.md) | Asking the engine from SQL through its own database, beside or in place of HTTP |
| [accounts.md](accounts.md) | API keys, tenants, gateway authentication, administrator and tenant roles |
| [web-ui.md](web-ui.md) | The engine's web UI: install, sign-up and approval, personal API keys, administrator screens |
| [tools.md](tools.md) | Tool servers (MCP), their required programs, tool policy, approvals, remote MCP connections |
| [memory.md](memory.md) | Conversation memory: sessions, stored state, conversations longer than the context window (TAWT, RIG) |
| [generation.md](generation.md) | Image, video and music generation: models, how to start them, request APIs, limits |
| [qmlv-studio.md](qmlv-studio.md) | QMLV-STUDIO, the video production tool on the engine: steps, screens, the APIs it uses |
| [storage.md](storage.md) | What the server stores and where: session stores, stored KV precision, backups, deleting data |
| [security.md](security.md) | Access control, encryption of stored sessions, integrity and rollback detection, deleting data, how it was checked |
| [devices.md](devices.md) | The devices it is built and tested on: hardware, the build for each GPU generation, options that fit |

## Where to start

| You want to | Read |
|---|---|
| Run a model on one GPU and call it from an OpenAI client | [install.md](install.md) section 1, [api.md](api.md) |
| Serve many users with accounts and personal keys | [accounts.md](accounts.md), [web-ui.md](web-ui.md) |
| Run a model larger than GPU memory | [convert.md](convert.md), [multi-gpu.md](multi-gpu.md) |
| Let the model call tools (weather, web search, documents) | [tools.md](tools.md) |
| Generate images, video or music | [generation.md](generation.md) |
| Keep stored conversations encrypted | [security.md](security.md), [storage.md](storage.md) |
| Pick options for your GPU | [devices.md](devices.md) |
