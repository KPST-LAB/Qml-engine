# Chat format spec files

One chat format is one JSON file. The code that reads them is `model/tokenizer/qml_chat_spec.{h,cpp}`.

A chat format follows the model's template, not its architecture. It is therefore kept apart from the model spec (src/model/spec) and **chosen by vocabulary**. Of the formats whose `match.vocab` tokens the model has, the one with the lowest `priority` is used (when the model has a chat template, those tokens must also appear in the template text: SmolVLM has the ChatML tokens but writes `User:` … `<end_of_utterance>`, so it is not ChatML). When none matches, `derived` is used (turn pieces taken from the model's jinja template).

- The files in this folder go into the binary at build time. At run time the files of `qml_serve --chat-spec-dir DIR` (or `QML_CHAT_SPEC_DIR`) are added, and a file with the same `format` name replaces the built-in one.
- If any file cannot be read, no tokenizer uses a chat format. The error names the file and the reason.

## Adding a format

| Case | What to do |
|---|---|
| A format where only the head / tail differ per role (Zephyr, Vicuna family and others) | One file with `turns.style: pieces`. The result turn picks an existing component such as `user_text` |
| The tool format is the same as an existing one | Pick the names in `tools` / `calls` / `results` / `answer` / `forced_call` |
| A new tool syntax | Add one named component in the code; the spec uses that name |
| The model template handles tools as well | No file: `derived` is used |

## Members

| Member | Meaning |
|---|---|
| `format`, `note` | Name, description |
| `priority`, `match.vocab` | Selection order and the tokens required |
| `kind` | The kind the API reports: llama3 / chatml / gemma / harmony / jinja |
| `turns.style` | `pieces` (the values below), `harmony`, `derived` |
| `turns.system / user / assistant / tool` | `{ "head", "tail" }`. tool is the result turn (user when absent) |
| `turns.generation` | The generation prompt (the assistant head when absent) |
| `turns.eog`, `turns.trim` | End-of-turn text; `all` / `except_system` / `none` (the template's `\| trim`) |
| `turns.system_opens_user` | There is no system role, so the system text opens the first user turn (Gemma) |
| `system_text` | `plain` / `llama3_dates` / `harmony` / `deepseek41` (with thinking, the reasoning effort line goes before the system turn even without system text; with thinking off there is no line, and without text no turn) |
| `date_turn` | The notice turn after the date changes: `llama3` / `harmony` / `none` |
| `tools` | Tool definitions: `llama3_ipython` / `qwen` / `harmony_ts` / `ergo_json` / `dsml` / `template` / `none`. `ergo_json` (Amazon Ergo) also uses the template's default system text when there is no system text |
| `calls` | Earlier call turns: `llama3_params` / `qwen_tag` / `harmony_commentary` / `ergo_ctrl` / `dsml` / `template` / `none`. `ergo_ctrl` keeps the reasoning in the history and makes one tool turn per result (`results` is not used) |
| `results` | Result turns: `llama3_ipython` / `chatml_response` / `harmony_functions` / `user_text` / `dsml_result` / `template` / `none` |
| `user_prefix` | The tool list before the first user turn: `llama3` / `none` |
| `tools_probe` | Apply the template when the model template's tool format differs (Qwen3.5) |
| `think_from_template` | Take the text after the generation prompt for each enable_thinking setting from the template |
| `answer` | Answer parser: `harmony_channels` / `channel_or_tag` / `qwen_tag` / `llama3_json` / `ergo_ctrl` (JSON calls inside `<ctrl3>` … `<ctrl4>`) / `dsml` (the DeepSeek-V4.1 `<｜DSML｜ calls>` block) / `none` |
| `call_markers` | Tools are enabled only when one of these texts is in the template (derived) |
| `forced_call` | Grammar for a forced call: `tag_json` / `json_params` / `dsml` / `none` |
| `reasoning` | List of reasoning marker rules of the answer: `{ "contains", "style": think / channel / harmony, "open", "close" }`. The first rule whose `contains` is in the template is used (a rule without `contains` always holds, also for a model without a template: Mistral 5); otherwise the common rules (`<|channel|>` harmony, `<|channel>thought` channel, `</think>` think) |
