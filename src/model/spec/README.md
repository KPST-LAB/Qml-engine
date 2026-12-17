# Model spec files

One architecture is one JSON file. The code that reads them is `model/qml_model_spec.{h,cpp}`.

- The files in this folder go into the binary at build time. When a file changes, CMake runs again and the file goes in again.
- At run time the files of `qml_serve --model-spec-dir DIR` (or `QML_MODEL_SPEC_DIR`) are added. A file with the same `arch` replaces the built-in one.
- If any spec cannot be read, no model is opened. The error names the file and the reason.
  - Examples of specs that cannot be read: an unknown member, transform, operation, value or tensor name; two specs that claim the same name.

## Adding a model

| Case | What to do |
|---|---|
| Same computation as an existing architecture, only the names differ | One file that inherits that spec with `base` and states only `match` |
| A combination of existing blocks | One file: `exec` (block choice), GGUF / HF hparam rules, HF tensor names |
| A new transform or hook is needed | Add one named transform in the code; the spec uses that name |
| A new operation (new attention, new recurrent layer) | A layer function in the executor, `exec.layer` in the spec |

## Format

| Member | Meaning |
|---|---|
| `arch` | Spec name. Known names such as `llama` and `qwen3` have a `qml_arch_t` value |
| `base` | The spec to inherit. Everything except `match` is taken over; the values of this file override it |
| `note` | Description. Not used by the engine |
| `match.gguf` / `match.hf` | The GGUF `general.architecture` value / the `architectures[0]` value of the HF `config.json` |
| `exec` | `layer` (std / mla / g4; std uses a fused `attn_qkv`, an `ffn_up` of 2 × `n_ff` without a gate, and the LongRoPE factor tensor when the tensor exists), `act` / `moe_act` (silu / gelu / oai), `moe` (none / always / when_experts), and the true / false values `embd_scale`, `q_gate`, `qk_norm`, `v_norm`, `qkv_bias`, `post_norms`, `sinks`, `ffn_norm_from_post`, `swa`, `recurrent`. `shared_expert` (none / plain / sigmoid_gate: added to the expert sum as is / multiplied by sigmoid(x · `ffn_gate_inp_shexp`) and added; read by the engine's own path). Without it the executor does not run the model |
| `rope` | `norm` / `neox` (the RoPE pair layout stored in GGUF), `mrope` (the sectioned M-RoPE of Qwen2-VL: t, h, w sections on `neox` pairs), `thw` (SenseNova U1: the first half of a head is `neox` pairs of the t position, each quarter of the second half the h and w positions with `rope_freq_base_hw`; the two halves of a head are normalized separately) |
| `hparams.gguf` / `hparams.hf` | A list of rules applied after the common keys (`{arch}.embedding_length`, `hidden_size` and others) |
| `hooks.gguf` | What rules cannot express: `gemma4`, `deepseek2` |
| `tensors.hf_names` | HF per-layer name → GGUF per-layer name (`post_attention_layernorm.weight` → `post_attention_norm.weight`) |
| `tensors.permute_qk`, `tensors.norm_add_one` | HF Q / K rows reordered to the GGUF conversion order; norms stored as w + 1 |
| `tensors.hf_xforms` | `qwen35_linear_attn`, `llama3_rope_freqs`, `longrope_factors` (the config's `long_factor` / `short_factor` as two tensors), `qwen3vlmoe_experts` (reads checkpoints whose expert tensors are stored as [n_expert, input, output] by column) |
| `tokenizer` | `hf_vocab` (bpe / spm), `hf_pre` (pre-tokenizer family), `hf_pre_min_vocab`, `hf_tie_default`, `hf_vocab_text_config` (spm: `text_config.vocab_size` also counts as the vocabulary size, OpenVLA) |

Rules are applied in the order they are written.

| Member | Meaning |
|---|---|
| `set` | A `qml_hparams_t` field |
| `key` | One key or a list; the first one present is used. In GGUF `{arch}` is the architecture name. In HF `a.b` is b of object a |
| `scope` | HF: when this object exists, the key is looked up inside it. `^key` is looked up at the top level (Qwen3.5 `rope_parameters`) |
| `default` | Used when the key is absent: a number, `@field` or an array of numbers. Without a key this value is always used (`op` is applied too) |
| `value` / `copy` | A constant (a number or `softmax` / `softmax_weight` / `sigmoid`) / the value of another field |
| `op` | `inv_sqrt`, `mul:@field`, `first_index_plus1:TEXT` (the first position in a string array + 1), `reduce_by` (field − value), `array4`, `gemma3_query_scale`, `longrope_attn_factor` (Phi-3: √(1 + ln(n_ctx_train / n_ctx_orig_yarn) / ln(n_ctx_orig_yarn)), no key) |
| `zero_unless` | When that field is 0, this field is 0 too |

The parts that affect HF conversion (`tensors`, `tokenizer`, `hparams.hf`) are part of the model fingerprint. Changing them rebuilds the weight image.
