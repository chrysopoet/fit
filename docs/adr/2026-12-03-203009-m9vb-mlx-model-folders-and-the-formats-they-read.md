+++
id = "chrysopoet/recipebook/m9vb"
area = "data"
needs = ["chrysopoet/recipebook/r3kq"]

[[claim]]
id = "c1"
text = "Gemma 3 and Gemma 4 identify rotating caches and count shared KV buffers once, rejecting incomplete layouts."
check = "test crates/recipebook-mlx/tests/mlx.rs::gemma_rotates_local_caches_and_counts_shared_layers_once"

[[claim]]
id = "c2"
text = "Dense MLX affine caches include a scale and bias per 64 values within each head and stay unavailable for rotating or incomplete groups."
check = "test crates/recipebook-mlx/tests/mlx.rs::affine_groups_are_per_head_and_do_not_apply_to_rotating_or_partial_rows"
+++
# MLX model folders and the formats they read

## Context

[ADR r3kq](2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md) serves two engines. llama.cpp uses GGUF files. MLX does not: a model is a folder with `config.json`, one or more `*.safetensors` files and the tokenizer's files.

Facts found by reading MLX models and running them with `mlx-lm`:

- `config.json` gives `model_type`, `num_hidden_layers`, `num_key_value_heads`, `head_dim`, `max_position_embeddings`, `sliding_window` and `use_sliding_window`.
- MLX's default cache stores the model's own type (16-bit): for a small dense model it held 114,688 bytes for each token, which is layers × heads × head size × 2 (keys and values) × 2 bytes, the rule ADR r3kq uses.
- MLX can also quantize its cache, but with its own block layout (a group size, and a scale and a bias for each group). Those sizes are not llama.cpp's `q8_0` and `q4_0`.
- The weights are in one or more files, and `model.safetensors.index.json` only lists which file holds which tensor.
- **A model that also reads images** keeps its language model's settings under `text_config`, with `model_type` at the top.
- **A hybrid model** of gated delta networks between attention layers (for example `qwen3_5`, every fourth layer attention) gives `linear_conv_kernel_dim`, `linear_num_key_heads`, `linear_key_head_dim`, `linear_num_value_heads`, `linear_value_head_dim`, and `full_attention_interval` or `layer_types`. Checked against `mlx-lm`, its attention layers hold the usual cache per token, and each recurrent layer holds a convolution state in the model's 16-bit type and a recurrent state in 32-bit floats. llama.cpp keeps the same values, but its convolution state is 32-bit.

## Current State

### Identity of a folder

- **A model folder is identified by the SHA-256 of a manifest:** for `config.json` and for each `*.safetensors` file, sorted by name, one line `<name>\t<SHA-256 of the file>\n`. The index file and the tokenizer's files are left out: they do not change what the model is, or its speed.
- **A folder with no `config.json`, or with no `*.safetensors` file,** is not an MLX model.
- **The size of a model** is the total size of the same files.
- **The stamp** of a folder is its real path, the total size, and the newest modification time of those files, so a changed file makes the identity be worked out again. It also covers `tokenizer_config.json`, `chat_template.jinja` and `modules.json`. A newer metadata file refreshes the facts without changing the model identity.

### Which adapter reads a path

- **`ModelFile` has a call, `accepts`,** which says, cheaply and without reading the weights, whether a path is in this adapter's format: a GGUF adapter checks the four magic bytes, an MLX adapter checks for a folder with a `config.json`.
- **The core has a `Formats` value that holds adapters in an order and is itself a `ModelFile`.** For a path it uses the first adapter that accepts it, and a path that none accepts is `unsupported_format`. The product that composes recipebook chooses the adapters and their order. The command lists GGUF, then MLX.

### What a format says about a cache type

- **A structure says which cache types its numbers hold for.** GGUF files: `f16`, `q8_0` and `q4_0`. MLX folders default to `f16`. Plain dense layers with head widths divisible by 64 also support `mlx_q8_g64` and `mlx_q4_g64`.
- **The condition `cache_type`** distinguishes MLX affine groups from GGUF blocks. For each 64 values within a head, count 64 or 32 packed bytes plus two bytes each for scale and bias. A conversion can retain the original f16 array while allocating the new payload. See [runtime checks](../../measurements/affine/README.md).

### Which MLX architectures are understood

- **A config's language model is read from `text_config` when there is one;** `model_type` stays the folder's own. A `text_config` that is not an object is refused as `unsupported_format`.
- **Dense:** a config with `num_hidden_layers`, `num_key_value_heads` and `max_position_embeddings`, where `head_dim` is given or is `hidden_size` divided by `num_attention_heads`. Every layer has a cache.
- **A hybrid model of gated delta networks** is understood when its config has the five `linear_*` keys above. Its attention layers are those `layer_types` names `full_attention`, or else every `full_attention_interval`-th layer; the others are recurrent. A key that is missing or unusable, a `layer_types` of another length or with another name, or a sliding window gives no layers, so the facts that need them are absent.
- **A recurrent layer says how many bytes one value of its convolution state takes:** 4 for llama.cpp (GGUF), 2 for MLX, which keeps it in the model's 16-bit type. Its recurrent state is 32-bit in both. The core's `LayerKind::Recurrent` has `conv_value_bytes`; a stored layer without it is read as 4, the GGUF value.
- **Gemma 3 and 4** use explicit local head dimensions and a positive sliding window. Every interval ends in full attention. For Gemma 4, explicit layer types take precedence, global layers use the global width and may use a separate KV head count with tied keys and values. The shared suffix owns no additional KV buffers and must have preceding owners of both kinds. See [runtime checks](../../measurements/window/README.md).
- **Not understood, so the layers are absent:** another sliding window (`sliding_window` that is set while `use_sliding_window` is not false), a `layer_types` list that is not the hybrid's, other linear-attention or state-space keys, or a compressed cache (`kv_lora_rank`). The facts that need the layers are then absent, as for GGUF.
- **The experts** are `num_experts`, `num_local_experts` or `n_routed_experts`, when one is above zero.
- **The licence** is absent: `config.json` does not name one.
- **Untrusted input.** `config.json` is read with a limit of 1 MiB and a depth of 8, every number is checked against the same bounds as a GGUF header's, and the header of a safetensors file is not read at all.

### Crate

- **`recipebook-mlx`** is the adapter, named under organisation ADR kftc. It depends on `recipebook` and on a SHA-256 and a JSON library. The command's dependency test lists it, and the consumer crate does not depend on it.

### Concurrent writers

- **Concurrent `record` calls** are settled by what `recipebook-fs` does: each change is read, changed and written under an exclusive lock on one file, and a write is a rename of a finished copy. The adapter's README says so.

### Criteria

- **Behaviour:**
  - The cache per token of the small dense model above equals what `mlx-lm` holds, 114,688 bytes, and its identity matches the pinned SHA-256 of each file. The attention layers' cache and the recurrent state of a hybrid model equal what `mlx-lm` holds for it. These tests need a downloaded model, so they are ignored by default, pinned by revision and SHA-256, and run in the 30-minute group.
  - The adapter passes the `ModelFile` contract, including `accepts`, and a mutation-fuzz test of `config.json` shows no panic.
  - The command shows an MLX folder and a GGUF file with the same output shape.
- **Compatibility:** the adapter is built and linted on Linux and Windows as the project names. With it, MLX is served, as ADR r3kq's publish criterion asks.

## Consequences

**Positive**
- Both engines are served: llama.cpp through GGUF, and MLX through its folder, including multimodal conversions and hybrid models, with the cache and recurrent state equal to what MLX holds.
- A new model format is one adapter, and the composing product chooses which.
- A fact is absent where a format's numbers do not hold, and never a wrong one.
- The same model's recurrent state differs between engines by what each engine keeps, and each format says so.

**Negative**
- Hashing a folder reads every weight file once, as a GGUF file is read.
- MLX affine figures exclude other group sizes, rotating attention and recurrent layers.
- A sliding cache has no constant bytes per token. For supported Gemma layouts use the separate allocated slot counts.
- The port has one more call, so every adapter and fake has it.

## Alternatives considered

- **Hash only the weights.** A change to `config.json`, such as the quantization settings, would keep the identity of a different model. Rejected.
- **Hash every file in the folder.** The tokenizer's files change between downloads of one model and would change its identity. Rejected.
- **Pick the adapter in the command.** Which format a path is in is a decision another product needs too, so the command would hold logic it must not. Rejected.
- **Try each adapter and use the first that does not refuse.** Needs each adapter to read the weights' header before it can refuse, and a refusal and a damaged file look alike. Rejected for a cheap `accepts`.
- **Give MLX's cache the names `q8_0` and `q4_0`.** The sizes differ, so a fact under that name would be wrong. Rejected.
- **Count MLX's convolution state as 32-bit, as for GGUF.** Too much for the model, and wrong by a rule recipebook knows. Rejected.
- **Halve the convolution values in the MLX adapter.** It gives the right bytes with a wrong count. Rejected.
