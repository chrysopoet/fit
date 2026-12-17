# recipebook-mlx

The adapter of `ModelFile` for MLX model folders. It holds no decision: what a structure means is the core's.

## What a model is

A folder with a `config.json` and at least one `*.safetensors` file. Links are followed, so a folder made of links into a download cache works. The tokenizer's files and the weights' index are not read.

## What it does

- **`accepts`:** a folder that has a `config.json`. A file is not an MLX model.
- **`identify`:** the SHA-256 of a manifest: one line `<name>\t<SHA-256 of the file>\n` for `config.json` and for each weight file, sorted by name. A change to the config, a weight or a weight file's name changes the identity; the tokenizer does not.
- **`stamp`:** the real path, the total size of the config and the weights, and the newest modification time among them and the template's files, so a changed template is read again. The identity does not follow the template.
- **`read`:** the same total size, and the structure from `config.json`.
- **`reader`:** `READER`, this reader and its version. Its number is raised with any change to what `read` gives, so facts an older reader kept are read again.

## What it reads

`model_type`, `num_hidden_layers` and `max_position_embeddings` are needed. A model that also reads images keeps its language model's settings under `text_config`; they are read from there, and `model_type` is the folder's own. The cache is dense: every layer keeps keys and values, from `num_key_value_heads` (else `num_attention_heads`) and `head_dim` (else `hidden_size` over `num_attention_heads`). An experts key above zero (`num_experts`, `num_local_experts`, `n_routed_experts`) makes a mixture of experts. A config names no licence.

The chat template is `chat_template.jinja` when the folder has one, else `chat_template` in `tokenizer_config.json` (a string, or a list of named templates searched as one text; a template named `tool_use` says the model handles tools). The core says what it says. A missing file, a file over the limit (1 MiB for the template, 16 MiB for the config) or one that is not JSON gives no template facts and is not an error. The folder does not say whether it is an embedding model.

The cache figure holds for `f16` only, MLX's default cache in the model's 16-bit type: for another cache type the cache fact is absent. It equals what `mlx-lm` holds for the keys and values of a real model.

**The vocabulary's size and the hidden size** are `vocab_size` and `hidden_size`, under `text_config` when the config has one. A value that is not a whole number in range is absent, not guessed ([ADR t6fn](../../docs/adr/2026-12-03-203009-t6fn-chat-template-embedding-vocabulary-and-hidden-size-facts.md)).

**A hybrid model** of gated delta networks between attention layers (a config with `linear_conv_kernel_dim`, `linear_num_key_heads`, `linear_key_head_dim`, `linear_num_value_heads` and `linear_value_head_dim`) has its attention layers from `layer_types`, or else every `full_attention_interval`-th layer. Each other layer keeps a convolution state of `(kernel − 1) × (2 × key heads × key size + value heads × value size)` values in the model's 16-bit type, and a recurrent state of `value heads × value size × key size` 32-bit floats, as `mlx-lm` keeps them ([ADR m9vb](../../docs/adr/2026-12-03-203009-m9vb-mlx-model-folders-and-the-formats-they-read.md)). A key that is missing or unusable gives no layers.

Any other sliding window, layer list, compressed cache, or linear-attention or state-space key means the cache is not the plain one: the layers are absent, and so are the facts that need them.

## What it refuses

| Input | Error |
|---|---|
| A folder without a `config.json` or a weight file, a config that is not a JSON object or lacks a needed key, a name that is not UTF-8 | `unsupported_format` |
| A config over 1 MiB or nested deeper than 8, or more than 4,096 weight files | `header_over_limit` |
| A path that cannot be looked at | `unreadable_file` |

## Tests

| Test | Group |
|---|---|
| Unit, contract and mutation-fuzz tests, with folders built in a temporary directory | 5 minutes |
| `tests/real_models.rs`: the cache of a real model equals what MLX holds, and its identity is pinned | 30 minutes, opt-in |

The real-model test is `#[ignore]`d and pinned by SHA-256. Its top says which files to download. Run it with the folder, and with a Python that has `mlx-lm` to check the figure against MLX itself:

```sh
RECIPEBOOK_MLX_MODEL=/path/to/folder RECIPEBOOK_MLX_PYTHON=/path/to/python \
  cargo test -p recipebook-mlx --test real_models -- --ignored
```

## Decided by

[ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md), [ADR m9vb](../../docs/adr/2026-12-03-203009-m9vb-mlx-model-folders-and-the-formats-they-read.md) and [ADR t6fn](../../docs/adr/2026-12-03-203009-t6fn-chat-template-embedding-vocabulary-and-hidden-size-facts.md).
