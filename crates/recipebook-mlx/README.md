# recipebook-mlx

The adapter of `ModelFile` for MLX model folders. It holds no decision: what a structure means is the core's.

## What a model is

A folder with a `config.json` and at least one `*.safetensors` file. Links are followed, so a folder made of links into a download cache works. The tokenizer's files and the weights' index are not read.

## What it does

- **`accepts`:** a folder that has a `config.json`. A file is not an MLX model.
- **`identify`:** the SHA-256 of a manifest: one line `<name>\t<SHA-256 of the file>\n` for `config.json` and for each weight file, sorted by name. A change to the config, a weight or a weight file's name changes the identity; the tokenizer does not.
- **`stamp`:** the real path, the total size of the config and the weights, and the newest modification time among them and the template's files, so a changed template is read again. The identity does not follow the template.
- **`read`:** the same total size, and the structure from `config.json`.

## What it reads

`model_type`, `num_hidden_layers` and `max_position_embeddings` are needed. The cache is dense: every layer keeps keys and values, from `num_key_value_heads` (else `num_attention_heads`) and `head_dim` (else `hidden_size` over `num_attention_heads`). An experts key above zero (`num_experts`, `num_local_experts`, `n_routed_experts`) makes a mixture of experts. A config names no licence.

The chat template is `chat_template.jinja` when the folder has one, else `chat_template` in `tokenizer_config.json` (a string, or a list of named templates searched as one text; a template named `tool_use` says the model handles tools). The core says what it says. A missing file, a file over the limit (1 MiB for the template, 16 MiB for the config) or one that is not JSON gives no template facts and is not an error. The folder does not say whether it is an embedding model.

The cache figure holds for `f16` only, MLX's default cache in the model's 16-bit type: for another cache type the cache fact is absent. It equals what `mlx-lm` holds for the keys and values of a real model.

A sliding window, a layer list, a compressed cache, or a linear-attention or state-space key means the cache is not the plain one: the layers are absent, and so are the facts that need them.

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

[ADR 0001](../../docs/adr/0001-recipebook-product.md), [ADR 0002](../../docs/adr/0002-mlx-models.md) and [ADR 0003](../../docs/adr/0003-chat-template-facts.md).
