---
number: 0002
title: "MLX models: a folder is a model, and the port knows which formats it reads"
type: decision
status: Approved
date: 2026-12-03
amends: [0001]
needs: [0001]
---
# ADR 0002: MLX models: a folder is a model, and the port knows which formats it reads

## Context

[ADR 0001](0001-recipebook-product.md) reads GGUF files, which llama.cpp and Ollama use. MLX is the third engine the project supports, and it does not use GGUF: a model is a folder with `config.json`, one or more `*.safetensors` files and the tokenizer's files. ADR 0001 makes publishing wait for an adapter for it.

Facts found by reading a small MLX model (`mlx-community/Qwen3-0.6B-4bit`, revision `73e3e38d981303bc594367cd910ea6eb48349da8`) and running it with `mlx-lm` 0.29.1 on `mlx` 0.29.3:

- `config.json` gives `model_type`, `num_hidden_layers`, `num_key_value_heads`, `head_dim`, `max_position_embeddings`, `sliding_window` and `use_sliding_window`.
- MLX's default cache stores the model's own type (here 16-bit): after a prompt of 1, 100 and 1,000 tokens it held 114,688 bytes for each token. That is 28 layers × 8 heads × 128 values × 2 (keys and values) × 2 bytes, the rule ADR 0001 already uses.
- MLX can also quantize its cache, but with its own block layout (a group size, and a scale and a bias for each group). Those sizes are not llama.cpp's `q8_0` and `q4_0`.
- The weights are in one or more files, and `model.safetensors.index.json` only lists which file holds which tensor.

Four questions follow: what identifies a folder, how the core finds which adapter reads a path, what a cache type means for a format, and which MLX architectures are understood.

## Decision

### Identity of a folder

- **A model folder is identified by the SHA-256 of a manifest:** for `config.json` and for each `*.safetensors` file, sorted by name, one line `<name>\t<SHA-256 of the file>\n`. The index file and the tokenizer's files are left out: they do not change what the model is, or its speed.
- **A folder with no `config.json`, or with no `*.safetensors` file,** is not an MLX model.
- **The size of a model** is the total size of the same files.
- **The stamp** of a folder is its real path, the total size, and the newest modification time of those files, so a changed file makes the identity be worked out again.

### Which adapter reads a path

- **`ModelFile` gets one more call, `accepts`,** which says, cheaply and without reading the weights, whether a path is in this adapter's format: a GGUF adapter checks the four magic bytes, an MLX adapter checks for a folder with a `config.json`. It amends ADR 0001's port.
- **The core has a `Formats` value that holds adapters in an order and is itself a `ModelFile`.** For a path it uses the first adapter that accepts it, and a path that none accepts is `unsupported_format`. The product that composes recipebook chooses the adapters and their order. The command lists GGUF, then MLX.

### What a format says about a cache type

- **A structure says which cache types its numbers hold for.** GGUF files: `f16`, `q8_0` and `q4_0`. MLX folders: `f16` only, which is MLX's default cache in the model's 16-bit type. For another cache type the cache fact is absent, not estimated.
- **The condition `cache_type`** keeps its three values. An MLX quantized cache gets its own values, with its own ADR, when a product needs it and the sizes are checked against MLX.

### Which MLX architectures are understood

- **Dense:** a `config.json` with `num_hidden_layers`, `num_key_value_heads` and `max_position_embeddings`, where `head_dim` is given or is `hidden_size` divided by `num_attention_heads`. Every layer has a cache.
- **Not understood, so the layers are absent:** a sliding window (`sliding_window` that is set while `use_sliding_window` is not false), a `layer_types` list, a linear-attention or state-space key, or a compressed cache (`kv_lora_rank`). The facts that need the layers are then absent, as for GGUF.
- **A hybrid MLX model** is not understood until its recurrent state has been checked against MLX, and then it gets its own ADR.
- **The experts** are `num_experts`, `num_local_experts` or `n_routed_experts`, when one is above zero.
- **The licence** is absent: `config.json` does not name one.
- **Untrusted input.** `config.json` is read with a limit of 1 MiB and a depth of 8, every number is checked against the same bounds as a GGUF header's, and the header of a safetensors file is not read at all.

### Crate

- **`recipebook-mlx`** is the adapter, named under organisation ADR 0001. It depends on `recipebook` and on a SHA-256 and a JSON library. The command's dependency rule gets it, and the consumer crate keeps none.

### Concurrent writers

- **ADR 0001's open question on concurrent `record` calls** is settled by what `recipebook-fs` does: each change is read, changed and written under an exclusive lock on one file, and a write is a rename of a finished copy. The adapter's README says so.

### Criteria

- **Behaviour:**
  - The cache per token of the small model above equals what `mlx-lm` holds, 114,688 bytes, and its identity matches the pinned SHA-256 of each file. This test needs a downloaded model, so it is ignored by default, pinned by revision and SHA-256, and runs in the 30-minute group.
  - The adapter passes the `ModelFile` contract, including `accepts`, and a mutation-fuzz test of `config.json` shows no panic.
  - The command shows an MLX folder and a GGUF file with the same output shape.
- **Compatibility:** the adapter is built and linted on Linux and Windows as the project names. ADR 0001's publish criterion that MLX be served is then met for dense models.

## Consequences

**Positive**
- All three engines are served: llama.cpp and Ollama through GGUF, and MLX through its folder.
- A new model format is one adapter, and the composing product chooses which.
- A fact is absent where a format's numbers do not hold, and never a wrong one.

**Negative**
- Hashing a folder reads every weight file once, as a GGUF file is read.
- An MLX quantized cache has no fact until its own ADR.
- Hybrid and sliding-window MLX models have no cache fact for now.
- The port has one more call, so every adapter and fake has it.

## Alternatives considered

- **Hash only the weights.** A change to `config.json`, such as the quantization settings, would keep the identity of a different model. Rejected.
- **Hash every file in the folder.** The tokenizer's files change between downloads of one model and would change its identity. Rejected.
- **Pick the adapter in the command.** Which format a path is in is a decision another product needs too, so the command would hold logic it must not. Rejected.
- **Try each adapter and use the first that does not refuse.** Needs each adapter to read the weights' header before it can refuse, and a refusal and a damaged file look alike. Rejected for a cheap `accepts`.
- **Give MLX's cache the names `q8_0` and `q4_0`.** The sizes differ, so a fact under that name would be wrong. Rejected.

## Open questions

- **Quantized MLX caches:** their cache types and sizes, decided with the first product that runs one.
- **Hybrid MLX models:** their recurrent state, decided when a model of that shape is checked against MLX.
