# recipebook

recipebook tells you what is known about a model: its memory per token of cache, its context length and its measured speeds, each under the conditions it holds for.

Part of the [chrysopoet](https://github.com/chrysopoet) family.

Stage: incubating (the interface may still change).

## Why recipebook

- **Facts come from the model's file.** Size, architecture, context length and cache size are read from the file's header, without loading the model.
- **GGUF files and MLX model folders read alike.** Both kinds of model give the same facts, so a product does not need to know the format of a model.
- **Measured values keep their conditions.** Each measured value is kept with the engine, machine and cache it was measured on, and a lookup returns the newest value that matches the conditions asked for.
- **Chat templates are described.** A model's template is checked for a switch for thinking mode, for handling of tools and for the turn rules it enforces, so a product knows what a prompt may do.
- **Recommended profiles can be imported.** A product can hand over a recommended profile, and a newer profile from the same source replaces that source's earlier advice.

### How it works

A model is read by the reader for its format: one for [GGUF files](crates/recipebook-gguf/README.md) and one for [MLX folders](crates/recipebook-mlx/README.md). The [core](crates/recipebook/README.md) turns what a reader finds into facts. A fact can come from three layers: the file, a recommended value, or a measurement. A later layer overrides an earlier one for the same fact.

Facts are kept per model, under the SHA-256 of its file, so a renamed file keeps its facts and a changed file does not. Another program measures a model and hands each result over with its conditions; recipebook never runs a model. The store is a folder of plain versioned JSON files, [by default under your home folder](crates/recipebook-fs/README.md).

## Quick start

### Install

You need the Rust toolchain, version 1.89 or later. Works on macOS, Linux and Windows; macOS is the one verified in behaviour. The example below uses `jq`.

```sh
git clone https://github.com/chrysopoet/recipebook
cd recipebook && cargo install --path crates/recipebook-cli    # puts `recipebook` on your PATH
```

### Use

Show what the file says about a model, record a speed that another program measured for it, and show again under those conditions. Replace `model.gguf` with any GGUF file.

```sh
recipebook show model.gguf                              # facts read from the file, nothing loaded

ID=$(recipebook show model.gguf --json | jq -r .model)
cat <<EOF | recipebook record                           # a speed another program measured
{"model": "$ID", "fact": "generation_tokens_per_second", "value": 42.5,
 "conditions": {"engine": "llama.cpp", "engine_version": "b12681", "machine": "m5", "cache_type": "f16", "context": "4096"}}
EOF

recipebook show model.gguf --engine llama.cpp --machine m5 --context 4096
```

```text
model 5dff235cea1353ab12e35bd34c87dee6c779ae81821b08d4a8a33719b5a58310
file_size_bytes = 394 bytes (file)
architecture = llama (file)
mixture_of_experts = false (file)
trained_context = 4096 tokens (file)
license = apache-2.0 (file)
cache_bytes_per_token = 131072 bytes (file)
prefix_reuse = dense (file)
generation_tokens_per_second = 42.5 tokens/s (measured)
embedding_model = false (file)
hidden_size = 4096 values (file)
```

## Explore further

- **Commands and formats:** `recipebook --help` lists the commands and the settings. `recipebook schema` prints the input and every JSON output, with the unit and conditions of each fact.
- **Decisions:** the design is in [`docs/adr/`](docs/adr/), starting with [ADR r3kq](docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md).
- **Crates:** each part has its own README in [`crates/`](crates/).

## License
