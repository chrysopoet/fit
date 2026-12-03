# recipebook

Model profiles. What works for each model: settings, limits, speeds.

Part of the [chrysopoet](https://github.com/chrysopoet) family. Stage: incubating ([ADR 0001](docs/adr/0001-recipebook-product.md)).

## Golden path

recipebook reports facts about a model and decides nothing. Point it at a model file:

```sh
recipebook show model.gguf                       # facts read from the file's header, nothing loaded
recipebook show model-mlx/                       # an MLX model is a folder: its config and weights
recipebook show model.gguf --cache-type q8_0     # the cache's bytes per token, for that cache type
recipebook list                                  # the models it now knows, by the SHA-256 of their files
```

Another product measures speeds and the effective context, and hands each result to `recipebook record` with the conditions it holds under. A later `show` answers with the newest value that matches the question.

## Parts

| Component | Is |
|---|---|
| [`recipebook`](crates/recipebook/README.md) | The core: facts, the rules that derive them, and the two ports |
| [`recipebook-gguf`](crates/recipebook-gguf/README.md) | Reads GGUF files: a bounded header reader and the file's SHA-256 |
| [`recipebook-mlx`](crates/recipebook-mlx/README.md) | Reads MLX folders: `config.json` with limits, and an identity from the weights |
| [`recipebook-profile`](crates/recipebook-profile/README.md) | The profile document: reads a recommended profile, with limits |
| [`recipebook-fs`](crates/recipebook-fs/README.md) | The store: plain versioned JSON files in a folder |
| [`recipebook-cli`](crates/recipebook-cli/README.md) | The `recipebook` command |
| [`recipebook-testkit`](crates/recipebook-testkit/README.md) | Fake adapters and the contract each adapter passes |
| [`recipebook-consumer`](crates/recipebook-consumer/README.md) | A test of using recipebook as another product would |

## Decisions

The design is recorded in [`docs/adr/`](docs/adr/). Start with [ADR 0001](docs/adr/0001-recipebook-product.md).

## Build and test

```sh
cargo install --path crates/recipebook-cli    # puts `recipebook` on your PATH
cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

These need no model and no network, and run in the local 5-minute group. The tests against real model files are ignored by default and run in the 30-minute group: see [`recipebook-gguf`](crates/recipebook-gguf/README.md).
