# Fit accuracy measurements

The accuracy measurements of [`recipebook-fit`](../../crates/recipebook-fit/README.md)'s predictions (formerly the `proportion` product; see [ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md)). Each spec starts one inference engine for each cell of a grid (a model, a context, a cache type), sends it one request, and records the engine's peak memory next to what `recipebook check` predicted before the engine started. The runs go into a ledgerbook workspace, not into this folder.

## What is here

| Entry | Is |
|---|---|
| `llamacpp-memory.toml` | llama.cpp: 4 models × 3 contexts (4,096, 16,384, 32,768) × 2 cache types (f16, q8_0), 3 recorded runs each. Records the peak resident memory of `llama-server`, and `llama-fit-params`' estimate as a second prediction, for comparison |
| `ollama-memory.toml` | Retired. Kept as the historical record of the Ollama measurement; it cannot run now |
| `mlx-memory.toml` | MLX: 4 models at 4,096 tokens, f16 cache, 3 runs each. Records the peak physical footprint of `mlx_lm.server` (macOS only) |
| `mlx-memory-long.toml` | MLX: the small model at 2,048 to 32,768 tokens. The large ones do not fit a 24 GiB Mac's GPU limit at those contexts |
| `mlx-memory-<model>.toml` | MLX: four more models (Qwen3 1.7B, Llama 3.2 3B, Qwen2.5 7B, Gemma 2 9B) at 2,048 to 16,384 tokens, to study the part that does not grow with the context |
| `mlx-memory-prefill*.toml`, `mlx-steps-*.toml` | MLX: the peak at several prefill steps, measurement `mlx-memory-prefill`. They set each step's constant |
| `mlx-step-check-*.toml` | MLX: confirms each accepted step's constant, with `recipebook check`'s prediction at that step, measurement `mlx-step-check` |
| `prompts/` | One request body for each context (`N.json`), used by the MLX specs through `body_file`: `N - 1` times the word ` the`, one token each on these models' tokenizers, and one token to generate, so the cache holds exactly `N` tokens |
| `prompts-llama/`, `prompts-gemma/` | The same bodies, two words shorter, for tokenizers that add a start token (Llama 3.2, Gemma 2), so the request still fits the context |

## What the specs need

- **Programs on the `PATH`:** `ledgerbook`, `recipebook`, and for each spec its engine: `llama-server` and `llama-fit-params` (build b12681), `mlx_lm.server` (`mlx-lm` 0.32.2 on `mlx` 0.32.5). The engines are not installed by anything here.
- **Models, placed locally under `./models` (GGUF) and `./mlx-models` (MLX) before running:** four GGUF files for llama.cpp, and the MLX model folders `mlx-community/Qwen3-4B-4bit`, `Devstral-Small-2-24B-Instruct-2512-4bit`, `Qwen3.8-27B-4bit`, `Qwen3.6-27B-4bit`, `Qwen3-1.7B-4bit`, `Llama-3.2-3B-Instruct-4bit`, `Qwen2.5-7B-Instruct-4bit` and `gemma-2-9b-it-4bit`. Model files and local symlinks are not checked into git.
- **A ledgerbook workspace:** `workroom init --name recipebook` in this checkout, once, or pass `--db`.
- **A machine like the one measured:** an Apple M5 Pro with 24 GiB, the whole model on the GPU. The MLX specs run on macOS only. Ports 18080 (llama.cpp) and 18082 (MLX) must be free.

## How to use them

Run a spec from this folder, so the relative paths in it resolve:

```sh
ledgerbook spec check llamacpp-memory.toml    # the cells, and how many runs; runs nothing
ledgerbook spec run llamacpp-memory.toml      # runs every cell and records every run
```

Read the runs with `ledgerbook summary` on the observation `proportion_estimate`, giving the condition that names the buffer figure the run assumed. Without it, runs made with an earlier figure are summarised with the new ones.

| Spec | `--measurement` | `--condition` |
|---|---|---|
| `llamacpp-memory.toml` | `llamacpp-memory` | `llamacpp_buffers=200MiB` |
| `mlx-memory.toml`, `mlx-memory-long.toml` | `mlx-memory` | `mlx_buffers=cache+2100MiB` |
| `mlx-step-check-*.toml` | `mlx-step-check` | `mlx_buffers=adr-0008` |

Each group's median error must be at most 5%, and no run may be more than 1% below its prediction (`signed_error_max` is at most 1). `fit_params_estimate`, in the llama.cpp spec, is read the same way.

**Changing a figure:** change the engine adapter's buffers in [`recipebook-fit`](../../crates/recipebook-fit/README.md), rebuild `recipebook`, change the `*_buffers` condition in the spec to match, and run the spec again. The earlier runs stay in the store, under the earlier condition.

**Check the count after a run:** `ledgerbook spec run` ends with `recorded N runs: P passed, Q not passed`. A run that did not pass, such as one whose body file is missing, still records its prediction, and `summary` counts it, so rerun the cell before reading it.

**Adding a context to the MLX specs** needs a `prompts/N.json` first, made by the rule in the table above.
