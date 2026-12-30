# recipebook-cli

The `recipebook` command. It parses arguments, calls the libraries and prints the answer; it holds no logic another caller would need.

## Commands

| Command | Does |
|---|---|
| `recipebook show FILE` or `show --id SHA256` | The facts known about a model: a GGUF file or an MLX folder. It is read, and kept for later |
| `recipebook check FILE --context N` | Predicts whether the model at context `N` fits the machine or a given `--budget` |
| `recipebook fit FILE` | Finds the largest context in range that fits the machine or a given `--budget` |
| `recipebook record [--input FILE]` | Adds a measured value, from JSON in a file or on standard input |
| `recipebook import [--input FILE]` | Keeps a recommended profile from JSON in a file or on standard input. A new profile from a source replaces that source's earlier one; one with no facts takes it back |
| `recipebook list` | The models something is kept for |
| `recipebook schema` | The JSON Schema of the input and of every `--json` output |

`recipebook --help` prints the flags of each command and a start-here text. `show` takes the conditions as flags (`--engine`, `--machine`, `--cache-type`, …); a fact answers only if it holds under each one given. `check` and `fit` use [`recipebook-fit`](../recipebook-fit/README.md) with `--engine llama.cpp|mlx`, `--budget`, `--cache-type`, `--sequences`, `--prompt-cache`, `--prefill-step`, `--explain`, and `--json`.

## Output and exit codes

Results go to standard output, errors to standard error as `recipebook: <message>`. With `--json`, an error is `{"error": {"code", "message"}}`; match the `code`. The shape of every output is in `recipebook schema`.

| Exit code | Meaning |
|---|---|
| 0 | Done (and on `check`/`fit`, the model fits) |
| 1 | A file, the store, the machine or the output could not be read or written |
| 2 | The request was wrong: usage, invalid input, an unknown model, a file in no supported format |
| 3 | `check` or `fit` found the model does not fit the budget (without `--explain`) |
| 141 | Output closed |

## A record

```json
{"model": "<sha256 of the file>", "fact": "generation_tokens_per_second", "value": 42.5,
 "conditions": {"engine": "llama.cpp", "engine_version": "b12681", "machine": "m5", "cache_type": "f16", "context": "4096"}}
```

`measured_at_ms` is optional; the time of the command is used when it is absent. Each fact needs certain conditions: `recipebook schema` lists them as `x-needs`.

## A profile

```json
{"version": 1, "model": "<sha256 of the file>", "source": "publisher",
 "facts": [{"fact": "effective_context", "value": 16384, "conditions": {"engine": "llama.cpp", "cache_type": "f16", "probe": "recall", "probe_version": "1", "tested_context": "32768"}}]}
```

The format is read by [`recipebook-profile`](../recipebook-profile/README.md); `recipebook schema` prints it under `input.import`. A profile with any fault is refused whole and changes nothing. recipebook does not check who made a profile: whoever hands it one does.

## Settings

| Setting | Flag | Variable | Default |
|---|---|---|---|
| The store's folder | `--store` | `RECIPEBOOK_DIR` | `~/.chrysopoet/recipebook` |

## Decided by

[ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md) and [ADR m9vb](../../docs/adr/2026-12-03-203009-m9vb-mlx-model-folders-and-the-formats-they-read.md).
