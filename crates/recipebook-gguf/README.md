# recipebook-gguf

The adapter of `ModelFile` for GGUF files. It holds no decision: what a structure means is the core's.

## What it does

- **`accepts`:** a file whose first four bytes are `GGUF`. A folder is not a GGUF file.
- **`identify`:** the SHA-256 of all of a file's bytes, read in 1 MiB blocks.
- **`stamp`:** the real path, size and modification time, so the core knows when a file changed.
- **`read`:** the file's size, and its structure from the header, without loading the weights.
- **`reader`:** `READER`, this reader and its version. Its number is raised with any change to what `read` gives, so facts an older reader kept are read again.
- **`read_header_stream` and `structure`:** for a product that has a reader and no path, such as one that streams a download. The header is read from a reader that cannot seek, reading and dropping what it does not keep, with the same limits; a test checks that it gives the same answer as the seeking reader on every mutated header.

## What it reads

Only the keys it needs, after the architecture's name: the layer count, the trained context, the number of experts, the heads, key and value lengths, the recurrent keys and the pooling type. Also `tokenizer.chat_template`, when it is a string of at most 1 MiB: the core says what it says. A longer one is skipped, and gives no template facts. A template that is not UTF-8 is still searched. The vocabulary's size is the length of `tokenizer.ggml.tokens`, whose strings are skipped without being held, and the hidden size is `embedding_length` ([ADR t6fn](../../docs/adr/2026-12-03-203009-t6fn-chat-template-embedding-vocabulary-and-hidden-size-facts.md)). Every other value is skipped without being held.

Two shapes are understood, and checked against llama.cpp's own logs:

- **Dense:** every layer has a cache.
- **Hybrid:** one attention layer in every `full_attention_interval`, the others recurrent, and the layers of a next-token head left out.

The GGUF reader also recognizes Gemma 4 when its header gives a complete boolean window pattern, separate full and sliding dimensions and zero shared KV layers. Call `ModelStructure::cache_bytes_for_slots` with the full and sliding slot counts allocated by the engine. A sliding layer rules out a constant cost per token and unrestricted dense prefix reuse. See the [runtime checks](../../measurements/window/README.md). Other sliding layouts, compressed caches and unknown recurrent shapes still have no layers.

## What it refuses

| Input | Error |
|---|---|
| Not GGUF, cut short, an unknown version or value type, or without a usable architecture, layer count or context | `unsupported_format` |
| More than 65,536 entries, a key over 1 KiB, a kept string or array over 4 KiB or 4,096 elements, an array of over 2^26 elements, or arrays nested more than two deep | `header_over_limit` |
| A file that cannot be opened or read, or a folder | `unreadable_file` |

Every length is also checked against the bytes the file has left.

## Tests

| Test | Group |
|---|---|
| Unit, contract, mutation fuzz and random-input tests, with GGUF files built in memory | 5 minutes |
| `tests/real_models.rs`: cache and recurrent state of four real models equal what llama.cpp logs, to the byte, and the template facts and pooling of six real files are as their templates say | 30 minutes, opt-in |

The real-model tests are `#[ignore]`d and pinned by SHA-256. Run them with the folder of the files:

```sh
RECIPEBOOK_MODELS=/path/to/models cargo test -p recipebook-gguf --test real_models -- --ignored
```

## Decided by

[ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md), [ADR m9vb](../../docs/adr/2026-12-03-203009-m9vb-mlx-model-folders-and-the-formats-they-read.md) and [ADR t6fn](../../docs/adr/2026-12-03-203009-t6fn-chat-template-embedding-vocabulary-and-hidden-size-facts.md).
