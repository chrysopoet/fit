# recipebook-consumer

No code. Its tests do what another product does with recipebook: compose the adapters it wants, find a model's facts, record a measured value and read it back, using only the library crates and never the command. A rule that only the command knows would show up here as a test that cannot be written.

It has no normal dependencies, and its development dependencies are `recipebook`, `recipebook-gguf`, `recipebook-mlx`, `recipebook-fs` and `recipebook-profile`.

## Decided by

[ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md).
