# poet-fit-consumer

No code. Its tests do what another product does with poet-fit: compose the adapters it wants, find a model's facts, record a measured value and read it back, using only the library crates and never the command. A rule that only the command knows would show up here as a test that cannot be written.

It has no normal dependencies, and its development dependencies are `poet-fit`, `poet-fit-gguf`, `poet-fit-mlx`, `poet-fit-fs`, `poet-fit-profile` and `poet-fit-calc`.

## Decided by

[model-facts](../../docs/adr/model-facts.md).
