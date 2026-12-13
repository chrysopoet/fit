# ADR e8py: Ollama is not an engine of recipebook

## Context

The project dropped Ollama as a runtime on 2026-12-04 (chrysopoet principles, runtimes in 0006). [ADR r3kq](2026-12-03-203009-r3kq-recipebook-product.md) and [ADR m9vb](2026-12-03-203009-m9vb-mlx-models.md) describe the engines as three, and say that the GGUF adapter reads Ollama's files, which Ollama keeps in its own folder.

The code does not know Ollama. The GGUF reader (`recipebook-gguf`) reads any GGUF file it is given, and nothing in the repository reads Ollama's folders.

## Decision

- **recipebook serves two engines: llama.cpp (GGUF) and MLX.** Ollama is not named as an engine in the product's documents or its profiles.
- **The GGUF adapter reads any GGUF file.** A model that Ollama downloaded is a GGUF file in a folder, and it is read by giving its path. recipebook keeps no knowledge of Ollama's folder layout.
- **Recorded facts stay true for GGUF.** The statements about GGUF files and the chat template and vocabulary facts of [ADR t6fn](2026-12-03-203009-t6fn-chat-template-facts.md) and [ADR w4cs](2026-12-04-125810-w4cs-vocabulary-and-width-facts.md) do not change.

## Consequences

**Positive**
- The GGUF adapter has one job, reading a file, with no knowledge of a third party's store.

**Negative**
- A user who wants recipebook to find a model by Ollama's name must find its file first.

## Alternatives considered

- **Read Ollama's manifests and blobs,** so a model can be named as in Ollama. Rejected: it couples recipebook to a folder layout another product owns, and the project no longer uses Ollama.
