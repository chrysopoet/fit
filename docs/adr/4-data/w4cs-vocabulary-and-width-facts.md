+++
id = "w4cs"
title = "Vocabulary and hidden sizes are model facts"
date = 2026-12-04
needs = ["m9vb", "h7zx"]
amends = []
supersedes = []
+++
# ADR w4cs: Vocabulary and hidden sizes are model facts

## Context

proportion predicts a model's memory from facts recipebook gives. For MLX, the part of the memory that does not grow with the context differs by model, from about 100 MiB to about 2,100 MiB ([proportion ADR w4cs](https://github.com/chrysopoet/proportion/blob/main/docs/adr/0006-mlx-buffers.md)). Its candidates depend on the vocabulary size and the hidden size, which recipebook does not record. Without them the candidates cannot be tested, and a rule cannot be fitted for more than four models.

## Decision

- **Two facts are added to the profile:** `VocabularySize` (the number of tokens in the model's vocabulary) and `HiddenSize` (the width of the model's hidden state, per token).
- **Each comes from the file's own statement.** For MLX, the model's `config.json`: `vocab_size` and `hidden_size`, or the same keys under `text_config` ([ADR h7zx](h7zx-hybrid-mlx-models.md)). For GGUF, the header's vocabulary size and embedding length.
- **A fact the file does not state is absent,** never estimated. A consumer that needs it gets `FactMissing` for it, as for any other fact.
- **Neither is a fit input yet.** Adding them changes no estimate in proportion or in any other consumer.

## Consequences

**Positive**
- The MLX memory question can be tested on the models in the store, with the facts read from the files.

**Negative**
- Profiles from before this ADR lack the two facts until they are read again.

## Alternatives considered

- **Read the vocabulary from the tokenizer file.** It is a second parse of a file recipebook does not otherwise read, for a number the model's config already states. Rejected.
- **Estimate the width from the weights' sizes.** Quantization hides the width, so the estimate would be a guess. Rejected.
