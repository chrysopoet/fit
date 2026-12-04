---
number: 0005
title: "Hybrid MLX models, and a model's text settings under text_config"
type: decision
status: Approved
date: 2026-12-04
amends: [0002]
needs: [0001, 0002]
---
# ADR 0005: Hybrid MLX models, and a model's text settings under text_config

## Context

[ADR 0002](0002-mlx-models.md) understands dense MLX models only, and says that a hybrid MLX model is not understood until its recurrent state has been checked against MLX, and then gets its own ADR. Two kinds of MLX folder are not read today:

- **A model that also reads images** keeps its language model's settings under `text_config`, with `model_type` at the top. `mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit` is one: the reader finds no `num_hidden_layers` and refuses the folder.
- **A hybrid model** of gated delta networks between attention layers, such as `mlx-community/Qwen3.8-27B-4bit` (`qwen3_5`, 64 layers, every fourth one attention). Its config gives `linear_conv_kernel_dim`, `linear_num_key_heads`, `linear_key_head_dim`, `linear_num_value_heads`, `linear_value_head_dim`, and `full_attention_interval` or `layer_types`.

Checked against `mlx-lm` 0.32.2 on `mlx` 0.32.5, with Qwen3.8-27B (revision `b935172e4bb5dcd0543774a34748fb92422e3027`) after 4,096 tokens:

- The 16 attention layers held 65,536 bytes for each token: 4 heads × 256 values × 2 (keys and values) × 2 bytes, the rule of ADR 0001.
- Each of the 48 recurrent layers held a convolution state of 3 × 10,240 values in `bfloat16` (61,440 bytes) and a recurrent state of 48 × 128 × 128 values in `float32` (3,145,728 bytes): 153,944,064 bytes for one sequence.
- llama.cpp keeps the same values, but its convolution state is 32-bit, so the same model's recurrent state is 156,893,184 bytes there (ADR 0001's criterion, 149.625 MiB).

## Decision

- **A config's language model is read from `text_config` when there is one;** `model_type` stays the folder's own. A `text_config` that is not an object is refused as `unsupported_format`.
- **A hybrid model of gated delta networks is understood** when its config has the five `linear_*` keys above. Its attention layers are those `layer_types` names `full_attention`, or else every `full_attention_interval`-th layer; the others are recurrent. A key that is missing or unusable, a `layer_types` of another length or with another name, or a sliding window gives no layers, so the facts that need them are absent.
- **A recurrent layer says how many bytes one value of its convolution state takes:** 4 for llama.cpp (GGUF), 2 for MLX, which keeps it in the model's 16-bit type. Its recurrent state is 32-bit in both. The core's `LayerKind::Recurrent` gains `conv_value_bytes`.
- **A store written before this ADR** has no `conv_value_bytes`; it is read as 4, the only value GGUF files gave.

## Consequences

**Positive**
- Multimodal MLX conversions and hybrid MLX models have their cache and recurrent state, equal to what MLX holds.
- The same model's recurrent state differs between engines by what each engine keeps, and each format says so.

**Negative**
- `LayerKind::Recurrent` changes shape, a breaking change of the core's public type, allowed before the product is public.
- Other hybrid shapes, such as state-space layers, are still not understood.

## Alternatives considered

- **Count MLX's convolution state as 32-bit, as for GGUF.** 2.9 MiB too much for this model, and wrong by a rule recipebook knows. Rejected.
- **Halve the convolution values in the MLX adapter.** It gives the right bytes with a wrong count. Rejected.

## Open questions

- **A quantized MLX cache** remains ADR 0002's open question.
