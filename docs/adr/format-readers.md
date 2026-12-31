+++
id = "chrysopoet/recipebook/format-readers"
area = "data"
needs = ["chrysopoet/recipebook/model-facts"]

[[claim]]
id = "c1"
text = "Gemma 3 and Gemma 4 identify rotating caches and count shared KV buffers once, rejecting incomplete layouts."
check = "test crates/recipebook-mlx/tests/mlx.rs::gemma_rotates_local_caches_and_counts_shared_layers_once"

[[claim]]
id = "c2"
text = "Dense MLX affine caches include a scale and bias per 64 values within each head and stay unavailable for rotating or incomplete groups."
check = "test crates/recipebook-mlx/tests/mlx.rs::affine_groups_are_per_head_and_do_not_apply_to_rotating_or_partial_rows"

[[claim]]
id = "c3"
text = "An explicit MLX pooling module supplies the embedding fact without changing model identity"
check = "test crates/recipebook-mlx/tests/mlx.rs::a_pooling_module_declares_embedding_without_changing_identity"

[[claim]]
id = "c4"
text = "Invalid, oversized, deeply nested and ambiguous lists leave embedding unknown"
check = "test crates/recipebook-mlx/tests/mlx.rs::invalid_or_ambiguous_modules_leave_embedding_unknown"
+++
# GGUF and MLX Format Readers, Cache Layouts, and Metadata Extraction

## Current State

`recipebook` dispatches paths through `Formats` (an ordered collection of `ModelFile` adapters) using each adapter's cheap `accepts` check (GGUF magic bytes vs MLX folder containing `config.json`) without reading model weights.

### MLX Folder Identity, Cache Layouts, and Architectures

- **Manifest identity and metadata stamp:** An MLX folder requires `config.json` and at least one `*.safetensors` file. Its identity is the SHA-256 of sorted `<filename>\t<sha256>\n` lines over those files (excluding tokenizer/index files). Its freshness stamp also tracks `tokenizer_config.json`, `chat_template.jinja`, and `modules.json` so metadata updates refresh derived facts without changing model identity.
- **Format-specific cache accounting:** GGUF reports `f16`, `q8_0`, and `q4_0`. MLX defaults to `f16`, and for plain dense layers with head widths divisible by 64 also supports `mlx_q8_g64` and `mlx_q4_g64` (64 or 32 packed bytes plus 2 bytes each for scale and bias per 64 values per head; unavailable for rotating or partial groups).
- **Supported MLX architectures (`config.json` or `text_config`, bounded at 1 MiB / depth 8):** Dense attention, gated delta-network hybrids (`linear_*` keys with 2-byte MLX convolution states vs 4-byte GGUF convolution states and 32-bit recurrent states), and Gemma 3 / Gemma 4 rotating sliding-window and shared-KV-suffix layouts (requiring complete preceding owners and rejecting incomplete layouts). Unrecognized sliding windows, compressed caches (`kv_lora_rank`), or unknown layer types leave layer-derived facts absent.

### Chat Template, Embedding, Vocabulary, and Hidden-Size Extraction

- **Bounded text-search template analysis (never executing Jinja):** Core inspects raw template text (GGUF `tokenizer.chat_template` <= 1 MiB; MLX `chat_template.jinja` or `tokenizer_config.json` <= 16 MiB / depth 8) to report four boolean flags: `thinking_switch` (`enable_thinking`), `tool_calling` (`tools` or `tool_use` template name), `roles_alternate` (`raise_exception` + `must alternate`), and `system_first` (`raise_exception` + system-first message). Missing or oversized templates leave flags absent rather than false.
- **Embedding detection:** GGUF reads `<architecture>.pooling_type`. MLX reads optional `modules.json` (<= 1 MiB, depth <= 8) and reports `embedding_model = true` only for an unambiguous `sentence_transformers.models.Pooling` entry without loading or following any module path; invalid, oversized, or ambiguous lists leave it unknown.
- **Vocabulary and hidden size:** Read directly from `vocab_size` / `hidden_size` (MLX `config.json` or `text_config`) and token array length / embedding length (GGUF); absent when unstated.

## Rationale & Trade-offs

- **Cheap `accepts` dispatch over try-each-adapter:** Distinguishes unsupported paths from damaged files without reading weight headers.
- **Distinct MLX affine cache types (`mlx_q8_g64`, `mlx_q4_g64`) and 2-byte conv states:** Prevents silently returning GGUF block math for MLX layouts whose byte costs differ.
- **Text search over embedding a Jinja engine:** Keeps untrusted templates safe and the core zero-dependency, at the cost of missing non-standard template phrasing (overridable via recommended profiles).
- **Exclude tokenizer/template files from content hash:** Avoids invalidating model identity when packaging metadata changes, while still refreshing template/embedding facts via the folder stamp.

## Verification

- Gemma 3/4 rotating/shared KV layouts, MLX affine group bounds, and MLX `modules.json` pooling rules are verified in `crates/recipebook-mlx/tests/mlx.rs`.
- Runtime calibration comparisons are documented in [measurements/affine/README.md](../../measurements/affine/README.md) and [measurements/window/README.md](../../measurements/window/README.md).
- Format contracts, template phrase tables, and mutation fuzzing of untrusted `config.json` and `tokenizer_config.json` inputs run across `crates/recipebook-gguf/`, `crates/recipebook-mlx/`, and `crates/recipebook-testkit/`.
