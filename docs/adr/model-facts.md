+++
id = "chrysopoet/fit/model-facts"
area = "product"

[[claim]]
id = "c1"
text = "Facts that another reader kept are read again on a lookup by file, though the file's stamp did not change, and the file is not hashed again."
check = "test crates/poet-fit/tests/book.rs::facts_another_reader_kept_are_read_again_though_the_file_did_not_change"

[[claim]]
id = "c2"
text = "Every ModelFile adapter names, before a read, the reader that its facts record."
check = "test crates/poet-fit-gguf/tests/contract.rs::gguf_files_pass_the_model_file_contract"

[[claim]]
id = "c3"
text = "The MLX adapter names, before a read, the reader that its facts record."
check = "test crates/poet-fit-mlx/tests/mlx.rs::mlx_folders_pass_the_model_file_contract"

[[claim]]
id = "c4"
text = "Stored file facts require a text reader field and refuse missing or non-text values."
check = "test crates/poet-fit-fs/tests/store.rs::stored_file_facts_require_a_text_reader"

[[claim]]
id = "c5"
text = "Header facts identify the file layer."
check = "test crates/poet-fit/tests/book.rs::a_file_gives_the_facts_of_its_header_in_the_file_layer"

[[claim]]
id = "c6"
text = "Measured facts take precedence over recommendations, which take precedence over file facts."
check = "test crates/poet-fit/tests/book.rs::a_recommended_value_overrides_the_file_and_a_measured_one_overrides_both"

[[claim]]
id = "c7"
text = "A query with conditions excludes records that do not match."
check = "test crates/poet-fit/tests/book.rs::a_caller_who_gives_a_condition_gets_only_records_that_hold_under_it"

[[claim]]
id = "c8"
text = "Lookup selects the newest matching record and retains earlier measurements."
check = "test crates/poet-fit/tests/book.rs::the_newest_matching_record_wins_and_older_ones_stay"

[[claim]]
id = "c9"
text = "Renaming a model preserves its facts by identity."
check = "test crates/poet-fit/tests/book.rs::a_renamed_file_keeps_its_facts_by_identity"

[[claim]]
id = "c10"
text = "An unchanged file reuses its digest and previously read header."
check = "test crates/poet-fit/tests/book.rs::a_header_is_read_once_per_model_and_a_file_is_hashed_once_while_unchanged"

[[claim]]
id = "c11"
text = "A cache fact identifies the requested cache type."
check = "test crates/poet-fit/tests/book.rs::the_cache_fact_follows_the_cache_type_asked_and_says_which_it_used"

[[claim]]
id = "c12"
text = "A rejected measurement leaves no stored record."
check = "test crates/poet-fit/tests/book.rs::a_bad_record_is_refused_before_it_is_stored"

[[claim]]
id = "c13"
text = "Each source replaces its own recommendations and may withdraw them with an empty import."
check = "test crates/poet-fit/tests/import.rs::a_new_profile_from_a_source_replaces_its_earlier_one_and_an_empty_one_takes_it_back"

[[claim]]
id = "c14"
text = "Independent sources coexist and the newest recommendation answers."
check = "test crates/poet-fit/tests/import.rs::two_sources_coexist_and_the_newest_answers"

[[claim]]
id = "c15"
text = "The later import breaks equal timestamp ties."
check = "test crates/poet-fit/tests/import.rs::equal_times_go_to_the_later_import"

[[claim]]
id = "c16"
text = "Import preserves file facts and measured values."
check = "test crates/poet-fit/tests/import.rs::an_import_never_touches_the_file_layer_or_the_records"

[[claim]]
id = "c17"
text = "A rejected profile leaves the store unchanged."
check = "test crates/poet-fit/tests/import.rs::a_refused_profile_changes_nothing"

[[claim]]
id = "c18"
text = "Stored facts survive reopening the folder store."
check = "test crates/poet-fit-fs/tests/store.rs::what_is_kept_survives_opening_the_store_again"

[[claim]]
id = "c19"
text = "Concurrent writers preserve both updates."
check = "test crates/poet-fit-fs/tests/store.rs::two_writers_at_once_lose_nothing"

[[claim]]
id = "c20"
text = "The store location follows flag, environment and home precedence."
check = "test crates/poet-fit-fs/tests/store.rs::the_folder_comes_from_the_flag_then_the_environment_then_the_home_folder"

[[claim]]
id = "c21"
text = "Invalid stored data returns a store failure."
check = "test crates/poet-fit-fs/tests/store.rs::damaged_or_hostile_files_are_store_failures_never_panics_or_guesses"

[[claim]]
id = "c22"
text = "Show reports file facts as text and JSON."
check = "test crates/poet-fit-cli/tests/cli.rs::show_prints_the_facts_of_a_file_as_text_and_as_json"

[[claim]]
id = "c23"
text = "The command reads back the newest recorded value."
check = "test crates/poet-fit-cli/tests/cli.rs::a_recorded_value_is_read_back_and_the_newest_wins"

[[claim]]
id = "c24"
text = "List reports stored models."
check = "test crates/poet-fit-cli/tests/cli.rs::list_prints_the_models_kept"

[[claim]]
id = "c25"
text = "Command errors expose stable codes, one-line text and the expected exit status."
check = "test crates/poet-fit-cli/tests/cli.rs::errors_have_a_stable_code_one_line_of_text_and_the_exit_codes_of_the_principles"

[[claim]]
id = "c26"
text = "The checked schema snapshot exposes command interface changes."
check = "test crates/poet-fit-cli/tests/cli.rs::the_schema_is_a_snapshot_so_a_change_to_the_interface_shows_in_review"

[[claim]]
id = "c27"
text = "Each crate respects its allowed dependency set."
check = "test crates/poet-fit-cli/tests/architecture.rs::every_crate_depends_only_on_its_allowed_crates"

[[claim]]
id = "c28"
text = "A consumer can look up facts, record a speed and retrieve it without the CLI."
check = "test crates/poet-fit-consumer/tests/consumer.rs::a_product_finds_facts_records_a_speed_and_reads_it_back_with_the_libraries_alone"

[[claim]]
id = "c29"
text = "Gemma 4 accepts only a complete unshared layout and sizes sliding and full KV allocations separately without claiming dense prefix reuse."
check = "test crates/poet-fit-gguf/tests/structure.rs::gemma_uses_separate_slots_and_widths_without_claiming_dense_reuse"

[[claim]]
id = "c30"
text = "Layering, lookup order, import, storage and command behavior each have a claim linked to a passing check."
check = "test crates/poet-fit-cli/tests/cli.rs::an_imported_profile_is_shown_with_its_source_and_a_new_one_from_the_source_replaces_it"

[[claim]]
id = "c31"
text = "Two-regime KV-cache decode roofline captures the SLC boundary dip, GQA 4:1 bandwidth equivalence on FP16, the GQA 8:1 scalar online-softmax ridge, and INT8 CapacityWinOnly regression at GQA 8:1."
check = "test crates/poet-fit-calc/src/kv_decode/tests.rs::two_regime_kv_decode_captures_slc_dip_and_gqa8_int8_capacity_only_verdict"

[[claim]]
id = "c32"
text = "CPU microarchitecture sizing distinguishes branch-heavy scalar, BTB-spill, csel-convertible, OoO LDQ/STQ-bound, and dense NEON/SME2 phases with explicit uncertainty bounds and refuses uncalibrated hardware."
check = "test crates/poet-fit-calc/src/cpu_microarch.rs::distinguishes_branch_heavy_csel_crossover_ooo_and_vector_phases_with_uncertainty"

[[claim]]
id = "c33"
text = "Extended KV-cache roofline captures M=1 Split-K paged fragmentation, zero-tgKV Metal 4 MPP M=1..64 crossover, the B<64 tgKV staging cliff vs B==64 zero-copy device slices, and fused BM=32 prefill over O(M*S), BM=64, and linear layout."
check = "test crates/poet-fit-calc/src/kv_decode/tests.rs::paged_kv_and_metal4_mpp_prefill_roofline_captures_cliff_crossover_and_prefill"
+++
# Model Facts, Layered Provenance, and File Store

## Current State

`poet-fit` is a standalone library and CLI (`show`, `check`, `fit`, `record`, `import`, `list`, `schema`) that reports structural, recommended, and measured facts about local model files (GGUF files and MLX folders) without loading or executing any model. Callers make their own budget, placement, and prompt decisions from reported facts.

### Content Identity and Three-Layer Precedence

- **Identity by content digest:** Models are keyed by SHA-256 (file digest for GGUF, sorted manifest digest for MLX folders), so renamed files keep their facts and modified files get new identities. File digests are cached alongside `(path, size, mtime)` and reused while unchanged.
- **Reader-versioned derived facts:** Each `ModelFile` adapter stamps its reader identifier and version (e.g. `gguf/2`, `mlx/4`). Lookup re-reads cheap headers whenever the file stamp changes or stored file facts came from a different reader version, without recomputing the costly SHA-256.
- **Precedence (`measured > recommended > file`):**
  1. **File:** Derived strictly from bounded untrusted headers (`file_size_bytes`, `architecture`, `mixture_of_experts`, `trained_context`, `license`, `cache_bytes_per_token` for linear caches, recurrent state size, `prefix_reuse`, chat-template flags, embedding flag, vocabulary and hidden sizes). Unverifiable facts are absent, never guessed. For unshared sliding-window layouts such as Gemma 4, sliding and full KV slot allocations are sized separately without claiming constant bytes per token or dense prefix reuse.
  2. **Recommended (`import`):** Versioned JSON profile documents (at most 1 MiB, depth <= 4, <= 256 facts) validated all-or-nothing against strict bounds. Each `source` replaces only its own earlier recommendations for a model (an empty list withdraws them), while coexisting with other sources; newest `issued_at_ms` wins, with later import breaking ties. Never mutates file or measured layers.
  3. **Measured (`record`):** Append-only records carrying exact conditions (`engine`, `engine_version`, `machine`, `cache_type`, `context`, or probe metadata for `effective_context`). Lookup returns the newest matching record where every queried condition matches exactly, retaining older records.

### Store, Interface, and Crate Layout

- **Plain versioned JSON store (`poet-fit-fs`):** Stored per-machine (flag -> env -> `~/.chrysopoet/poet-fit/`), owner-readable where supported, one versioned JSON file per SHA-256 updated via exclusive lock + atomic rename. Unknown schema versions and damaged files fail explicitly.
- **Ports and crates:** `poet-fit` (zero-dependency core: `FactBook`, `ModelFile`, `Formats`, `ProfileStore`, `lookup`, `record`, `import`, `list`), `poet-fit-gguf`, `poet-fit-mlx`, `poet-fit-profile`, `poet-fit-fs`, `poet-fit-cli`, `poet-fit-testkit`, `poet-fit-consumer`, and `poet-fit-calc` (`Estimator`, `FitFacts`, engine/machine adapters, and KV/CPU roofline models).

## Rationale & Trade-offs

- **No hardcoded model tables or engine execution:** Keeping model facts derived from headers, explicit imports, or caller-recorded measurements avoids stale lookup tables and keeps `poet-fit` independent of inference runtimes and network trust models.
- **Plain JSON files over an embedded database:** Per-model record counts are small; plain versioned files are inspectable, copyable, and keep dependencies minimal.
- **Newest matching measurement over aggregated medians:** Allows a single new verified run to supersede an older measurement immediately without requiring repeated identical runs, though callers must specify all conditions they care about.
- **Reader versioning separate from store schema versioning:** Allows upgraded header readers to refresh derived facts automatically while keeping unknown store versions as hard refusals so source measurements and recommendations are never silently dropped.

## Verification

- Core layering, identity reuse, reader refresh, condition matching, and profile import/withdrawal rules are verified in `crates/poet-fit/tests/book.rs` and `import.rs`.
- Store persistence, concurrency, path precedence, and hostile-file rejection are verified in `crates/poet-fit-fs/tests/store.rs`.
- GGUF/MLX contracts, Gemma 4 sliding-window layouts (see [window check](../../measurements/window/README.md)), CLI text/JSON/schema/error contracts, consumer library usage, and crate dependency boundaries are verified in `crates/poet-fit-gguf/tests/`, `crates/poet-fit-mlx/tests/`, `crates/poet-fit-cli/tests/`, and `crates/poet-fit-consumer/tests/`.
