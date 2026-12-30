+++
id = "chrysopoet/recipebook/r3kq"
area = "product"

[[claim]]
id = "c1"
text = "Facts that another reader kept are read again on a lookup by file, though the file's stamp did not change, and the file is not hashed again."
check = "test crates/recipebook/tests/book.rs::facts_another_reader_kept_are_read_again_though_the_file_did_not_change"

[[claim]]
id = "c2"
text = "Every ModelFile adapter names, before a read, the reader that its facts record."
check = "test crates/recipebook-gguf/tests/contract.rs::gguf_files_pass_the_model_file_contract"

[[claim]]
id = "c3"
text = "The MLX adapter names, before a read, the reader that its facts record."
check = "test crates/recipebook-mlx/tests/mlx.rs::mlx_folders_pass_the_model_file_contract"

[[claim]]
id = "c4"
text = "Facts kept before readers were recorded are read back with no reader, so every reader reads them again."
check = "test crates/recipebook-fs/tests/store.rs::file_facts_kept_before_readers_were_recorded_have_no_reader"

[[claim]]
id = "c5"
text = "Header facts identify the file layer."
check = "test crates/recipebook/tests/book.rs::a_file_gives_the_facts_of_its_header_in_the_file_layer"

[[claim]]
id = "c6"
text = "Measured facts take precedence over recommendations, which take precedence over file facts."
check = "test crates/recipebook/tests/book.rs::a_recommended_value_overrides_the_file_and_a_measured_one_overrides_both"

[[claim]]
id = "c7"
text = "A query with conditions excludes records that do not match."
check = "test crates/recipebook/tests/book.rs::a_caller_who_gives_a_condition_gets_only_records_that_hold_under_it"

[[claim]]
id = "c8"
text = "Lookup selects the newest matching record and retains earlier measurements."
check = "test crates/recipebook/tests/book.rs::the_newest_matching_record_wins_and_older_ones_stay"

[[claim]]
id = "c9"
text = "Renaming a model preserves its facts by identity."
check = "test crates/recipebook/tests/book.rs::a_renamed_file_keeps_its_facts_by_identity"

[[claim]]
id = "c10"
text = "An unchanged file reuses its digest and previously read header."
check = "test crates/recipebook/tests/book.rs::a_header_is_read_once_per_model_and_a_file_is_hashed_once_while_unchanged"

[[claim]]
id = "c11"
text = "A cache fact identifies the requested cache type."
check = "test crates/recipebook/tests/book.rs::the_cache_fact_follows_the_cache_type_asked_and_says_which_it_used"

[[claim]]
id = "c12"
text = "A rejected measurement leaves no stored record."
check = "test crates/recipebook/tests/book.rs::a_bad_record_is_refused_before_it_is_stored"

[[claim]]
id = "c13"
text = "Each source replaces its own recommendations and may withdraw them with an empty import."
check = "test crates/recipebook/tests/import.rs::a_new_profile_from_a_source_replaces_its_earlier_one_and_an_empty_one_takes_it_back"

[[claim]]
id = "c14"
text = "Independent sources coexist and the newest recommendation answers."
check = "test crates/recipebook/tests/import.rs::two_sources_coexist_and_the_newest_answers"

[[claim]]
id = "c15"
text = "The later import breaks equal timestamp ties."
check = "test crates/recipebook/tests/import.rs::equal_times_go_to_the_later_import"

[[claim]]
id = "c16"
text = "Import preserves file facts and measured values."
check = "test crates/recipebook/tests/import.rs::an_import_never_touches_the_file_layer_or_the_records"

[[claim]]
id = "c17"
text = "A rejected profile leaves the store unchanged."
check = "test crates/recipebook/tests/import.rs::a_refused_profile_changes_nothing"

[[claim]]
id = "c18"
text = "Stored facts survive reopening the folder store."
check = "test crates/recipebook-fs/tests/store.rs::what_is_kept_survives_opening_the_store_again"

[[claim]]
id = "c19"
text = "Concurrent writers preserve both updates."
check = "test crates/recipebook-fs/tests/store.rs::two_writers_at_once_lose_nothing"

[[claim]]
id = "c20"
text = "The store location follows flag, environment and home precedence."
check = "test crates/recipebook-fs/tests/store.rs::the_folder_comes_from_the_flag_then_the_environment_then_the_home_folder"

[[claim]]
id = "c21"
text = "Invalid stored data returns a store failure."
check = "test crates/recipebook-fs/tests/store.rs::damaged_or_hostile_files_are_store_failures_never_panics_or_guesses"

[[claim]]
id = "c22"
text = "Show reports file facts as text and JSON."
check = "test crates/recipebook-cli/tests/cli.rs::show_prints_the_facts_of_a_file_as_text_and_as_json"

[[claim]]
id = "c23"
text = "The command reads back the newest recorded value."
check = "test crates/recipebook-cli/tests/cli.rs::a_recorded_value_is_read_back_and_the_newest_wins"

[[claim]]
id = "c24"
text = "List reports stored models."
check = "test crates/recipebook-cli/tests/cli.rs::list_prints_the_models_kept"

[[claim]]
id = "c25"
text = "Command errors expose stable codes, one-line text and the expected exit status."
check = "test crates/recipebook-cli/tests/cli.rs::errors_have_a_stable_code_one_line_of_text_and_the_exit_codes_of_the_principles"

[[claim]]
id = "c26"
text = "The checked schema snapshot exposes command interface changes."
check = "test crates/recipebook-cli/tests/cli.rs::the_schema_is_a_snapshot_so_a_change_to_the_interface_shows_in_review"

[[claim]]
id = "c27"
text = "Each crate respects its allowed dependency set."
check = "test crates/recipebook-cli/tests/architecture.rs::every_crate_depends_only_on_its_allowed_crates"

[[claim]]
id = "c28"
text = "A consumer can look up facts, record a speed and retrieve it without the CLI."
check = "test crates/recipebook-consumer/tests/consumer.rs::a_product_finds_facts_records_a_speed_and_reads_it_back_with_the_libraries_alone"

[[claim]]
id = "c29"
text = "Gemma 4 accepts only a complete unshared layout and sizes sliding and full KV allocations separately without claiming dense prefix reuse."
check = "test crates/recipebook-gguf/tests/structure.rs::gemma_uses_separate_slots_and_widths_without_claiming_dense_reuse"
+++
# recipebook: facts about each model

## Context

How a model runs depends on facts about the model: the memory its cache takes for each token, whether a prefix of a prompt can be reused, how fast it reads and writes at a given depth, and how much context it keeps useful. Today these facts are read in several places, each from the model's file or from a measurement, and a second inference engine or product would find and repeat each of them.

- **Several products need the same facts.** A fit calculator needs memory per token, a driver of engines needs it for its budget, a prompt builder needs the effective context and the prefix reuse, a router needs the speeds.
- **Some facts are in the file, some are measured.** The header of a model file gives the architecture, the layers and the cache sizes without loading the model. Speeds and the effective context exist only after a measurement, and they depend on the machine, the engine and the cache type.
- **A model file is untrusted input.** It comes from a download, and its header is read before anything else is known about it.
- **A model's name is not its identity.** A renamed file is the same model, and two files with one name may not be.
- **Recommendations come from outside.** A recommendation is a profile that someone else made: a publisher's advice for a model, a set of results that someone chose to publish, or a person's own file. recipebook has no network and no trust model, and must stay small and depend on nothing. Several sources can speak about one model, and a new file from one source must replace that source's earlier advice, not another's.
- **The project supports two engines,** llama.cpp (GGUF files) and MLX (model folders). Ollama is not one of its runtimes (the project's supported runtimes), and nothing in the repository reads Ollama's folders.

## Current State

**Stage:** incubating.

### What it is

- **recipebook reports facts about a model, and decides nothing.** It reads what a model's file says, keeps what was recommended and what was measured, and answers "what is known about this model, under these conditions". What to do with a fact (a budget, a context length, a placement) is for the product that asks.
- **It never measures and never runs a model.** A measurement is made by another product and handed to `record`. It depends on no other product, so any product may use it.
- **Facts are keyed by the SHA-256 of the model file,** so a renamed file matches and a changed file does not. An MLX model folder is keyed by the SHA-256 of a manifest of its files ([ADR m9vb](2026-12-03-203009-m9vb-mlx-model-folders-and-the-formats-they-read.md)).
- **It holds no fact about a named model in its code.** A value comes from the file, from a recommendation, or from a recorded measurement.
- **It serves two engines: llama.cpp (GGUF) and MLX.** Ollama is not named as an engine in the product's documents or profiles. The GGUF adapter reads any GGUF file it is given; a model Ollama downloaded is a GGUF file, read by giving its path. recipebook keeps no knowledge of Ollama's folder layout.

### Layers

A later layer overrides an earlier one for the same fact. Each value says which layer it came from, so a caller can tell derived from measured.

1. **File:** derived from the model file's header, with no model loaded.
2. **Recommended:** values brought in by `import`, each naming its source. Every value is untrusted and is checked against bounds before it enters a profile.
3. **Measured:** values recorded through `record`, each with the conditions it holds under.

### Facts

| Fact | Layer it first comes from |
|---|---|
| File size, architecture, mixture of experts or not, context length the model was trained for, licence | file |
| `cache_bytes_per_token` for a cache type, when cache growth is linear, counting only the layers that keep a cache | file |
| Recurrent state size, for models with recurrent layers | file |
| `prefix_reuse`: dense, or hybrid with checkpoints | file |
| Speeds: generation and prompt reading, at a stated depth | measured |
| **Effective context** | measured |

- **Effective context** is a context size, in tokens, at which a recall probe passes, for one model file, cache type and engine. recipebook does not define or run the probe; the product that measures it does. A value is recorded with the probe's name and version and the context size it tested, so two values are comparable only when those match.
- **Other facts of the file** (the chat template's rules, embedding models, the vocabulary and hidden sizes) are in [ADR t6fn](2026-12-03-203009-t6fn-chat-template-embedding-vocabulary-and-hidden-size-facts.md).
- **A fact that cannot be derived is absent, not guessed.** A lookup says "unknown" for it, so a caller never takes an estimate for a measurement.

### How measured facts arrive

- **Only through `record`.** A record has the model's SHA-256, one fact with its value and unit, the time it was measured, and its conditions: engine and its version, machine, cache type and context size. A record with a missing condition its fact needs is refused.
- **A record is never changed or removed.** Records are kept, and a lookup chooses among them.
- **The newest wins.** For a lookup, a record matches when every condition the caller gave equals the record's. Among the matching records of a fact, the newest is the answer. A caller that gives fewer conditions gets the newest across more of them.
- **The caller of `record` is the product that measured.** The agent benchmark calls it directly, so it depends on recipebook. A measurement store may be where the measuring product kept its runs, but recipebook reads none of it.

### How recommended facts arrive

- **One call brings a recommended profile in: `import`.** It takes a profile document, checks it, and keeps its facts in the recommended layer of one model. It reads a file, standard input or a value in memory. It fetches nothing and sends nothing.
- **Where profiles come from is for other products.** A product that collects them, by fetching, by reading a folder or by publishing results, calls `import` with each one.
- **recipebook does not check who made a profile.** A product that fetches checks its source, and a signature if there is one, before it calls `import`. `import` checks only what the document says.

**The profile document** is a JSON object, versioned like the store's files. Its input schema is in `recipebook schema`.

| Field | Is |
|---|---|
| `version` | the format's version, `1` |
| `model` | the model's identity, the SHA-256 of its file |
| `source` | a label for who made it, 1 to 256 characters, without control characters |
| `issued_at_ms` | when it was made, in milliseconds since the Unix epoch; the time of the call when absent |
| `facts` | a list, at most 256, each with `fact`, `value`, and `conditions` when the fact holds only under some |

- **Strict.** An unknown field, an unknown fact, a value of the wrong kind or out of its bounds, an invalid condition, or a second entry for the same fact under the same conditions is refused, with the document unchanged.
- **Bounded.** A document is at most 1 MiB, and nests no deeper than 4.
- **Any fact may be recommended,** including facts of the file, such as a flag of the chat template that the file's text gets wrong, and measurable facts, such as a speed. A recommended value is checked as a record is: a measurable one needs the conditions its fact needs.
- **All or nothing.** A document is checked whole before anything is kept, and kept by one write.
- **A source's earlier facts for the model are replaced.** `import` keeps the facts of the same `source` for that model out of what it kept before, so a new file from a source is its whole advice, and an empty `facts` list takes it back. Facts of other sources stay.
- **Importing the same document twice leaves the same store.**
- **Every recommended fact names its source,** and a profile shows it. Within the layer the newest answer wins: by `issued_at_ms`, and for equal times the later import.
- **A recommendation never changes the file layer or the records.** It only joins the layer between them.

### Interface

- **Core, `recipebook`:** the domain types (a model identity, a fact with its layer and, for the recommended layer, its source, a record with its conditions, a profile), the rules that derive each file fact from a header's values, and the ports it needs. The calls are verbs: `lookup` (the profile of a model, for given conditions), `record` (add a measured value), `import` (add a recommended profile; it gives the model, how many facts were kept and how many replaced), `list` (the models it knows). `Formats` holds the `ModelFile` adapters in an order and picks the one that accepts a path ([ADR m9vb](2026-12-03-203009-m9vb-mlx-model-folders-and-the-formats-they-read.md)).
- **Ports:**
  - `ModelFile`: identify a file (its SHA-256 and size), read its header facts, and say whether a path is in its format. One adapter for each model format.
  - `ProfileStore`: keep the recommended profiles and the records. It swaps the facts of one source in one write (`replace_recommended(model, source, facts)`).
- **Errors** are cases a caller can match: unknown model, unreadable file, not a supported format, header over its limits, invalid input, missing condition, and store failure. They say what happened and carry no flag or command. The command adds what to do next. An over-size document is `invalid_input`.
- **Command:** `recipebook show FILE` prints a model's facts, `recipebook record` adds a measured value, `recipebook import [--input FILE]` brings in a profile, `recipebook list`, and `recipebook schema`. `record` and `import` read standard input when no file is given, and `import` stops with exit code 2 and names `--input` when standard input is a terminal. Every command that prints data has `--json`, as the command-line rules say.

### Crates

Named under organisation ADR kftc.

| Crate | Is | Depends on |
|---|---|---|
| `recipebook` | The core: types, derivation rules, the ports, `lookup`, `record`, `import` and `list` | nothing |
| `recipebook-gguf` | The adapter of `ModelFile` for GGUF files: a bounded, fuzz-tested header reader, and the SHA-256 | `recipebook` |
| `recipebook-mlx` | The adapter of `ModelFile` for MLX model folders | `recipebook` |
| `recipebook-profile` | The profile document: the one place that reads its JSON form | `recipebook` |
| `recipebook-fs` | The adapter of `ProfileStore`: plain versioned JSON files, written by renaming a finished copy into place | `recipebook` |
| `recipebook-cli` | The `recipebook` command, an adapter that holds no logic another caller would need | the crates above |
| `recipebook-testkit` | Fake adapters, and the contract each adapter of a port passes | `recipebook` |
| `recipebook-consumer` | No code: tests that use only the library crates, as another product would | none (its tests use the library crates) |

- **Every library crate** has `#![warn(missing_docs)]`.
- **A test of the dependencies** fails on one a crate must not have.

### Data and access

- **The data is not per workspace.** A model's facts and its speeds on a machine do not depend on a project, so the store is in `~/.chrysopoet/recipebook/`, the folder for what a product keeps that is not per project.
- **Plain files, versioned.** One JSON file for each model, named by its SHA-256, holding its recommended values and its records. The file carries a format version, and an unknown version is refused, not guessed. The format is described by the `schema` command.
- **The files are readable by their owner only,** on systems that have such a mode. No secret is stored, and `record` stores no command line.
- **Hashing a large file is slow,** so the SHA-256 of a file is kept with its size and modification time and reused while they are unchanged.
- **The facts read from a file are derived data, kept with what read them.** Each `ModelFile` adapter names its reader and a version (`gguf/2`, `mlx/4`), raised with any change to what it reads. A lookup by file reads the header again when the stamp is new or when the kept facts name another reader, so a reader that learns more is never shadowed by what an older one kept. Facts kept before readers were recorded have none, and are read again. A header read is cheap; the SHA-256, the costly part, depends only on the bytes and is not redone. The store's format version stays a refusal: a model's file also holds its records and recommended facts, which are source data and are never dropped to rebuild.

### Untrusted input

- **Every value read from a header is bounded** before it is used: the count of entries, the length of a string and of an array, and the sizes derived from them. A header over a limit is an error, never a large allocation.
- **A recommended profile is bounded the same way,** and a value outside the range of its fact is refused.
- **The parsers are fuzz-tested** and property-tested, as the testing principles require of a parser of untrusted input.

### Criteria

Set before the work, as organisation 0007-product-development.md requires.

- **Behaviour:**
  - For Gemma 4 GGUF without shared KV, the explicit sliding pattern selects windowed or full head widths. `ModelStructure::cache_bytes_for_slots` uses separate engine capacities. Neither constant bytes per token nor dense prefix reuse follows from this layout. Compare both payloads independently with the runtime (see [the check](../../measurements/window/README.md)).
  - Header facts for the four models already measured (a dense model and hybrid models with recurrent layers) match, to the byte, the cache and recurrent buffers that llama.cpp logs for the same file and cache type.
  - Contract tests, one set for each port, pass for every adapter and for the fake. The store contract includes replacing one source's facts and leaving the others, in one write.
  - A recorded value is chosen by the rule above: the newest matching record wins, an older one stays, and a record with a missing condition is refused.
  - Import then lookup shows the facts with their source and layer; a second import from the same source replaces the first; two sources coexist and the newest answers; an empty list takes a source back; the file layer and the records are not touched; the same document twice is the same store. A table of accepted and refused documents, each refusal leaving the store unchanged, and a mutation fuzz of the parser; the input schema and the parser accept and refuse the same documents.
  - A product that only has the libraries can find a model's facts, record a value, import a profile and read them back: `recipebook-consumer` does exactly this.
- **Tests that need a model file** are opt-in and use files pinned by version and SHA-256 (the project's testing principles). They run in the 30-minute group. Every other test needs no model, and runs in the 5-minute group.
- **Compatibility:** macOS, Linux and Windows: tests on macOS, a container on Linux, and a lint of a Windows build, as the project names. Both engines are served through facts.
- **Publish:**
  - It still meets the compatibility principle, with the MLX adapter.
  - Its API has not changed while the products of its own family were its only users.
  - The repository is checked for secrets and internal paths, and the name is checked again on crates.io, Homebrew and `chrysopoet/`.

### How the repositories work together

Each product that uses recipebook depends on it through a path dependency while they are developed side by side, and through a git tag once it is stable. It composes the adapters it wants. A product that has facts of its own, or another source of them, uses recipebook through a port in its own core.

### Supported systems and tests

macOS, Linux and Windows. It drives no inference engine. Windows behaviour is not verified until the tests run there, as the project says.

## Consequences

**Positive**
- A fact about a model is read in one place, and every product asks the same component.
- A file that is renamed or copied keeps its facts, and a measurement is tied to the exact file it was made on.
- A second model format or another source of facts is one adapter.
- The product is usable alone: `recipebook show model.gguf` needs nothing else.
- Recommended values have one way in, bounded and checked, and not a hand-edited file. Sources stay separate products, so recipebook keeps no network and no keys. A source can take back what it said, and one source cannot overwrite another's advice.
- The GGUF adapter has one job, reading a file, with no knowledge of a third party's store.

**Negative**
- The SHA-256 of a model file takes time the first time it is read, and a file that changed after it was read, with the same size and time, would be missed.
- A caller that gives few conditions can get a value that was measured under conditions it did not mean. It must give the conditions it cares about.
- Effective context is comparable only when the probe and context size match, so values from different probes do not mix.
- recipebook trusts the product that calls `import` to have checked where a profile came from. A product that does not check lets anything in, within the bounds. A recommended fact can say the opposite of the file, as it is meant to; a wrong one is found only by comparing it to the file's.
- A user who wants recipebook to find a model by Ollama's name must find its file first.

## Alternatives considered

- **Key facts by file name.** Simple, but a renamed file loses its facts and two different files with one name share them. Rejected.
- **Facts about known models written into the code.** The list grows with every model, and each new model needs a release. Rejected, and the principle holds for every product.
- **Store measurements per workspace.** A model's speed does not depend on the project, so it would be measured and kept again for each project. Rejected.
- **recipebook measures.** It would need to start engines and bring a measurement runner into a component that every product uses. Rejected: the measuring product records the result, and recipebook stays small.
- **The median of a group wins, not the newest.** Smoother, but it needs several runs under identical conditions, and a single new run could not correct an old one. Rejected.
- **A product reads a measurement store directly, for the measured layer.** It would tie recipebook to one store and its format. Rejected: `record` is the only way in.
- **A database.** Handles many records, but the records of one model are few, and plain files can be read, copied and shared by a user. Rejected.
- **recipebook fetches profiles from a place it knows.** It would need a network, a list of places and keys, and every product that uses it would carry them. Rejected.
- **recipebook verifies signatures.** It would need a cryptographic library and a way to hold keys, in a component that depends on nothing. Rejected: the product that fetches is the one that knows whom it trusts.
- **Keep editing the recommended list in the file by hand.** It works for one person, and gives no bounds, no source and no way to take back. Rejected.
- **A folder that recipebook reads on every lookup.** A read of many files on the hot path, and no moment at which a document is checked. Rejected for an explicit call.
- **One recommended list per model, replaced whole.** Simple, but one source would erase another's advice. Rejected for a list per source.
- **Keep read facts until the file's stamp changes.** What recipebook did first. A new release that reads more from a header (the facts of [ADR t6fn](2026-12-03-203009-t6fn-chat-template-embedding-vocabulary-and-hidden-size-facts.md)) left those facts absent for every file already seen. Rejected for a reader version.
- **The crate's version as the reader's version.** Needs no hand-kept number, but the version changes only at a release, and not with a change to the reader between releases. Rejected for a number raised with the reader.
- **Read the header on every lookup.** Never stale, but a header read is file I/O on every lookup, and an MLX folder is several files. Rejected for reading again only on a new stamp or reader.
- **Read Ollama's manifests and blobs,** so a model can be named as in Ollama. Rejected: it couples recipebook to a folder layout another product owns, and the project no longer uses Ollama.
