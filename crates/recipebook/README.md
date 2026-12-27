# recipebook

The core: the types, the rules that turn a model's structure into facts, `Recipebook`, which decides what is known, and the two ports it needs. It depends on nothing, and an adapter depends on it.

## Interface

Use `Profile::evidence` to retain trained and effective context separately,
along with known template constraints. Record the revision, snapshot and exact
conditions with each outcome. Missing facts stay unknown. A template's support
for tools does not imply an endpoint accepts structured output.

Use `calibration::Key` for a particular runtime configuration. Record the
source of each value. The host supplies machine and load identities and checks
that sources are trusted. A missing input, changed source or changed value
prevents reuse. The display name plays no part.

`tensors::weights` accepts a complete inventory and a loader's selected tensor
names. It counts unique stored payloads by verified storage identity. The upper
bound covers selected file bytes only. Runtime copies, precision conversion,
scratch buffers and resident memory require separate evidence.

| Call | Does |
|---|---|
| `Recipebook::lookup(model, conditions)` | The profile of a model, from its file or by its identity |
| `Recipebook::record(id, record)` | Adds a measured value, after checking it |
| `Recipebook::import(profile)` | Keeps a recommended profile in the recommended layer of its model: checked whole first, kept by one write, replacing the facts the same source gave before and leaving other sources, the file's facts and the records |
| `Recipebook::list()` | The models something is kept for |

| Port | Is |
|---|---|
| `ModelFile` | Says whether a path is in its format (`accepts`), identifies it and reads its header. One adapter per model format |
| `ProfileStore` | Keeps what was read from files, recommended facts (swapped one source at a time), records, and file identities |

`Formats` holds adapters in an order and is itself a `ModelFile`: a path goes to the first adapter that accepts it, and a path none accepts is `unsupported_format`. The product that composes recipebook chooses the adapters.

## Rules it owns

- **Layers:** file, then recommended, then measured. For each fact name the highest layer that answers wins, and in a layer the newest.
- **Answering:** a fact answers a question when it holds under every condition the caller gave, with the same value. Facts of the file hold under any condition.
- **Absent, never guessed:** a fact that cannot be derived or was never recorded is not in the profile.
- **Chat-template facts** (`thinking_switch`, `tool_calling`, `roles_alternate`, `system_first`) are found by one function, `chat_facts`, which searches a template's text for the phrases. A template is untrusted and is never run. A file with no template, or one over `MAX_TEMPLATE_BYTES`, has none of these facts: they are absent, not false. `embedding_model` says whether the file states a pooling type.
- **A file whose stamp is new** has its facts read again, so a change that its identity does not show, such as a template, reaches them.
- **Facts kept by another reader** are read again too. `FileFacts::reader` names the adapter's reader and its version, and `ModelFile::reader` names the one a read would use, without reading. Facts kept before readers were recorded have an empty reader, which matches none.
- **The facts and conditions** are one table each (`FACTS`, `Condition::ALL`) in `src/fact.rs`. Names, units, kinds and the conditions a record needs are read from them, and `recipebook schema` prints them.
- **The cache's bytes per token** are worked out from the layers: both keys and values, over the layers with a cache, in the cache type asked (f16 when none is). A sliding window, an unknown architecture, a partial block, or a cache type the format's figures do not hold for (`ModelStructure::cache_types`) gives no fact.
- **Allocated KV bytes** come from `ModelStructure::cache_bytes_for_slots`. Give the engine's full slot capacity and, for sliding attention, its sliding slot capacity including padding. This excludes recurrent state and other runtime buffers.
- **Errors** are `Error` variants with a constant `code()`; the codes come from one table. Messages carry detail and name no flag or command.

## Example

```rust
use recipebook::{Conditions, ModelRef, Recipebook};
use recipebook_fs::FsStore;
use recipebook_gguf::GgufFiles;

let book = Recipebook::new(GgufFiles, FsStore::open(&dir)?);
let profile = book.lookup(&ModelRef::File("model.gguf".into()), &Conditions::none())?;
```

## Decided by

[ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md), [ADR m9vb](../../docs/adr/2026-12-03-203009-m9vb-mlx-model-folders-and-the-formats-they-read.md) and [ADR t6fn](../../docs/adr/2026-12-03-203009-t6fn-chat-template-embedding-vocabulary-and-hidden-size-facts.md).
