---
number: 0001
title: "recipebook: facts about each model"
type: decision
status: Approved
date: 2026-12-03
amends: []
needs: []
---
# ADR 0001: recipebook: facts about each model

## Context

How a model runs depends on facts about the model: the memory its cache takes for each token, whether a prefix of a prompt can be reused, how fast it reads and writes at a given depth, and how much context it keeps useful. Today these facts are read in several places, each from the model's file or from a measurement, and a second inference engine or product would find and repeat each of them.

- **Several products need the same facts.** A fit calculator needs memory per token, a driver of engines needs it for its budget, a prompt builder needs the effective context and the prefix reuse, a router needs the speeds.
- **Some facts are in the file, some are measured.** The header of a model file gives the architecture, the layers and the cache sizes without loading the model. Speeds and the effective context exist only after a measurement, and they depend on the machine, the engine and the cache type.
- **A model file is untrusted input.** It comes from a download, and its header is read before anything else is known about it.
- **A model's name is not its identity.** A renamed file is the same model, and two files with one name may not be.

The decisions below are proposed, with the open decisions 12 and 13 of the plan, and are for the user to approve.

## Decision

**Stage:** incubating, from the day this ADR is approved. Until then the product has not started.

### What it is

- **recipebook reports facts about a model, and decides nothing.** It reads what a model's file says, keeps what was recommended and what was measured, and answers "what is known about this model, under these conditions". What to do with a fact (a budget, a context length, a placement) is for the product that asks.
- **It never measures and never runs a model.** A measurement is made by another product and handed to `record`. It depends on no other product, so any product may use it.
- **Facts are keyed by the SHA-256 of the model file,** so a renamed file matches and a changed file does not.
- **It holds no fact about a named model in its code.** A value comes from the file, from a recommendation file, or from a recorded measurement.

### Layers

A later layer overrides an earlier one for the same fact. Each value says which layer it came from, so a caller can tell derived from measured.

1. **File:** derived from the model file's header, with no model loaded.
2. **Recommended:** values from a profile file that someone ships, such as the user or the publisher of a model. Every value is untrusted and is checked against bounds before it enters a profile.
3. **Measured:** values recorded through `record`, each with the conditions it holds under.

### Facts

| Fact | Layer it first comes from |
|---|---|
| File size, architecture, mixture of experts or not, context length the model was trained for, licence | file |
| `cache_bytes_per_token` for a cache type, counting only the layers that keep a cache | file |
| Recurrent state size, for models with recurrent layers | file |
| `prefix_reuse`: dense, or hybrid with checkpoints | file |
| Speeds: generation and prompt reading, at a stated depth | measured |
| **Effective context** (decision 12 of the plan) | measured |

- **Effective context** is a context size, in tokens, at which a recall probe passes, for one model file, cache type and engine. recipebook does not define or run the probe. A value is recorded with the probe's name and version and the context size it tested, so two values are comparable only when those match.
- **The chat template's rules** (such as whether thinking can be switched off) are a later fact. They are added when a product needs them, in their own ADR.
- **A fact that cannot be derived is absent, not guessed.** A lookup says "unknown" for it, so a caller never takes an estimate for a measurement.

### How measured facts arrive (decision 13 of the plan)

- **Only through `record`.** A record has the model's SHA-256, one fact with its value and unit, the time it was measured, and its conditions: engine and its version, machine, cache type and context size. A record with a missing condition its fact needs is refused.
- **A record is never changed or removed.** Records are kept, and a lookup chooses among them.
- **The newest wins.** For a lookup, a record matches when every condition the caller gave equals the record's. Among the matching records of a fact, the newest is the answer. A caller that gives fewer conditions gets the newest across more of them.
- **The caller of `record` is the product that measured.** The agent benchmark calls it directly, so it depends on recipebook. A measurement store may be where the measuring product kept its runs, but recipebook reads none of it.

### Interface

- **Core, `recipebook`:** the domain types (a model identity, a fact with its layer, a record with its conditions, a profile), the rules that derive each file fact from a header's values, and the ports it needs. The calls are verbs: `lookup` (the profile of a model, for given conditions), `record` (add a measured value), `list` (the models it knows).
- **Ports:**
  - `ModelFile`: identify a file (its SHA-256 and size) and read its header facts. One adapter for each model format.
  - `ProfileStore`: keep the recommended profiles and the records.
- **Errors** are cases a caller can match: unknown model, unreadable file, not a supported format, header over its limits, invalid record, missing condition, and store failure. They say what happened and carry no flag or command. The command adds what to do next.
- **Command:** `recipebook show FILE` prints a model's facts, `recipebook record` adds a measured value, `recipebook list`, and `recipebook schema`. Every command that prints data has `--json`, as the command-line rules say.

### Crates

Named under organisation ADR 0001.

| Crate | Is | Depends on |
|---|---|---|
| `recipebook` | The core: types, derivation rules, the ports, `lookup`, `record` and `list` | nothing |
| `recipebook-gguf` | The adapter of `ModelFile` for GGUF files: a bounded, fuzz-tested header reader, and the SHA-256 | `recipebook` |
| `recipebook-fs` | The adapter of `ProfileStore`: plain versioned JSON files, written by renaming a finished copy into place | `recipebook` |
| `recipebook-cli` | The `recipebook` command, an adapter that holds no logic another caller would need | `recipebook`, `recipebook-gguf`, `recipebook-fs` |
| `recipebook-testkit` | Fake adapters, and the contract each adapter of a port passes | `recipebook` |
| `recipebook-consumer` | No code: tests that use only the library crates, as another product would | none (its tests use the library crates) |

- **Every library crate** has `#![warn(missing_docs)]`.
- **A test of the dependencies** fails on one a crate must not have.
- **The adapter for MLX's model format** is a second `ModelFile` adapter, `recipebook-mlx`, created when its piece starts. See Criteria.

### Data and access

- **The data is not per workspace.** A model's facts and its speeds on a machine do not depend on a project, so the store is in `~/.chrysopoet/recipebook/`, the folder for what a product keeps that is not per project.
- **Plain files, versioned.** One JSON file for each model, named by its SHA-256, holding its recommended values and its records. The file carries a format version, and an unknown version is refused, not guessed. The format is described by the `schema` command.
- **The files are readable by their owner only,** on systems that have such a mode. No secret is stored, and `record` stores no command line.
- **Hashing a large file is slow,** so the SHA-256 of a file is kept with its size and modification time and reused while they are unchanged.

### Untrusted input

- **Every value read from a header is bounded** before it is used: the count of entries, the length of a string and of an array, and the sizes derived from them. A header over a limit is an error, never a large allocation.
- **A recommended profile is bounded the same way,** and a value outside the range of its fact is refused.
- **The parser is fuzz-tested** and property-tested, as the testing principles require of a parser of untrusted input.

### Criteria

Set before the work, as organisation 0007-product-development.md requires.

- **Behaviour:**
  - Header facts for the four models already measured (a dense model and hybrid models with recurrent layers) match, to the byte, the cache and recurrent buffers that llama.cpp logs for the same file and cache type.
  - Contract tests, one set for each port, pass for every adapter and for the fake.
  - A recorded value is chosen by the rule above: the newest matching record wins, an older one stays, and a record with a missing condition is refused.
  - A product that only has the libraries can find a model's facts, record a value and read it back: `recipebook-consumer` does exactly this.
- **Tests that need a model file** are opt-in and use files pinned by version and SHA-256 (the project's testing principles). They run in the 30-minute group. Every other test needs no model, and runs in the 5-minute group.
- **Compatibility:**
  - macOS, Linux and Windows: tests on macOS, a container on Linux, and a lint of a Windows build, as the project names.
  - The three engines are served through facts: llama.cpp and Ollama use GGUF files (Ollama keeps them as files in its own folder), so the GGUF adapter reads both. MLX models are not GGUF, so **publishing waits for the MLX adapter**.
- **Publish:**
  - It still meets the compatibility principle, with the MLX adapter.
  - Its API has not changed while the chrysopoet products were its only users.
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

**Negative**
- The SHA-256 of a model file takes time the first time it is read, and a file that changed after it was read, with the same size and time, would be missed.
- A caller that gives few conditions can get a value that was measured under conditions it did not mean. It must give the conditions it cares about.
- Effective context is comparable only when the probe and context size match, so values from different probes do not mix.
- Publishing waits for a second format adapter.

## Alternatives considered

- **Key facts by file name.** Simple, but a renamed file loses its facts and two different files with one name share them. Rejected.
- **Facts about known models written into the code.** The list grows with every model, and each new model needs a release. Rejected, and the principle holds for every product.
- **Store measurements per workspace.** A model's speed does not depend on the project, so it would be measured and kept again for each project. Rejected.
- **recipebook measures.** It would need to start engines and bring a measurement runner into a component that every product uses. Rejected: the measuring product records the result, and recipebook stays small.
- **The median of a group wins, not the newest.** Smoother, but it needs several runs under identical conditions, and a single new run could not correct an old one. Rejected for now. Revisit it if the newest proves noisy.
- **A product reads a measurement store directly, for the measured layer.** It would tie recipebook to one store and its format. Rejected: `record` is the only way in.
- **A database.** Handles many records, but the records of one model are few, and plain files can be read, copied and shared by a user. Rejected.

## Open questions

- **Sharing profiles.** A user can copy a profile file. Whether a command imports a recommended profile, and how a downloaded one is checked beyond its bounds, is decided when a source of recommendations exists.
- **Concurrent `record` calls** from several processes: how the store serialises them, such as a lock file or an append-only file per record. Decided with the first piece that writes records.
- **The probe for effective context** is defined by the product that measures it, not here. This ADR only says how its result is stored.
