---
number: 0004
title: "Importing recommended profiles: one bounded call, and the sources are other products'"
type: decision
status: Approved
date: 2026-12-03
amends: [0001]
needs: [0001, 0003]
---
# ADR 0004: Importing recommended profiles: one bounded call, and the sources are other products'

## Context

[ADR 0001](0001-recipebook-product.md) has three layers of facts: the file, recommended, and measured. The file layer is derived and the measured layer is written by `record`. The recommended layer has no way in: it is a list in a model's JSON file in the store, which a person can edit, and recipebook never writes it. ADR 0001 leaves open "whether a command imports a recommended profile, and how a downloaded one is checked beyond its bounds".

A recommendation is a profile that someone else made: a publisher's advice for a model, a set of results that someone chose to publish, or a person's own file. What it can say is the same as what any fact can say, such as a corrected template flag, an effective context, or a speed on a stated machine.

- **recipebook has no network and no trust model,** and it must stay small and depend on nothing. A fetcher or a verifier of signatures does not belong in it.
- **A profile that comes from outside is untrusted input.** It has to be bounded and checked as every other input is.
- **Several sources can speak about one model.** A new file from one source must replace that source's earlier advice, not another's.

## Decision

### What it is

- **recipebook offers one call to bring a recommended profile in: `import`.** It takes a profile document, checks it, and keeps its facts in the recommended layer of one model. It reads a file, standard input or a value in memory. It fetches nothing and sends nothing.
- **Where profiles come from is for other products.** A product that collects them, by fetching, by reading a folder or by publishing results, calls `import` with each one. Which product that is stays a decision of the owner, outside this ADR.
- **recipebook does not check who made a profile.** A product that fetches checks its source, and a signature if there is one, before it calls `import`. `import` checks only what the document says.

### The profile document

A JSON object, versioned like the store's files. Its input schema is in `recipebook schema`.

| Field | Is |
|---|---|
| `version` | the format's version, `1` |
| `model` | the model's identity, the SHA-256 of its file |
| `source` | a label for who made it, 1 to 256 characters, without control characters |
| `issued_at_ms` | when it was made, in milliseconds since the Unix epoch; the time of the call when absent |
| `facts` | a list, at most 256, each with `fact`, `value`, and `conditions` when the fact holds only under some |

- **Strict.** An unknown field, an unknown fact, a value of the wrong kind or out of its bounds, an invalid condition, or a second entry for the same fact under the same conditions is refused, with the document unchanged.
- **Bounded.** A document is at most 1 MiB, and nests no deeper than 4.
- **Any fact may be recommended,** including facts of the file, such as a flag of the chat template that the file's text gets wrong, and measurable facts, such as a speed. A recommended value is checked as a record is: it needs the conditions its fact needs when it is a measurable one.

### What it does

- **All or nothing.** A document is checked whole before anything is kept, and kept by one write.
- **A source's earlier facts for the model are replaced.** `import` keeps the facts of the same `source` for that model out of what it kept before, so a new file from a source is its whole advice and an empty `facts` list takes it back. Facts of other sources stay.
- **Importing the same document twice leaves the same store.**
- **Every recommended fact names its source,** and a profile shows it. Within the layer, as in ADR 0001, the newest answer wins: by `issued_at_ms`, and for equal times the later import.
- **A recommendation never changes the file layer or the records.** It only joins the layer between them.

### Interface

- **Core:** `Recipebook::import(document)` gives the model and how many facts were kept and how many replaced. The error cases are ones a caller can match: the existing `invalid_input`, `missing_condition` and `store_failed`, and `header_over_limit` is not used here; an over-size document is `invalid_input`.
- **Port:** `ProfileStore` gets `replace_recommended(model, source, facts)`, which swaps the facts of one source in one write. This amends ADR 0001's port. Every adapter and the fake have it, and the store contract tests it.
- **The facts of the recommended layer carry their source,** so `Fact` has an optional `source`, which is set for that layer only.
- **Command:** `recipebook import [--input FILE]`, from a file or standard input as `record` is, with `--json` and a stable schema. It stops with exit code 2 and names `--input` when standard input is a terminal.
- **Stored:** the model's file keeps each recommended fact with its source and its time.

### Tests

- **Contract:** every store replaces one source's facts and leaves the others, in one write.
- **The parser:** a table of accepted and refused documents, each refusal leaving the store unchanged; the input schema and the parser accept and refuse the same documents; a mutation fuzz of the parser.
- **Behaviour:** import then lookup shows the facts with their source and layer; a second import from the same source replaces the first; two sources coexist and the newest answers; an empty list takes a source back; the file layer and the records are not touched; the same document twice is the same store.
- **The consumer crate** imports and reads back with the libraries alone.

## Consequences

**Positive**
- Recommended values have one way in, bounded and checked, and not a hand-edited file.
- Sources stay separate products, so recipebook keeps no network and no keys.
- A source can take back what it said, and one source cannot overwrite another's advice.

**Negative**
- recipebook trusts the product that calls `import` to have checked where a profile came from. A product that does not check lets anything in, within the bounds.
- A recommended fact can say the opposite of the file, as it is meant to; a wrong one is found only by comparing it to the file's.
- The port has one more call, and the stored format of the recommended layer changes.

## Alternatives considered

- **recipebook fetches profiles from a place it knows.** It would need a network, a list of places and keys, and every product that uses it would carry them. Rejected.
- **recipebook verifies signatures.** It would need a cryptographic library and a way to hold keys, in a component that depends on nothing. Rejected: the product that fetches is the one that knows whom it trusts.
- **Keep editing the file by hand.** It works for one person, and gives no bounds, no source and no way to take back. Rejected.
- **A folder that recipebook reads on every lookup.** A read of many files on the hot path, and no moment at which a document is checked. Rejected for an explicit call.
- **One recommended list per model, replaced whole.** Simple, but one source would erase another's advice. Rejected for a list per source.

## Open questions

- **Which product collects recommendations,** and from where: a publisher's files, results that people publish, or both. The owner decides, and the plan has a step for it.
- **A signature scheme** for profiles that travel, which the collecting product defines.
- **Whether sources need a priority,** so that one outranks another whatever their times. For now the newest wins.
