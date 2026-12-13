# recipebook-profile

The profile document: the JSON form of a recommended profile, and the one place that reads it. A product that collects profiles parses what it fetched here and gives the result to `Recipebook::import`; the command does the same with a file. It depends on `recipebook` and a JSON library, and not on any adapter.

## Interface

| Item | Is |
|---|---|
| `parse(bytes, now_ms)` | Reads a document into a `ProfileImport`. `now_ms` is used when the document gives no time |
| `VERSION`, `MAX_DOCUMENT_BYTES`, `MAX_DEPTH` | The format's version, and the limits it is read with |

`parse` checks the document's shape, and `Recipebook::import` checks the rules of each fact, so a profile made by any other means gets the same checks.

## The document

`recipebook schema` prints it as JSON Schema, under `input.import`.

| Field | Is |
|---|---|
| `version` | `1` |
| `model` | the SHA-256 of the model's file |
| `source` | who made it, 1 to 256 characters |
| `issued_at_ms` | optional; the time of the call when absent |
| `facts` | at most 256, each with `fact`, `value` and optional `conditions` |

## What it refuses

An unknown field, a missing one, a version that is not `1`, a fact or condition that is not known, a value of the wrong kind, a document over 1 MiB or nested over 4 deep, and anything that is not a JSON object: all as `invalid_input`, and the whole document is refused. It never panics: a mutation fuzz test checks it.

## Decided by

[ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md).
