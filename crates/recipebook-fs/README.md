# recipebook-fs

The adapter of `ProfileStore`: plain versioned JSON files in a folder. It holds no decision: which fact wins is the core's.

## Where the store is

`location(flag, env)` says: the folder from the flag, else the environment variable `RECIPEBOOK_DIR`, else `~/.chrysopoet/recipebook` (from `HOME`, or `USERPROFILE`). It is not per workspace: a model's facts do not depend on a project.

## Layout

| Path | Holds |
|---|---|
| `models/<sha256>.json` | For one model: the facts read from its file, its recommended facts, and its records, oldest first |
| `identities.json` | The identity worked out for each file, by real path, size and modification time. At most 4,096; the oldest are forgotten first |
| `.lock` | The lock that serialises writers |

Every file has `"version": 1`. An unknown version is refused with `unsupported_store_version`.

## Promises

- **A write is atomic:** a finished copy is written beside the file and renamed into place, so a reader sees the old file or the new one.
- **Writers do not lose each other's work:** each change is read, changed and written under an exclusive lock on `.lock`.
- **Records are never changed or removed.** The adapter only appends.
- **Private:** folders are `0700` and files `0600` on systems that have such a mode.
- **A model's file facts include which cache types their figures hold for,** so a store written for one format is read back as it was.
- **Nothing stored is trusted:** a file is read as input. A record is checked as a new one would be; a file over 64 MiB, a wrong kind or a missing field is a `store_failed`, never a guess.

## Recommended facts

The `recommended` list of a model's file holds facts like a record's, with `fact`, `value` and optional `conditions`, `measured_at_ms` and `source`. Its layer is always recommended. `Recipebook::import` writes it, through `replace_recommended`, which swaps the facts of one source in one write under the lock; a person can still edit the file, and a fact with no source is never replaced by an import.

## Decided by

[ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md) and [ADR r3kq](../../docs/adr/2026-12-03-203009-r3kq-recipebook-facts-about-each-model.md).
