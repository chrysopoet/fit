# poet-fit-testkit

Fakes for the two ports, and the contract that every adapter of a port passes. It is a development dependency only.

| Item | Is |
|---|---|
| `FakeFiles` | A model format with files in memory. It counts hashes and header reads, and can refuse |
| `MemoryStore` | A store in memory that can fail on demand and take a recommended profile |
| `store_contract(make)` | What every `ProfileStore` does: records in order, a replaced file, identities by stamp |
| `model_file_contract(files, case)` | What every `ModelFile` does: accepts its own format and neither another nor an empty folder, a stable stamp and identity, the expected header facts, a reader named before a read that is the one the facts record, and the error for a missing or foreign file |
| `id`, `dense_facts`, `speed` | Small builders for tests |

An adapter's tests call the contract with a real file or folder. The core's tests use the fakes.

## Decided by

[model-facts](../../docs/adr/model-facts.md) and [format-readers](../../docs/adr/format-readers.md).
