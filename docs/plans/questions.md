# Open questions

- **Sharing profiles.** A user can copy a profile file. Whether a command imports a recommended profile, and how a downloaded one is checked beyond its bounds, is decided when a source of recommendations exists. (From ADR 1.)
- **Concurrent `record` calls** from several processes: how the store serialises them, such as a lock file or an append-only file per record. Decided with the first piece that writes records. (From ADR 1.)
- **The probe for effective context** is defined by the product that measures it, not here. This ADR only says how its result is stored. (From ADR 1.)
- **Quantized MLX caches:** their cache types and sizes, decided with the first product that runs one. (From ADR 2.)
- **Hybrid MLX models:** their recurrent state, decided when a model of that shape is checked against MLX. (From ADR 2.)
- **Embedding models in MLX:** whether the folder states anything that says a model is an embedding model, decided when one is checked. (From ADR 3.)
- **A template that says the same in other words:** more phrases are added when a real model needs them, with the template as a test. (From ADR 3.)
- **Which product collects recommendations,** and from where: a publisher's files, results that people publish, or both. The owner decides, and the plan has a step for it. (From ADR 4.)
- **A signature scheme** for profiles that travel, which the collecting product defines. (From ADR 4.)
- **Whether sources need a priority,** so that one outranks another whatever their times. For now the newest wins. (From ADR 4.)
- **A quantized MLX cache** remains ADR 0002's open question. (From ADR 5.)
- The GGUF keys for the vocabulary size and the embedding length, to be checked against the pinned files before implementation. (From ADR 6.)
