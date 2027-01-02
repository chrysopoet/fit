+++
id = "chrysopoet/fit/verified-recipe-catalog-and-hybrid-kv"
area = "product"
needs = []

[[claim]]
id = "c1"
text = "poet-fit imports offline pinned hardware recipe catalogs with withdrawn tombstones and explicit proxy-vs-native provenance, treating proxy hardware proofs as unverified relative to native measured overrides."

[[claim]]
id = "c2"
text = "poet-fit-calc models hybrid full-attention and linear/SSM layer ratios separately so KV-cache quantization savings apply strictly to full-attention layers while maintaining 0.000 us and 0-byte cross-crate parity with lab-arch."
check = "command cargo test --quiet --manifest-path Cargo.toml -p poet-fit-calc hybrid_kv"

[[claim]]
id = "c3"
text = "Native 24 GiB Apple Silicon co-execution measurements calibrate usable GPU wired headroom alongside concurrent poet-sandbox VM builds and establish explicit co-execution safety margins for poet-fit check."
+++
# Verified External Recipe Catalogs and Hybrid Linear/Full-Attention KV Sizing

## Current State

`poet-fit` resolves model facts across file, recommended, and measured layers, and `poet-fit-calc` models dense transformer KV-cache decode rooflines. External hardware catalogs (such as Sybil Solutions `local-ai-registry`) publish pinned recipes with 6-gate proof records, `withdrawn` tombstones, and `proxy` labels for sibling hardware, while newer hybrid models mix full-attention and linear/GDN/SSM layers where KV quantization only compresses the full-attention subset.

- **Hybrid linear/SSM vs full-attention KV sizing (`c2`, implemented):**
  - `poet-fit-calc::kv_decode` (mirrored byte-for-byte in `lab-arch::kv_decode`) adds `KvQuantFormat` (`Fp16`, `Int8PerHeadToken`, `Q8_0`, `Q4_0`, `MlxQ8G64`, `MlxQ4G64`, `Sub4Bit3BitG64`, `Sub4Bit2BitG64`), `HybridLayerSplit`, `HybridKvSizing`, `HybridKvCompressionReport`, `HybridDecodeEstimate`, `HybridPrecisionComparison`, and estimation/comparison functions (`estimate_hybrid_kv_sizing`, `compare_hybrid_kv_quantization`, `estimate_hybrid_kv_decode`, `compare_hybrid_kv_precision`).
  - Separates compressible full-attention KV bytes from fixed incompressible linear/GDN/SSM recurrent state bytes so net KV compression obeys Amdahl's bound (`net_savings = full_attention_savings * compressible_share <= theoretical_compression_ceiling`), reports naive-dense overstatement explicitly, matches `poet_fit::ModelStructure` with 0-byte drift, and maintains 0.000 us / 0-byte cross-crate parity with `lab-arch`.

## Rationale & Trade-offs

- Keeping recipe imports strictly offline and marking `proxy` proofs unverified prevents 48 GiB sibling-machine proofs (for example, ~17.7 GiB peak GPU residency) from over-promising headroom on a 24 GiB machine running concurrent coding-agent VMs.
- Modeling full-attention and linear/SSM layer counts separately avoids overstating KV quantization savings on hybrid architectures (e.g., ~31% hybrid net savings vs ~77% dense).

## Verification

- `c1`: delivered by `chrysopoet/fit/registry-recipe-import-and-proxy-audit` (offline parser, tombstone exclusion, and proxy-provenance unit/contract tests).
- `c2`: verified by `crates/poet-fit-calc/src/kv_decode.rs` unit tests, `crates/poet-fit-calc/tests/hybrid_kv_sizing.rs`, and mirrored byte-for-byte `lab-arch::kv_decode` parity tests (`0.000 us` / `0-byte` drift).
- `c3`: delivered by `chrysopoet/fit/native-24gib-coexec-recipe-validation` (interleaved `poet-eval` measurement under concurrent sandbox/build load).
