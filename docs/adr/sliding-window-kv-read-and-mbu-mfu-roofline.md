+++
id = "chrysopoet/fit/sliding-window-kv-read-and-mbu-mfu-roofline"
area = "product"
needs = ["chrysopoet/fit/verified-recipe-catalog-and-hybrid-kv"]

[[claim]]
id = "c1"
text = "poet-fit-calc::kv_decode models tiled sliding-window vs full-context layer patterns (SSSL, SL, SSL, final layer L), separating stored kv_bytes_per_token from active decode-step kv_read_bytes (capped at min(ctx, window) per layer) and piecewise prefill FLOPs, emits dual MBU%/MFU% batch-sweep roofline summaries with a single-line JSON footer compatible with poet-fit record, and preserves 0.000 us / 0-byte cross-crate parity with lab-arch."
+++
# Sliding-Window KV-Read Accounting and Dual MBU/MFU Roofline Modeling

## Current State

Planned (`2027-01-02`, horizon `later`), informed by firsthand inspection of `karpathy/nanochat` (`nanochat/gpt.py` tiled `SSSL` window patterns + `scripts/infer_bench.py` MBU/MFU sweeps):

- `poet-fit-calc::kv_decode` currently models hybrid **linear-SSM / full-attention** layer ratios (`c2` of `verified-recipe-catalog-and-hybrid-kv`).
- Modern local models (such as Gemma 2/3, Mistral, and `nanochat` `SSSL`) introduce a second hybrid axis: **sliding-window vs full-context attention layers**. Once `context_len > window`, per-decode KV bandwidth read (`Σ 2 * n_kv * head_dim * dtype_bytes * min(ctx, window_i)`) diverges sharply from naive full-context KV storage, and prefill attention FLOPs follow a piecewise ramp (`w(w+1)/2 + (N-w)w`).
- Exposing explicit `kv_bytes_per_token` vs `kv_read_bytes(context_len)` alongside dual MBU% (small-batch bandwidth bound over `weight_bytes + B * kv_read_bytes`) and MFU% (prefill and large-batch compute bound) batch sweeps with a machine-readable JSON footer line keeps `poet-fit` accurate for hybrid SWA architectures.

## Verification

- `c1`: delivered by `chrysopoet/fit/model-swa-kv-read-bytes-and-mbu-mfu-sweep`; offline unit tests verify dense equivalence (`L`-only), tiled `SSSL`/`SL` window caps, piecewise prefill FLOPs, dual MBU/MFU batch crossover, JSON-footer schema roundtrip, and `0.000 us` / `0-byte` parity with `lab-arch`.
