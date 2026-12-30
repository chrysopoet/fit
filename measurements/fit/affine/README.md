# Dense affine cache check

One Apple M5 Pro, 24 GiB. One synthetic two-layer Qwen3 model with seeded
f16 weights, one sequence of 768 tokens and one completion. Keep the setup
offline. Use the pinned MLX packages in an isolated environment, with
transformers and tokenizers. Reserve local port 18082 for the run.
One smoke case, then six fresh local MLX services across 4 and 8 bits
and the three supported prefill steps. Limit each to 90 seconds, with
one repeat for fixture corrections. Stop on memory pressure. Check the
packed bytes independently and reject an undersized value before running.

From the checkout in a managed scratch session with the shared Ledgerbook database:

```sh
export HF_HUB_OFFLINE=1 HF_HOME="$TMPDIR/hf" RECIPEBOOK_DIR="$TMPDIR/book"
export AFFINE_MODEL="$TMPDIR/fixture"
cargo build --offline --locked -p recipebook-cli
python3 measurements/fit/affine/fixture.py
ledgerbook spec run measurements/fit/affine/smoke.toml
ledgerbook spec run measurements/fit/affine/spec.toml
```

Compare service peak footprint to the CLI estimate. Reject any peak over
101% of the prediction. The inherited prefill constant is provisional.
This small fixture checks integration, without establishing accuracy on
trained models, other devices or later conversion thresholds.

The first smoke attempt (`20261227T192918-b1a7`) failed before inference.
Ledgerbook resolves the body file from the working directory. With the
checkout-relative path, `20261227T192934-b79e` completed all 768 positions.

All six cells in `20261227T193048-62c9` at `e7293f3` completed and
stayed within the one-sided 1% limit. Each entry is one fresh process.

| Bits | Prefill | Peak MiB | Estimate MiB |
|---:|---:|---:|---:|
| 4 | 512 | 132.72 | 1373.24 |
| 4 | 1024 | 134.91 | 1913.49 |
| 4 | 2048 | 136.86 | 2103.49 |
| 8 | 512 | 134.70 | 1373.62 |
| 8 | 1024 | 135.81 | 1913.87 |
| 8 | 2048 | 136.27 | 2103.87 |

The fixed f16 allowance dominates this small model. Do not reduce the
allowance on this evidence. Recipebook batch `20261227T192248-d683`
checked the packed arrays separately from process footprint.
