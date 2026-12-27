# MLX affine KV payloads

Use Python with mlx 0.32.5 and mlx-lm 0.32.2 on Apple Silicon. One M5 Pro
with 24 GiB, eight sequential cases, 45 seconds each, one retry for harness
errors. No model or server. Verify a good case and reject missing overhead
before running. Inputs have two heads and one layer. Test 64 and 128 values
per head and 255 and 257 tokens on either side of the allocation step.
Compare the original f16 cache and the packed cache with the reader, and
verify the converted array size against direct quantized allocation.

```sh
export LEDGERBOOK_DB="$HOME/.chrysopoet/workspaces/chrysopoet/ledgerbook/ledgerbook.db"
python3 measurements/affine/check.py control
cargo build --offline --locked -p recipebook-mlx --example window_mlx
HF_HUB_OFFLINE=1 ledgerbook spec run measurements/affine/spec.toml
```

Combined bytes count both live payloads. Allocator pools, conversion
temporaries and the rest of the model are outside this calculation.

All eight cells in batch `20261227T192248-d683` at `39f4160` passed.
At width 64, 255 tokens used 128 KiB for the source, 36 KiB for four
bits or 68 KiB for eight. At 257 tokens the three sizes doubled. Width
128 doubled each figure again. Direct and converted packed sizes agreed.
