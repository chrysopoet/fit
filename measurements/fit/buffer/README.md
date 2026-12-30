# Does the fixed MLX allowance fit a smaller model?

On one 24 GiB Apple M5 Pro, every SmolLM2-135M prediction exceeded
the service peak. The smallest median error across the twelve cells
was 50.841% of the prediction. [`recipebook-fit`](../../../crates/recipebook-fit/README.md)
gives each cell. The three step constants leave too much headroom for
this model. Changing only weight precision did not close the gap.
This pair shares an architecture and tokenizer. It cannot validate a
replacement rule across models.

Run `sh measurements/fit/buffer/check.sh` from the product root to replay
both batches without inference. Supply two batch IDs in original and
converted order to check a new pair. The check verifies the weight
hashes, full grid, matching steps and the current 1% safety criterion.
Swapping the archived IDs must fail.

## Reproduce

Use an isolated environment with mlx 0.32.5 and mlx-lm 0.32.2. Set
MODEL to the local HuggingFaceTB/SmolLM2-135M snapshot at
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2` and D to private scratch.
Use the project checkout layout for the two prompts. Verify 2047 and
4095 tokens with the model tokenizer before the one generated token.
Keep port 18082 free. Budget 4 GiB and five minutes per grid.

```sh
export MODEL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cargo build --locked --offline -p recipebook-cli
spec=measurements/fit/buffer/smollm.toml
ledgerbook spec check "$spec"
ledgerbook spec run "$spec" --cell 2048-512
ledgerbook spec run "$spec"
mlx_lm.convert --hf-path "$MODEL" --mlx-path "$D/q4" -q --q-bits 4 --q-group-size 64
export MODEL="$D/q4"
ledgerbook spec run "$spec" --cell 2048-512
ledgerbook spec run "$spec"
```

Smoke batches `20261227T232428-6000` and `20261227T232524-f80d` completed
three runs each and are excluded from the comparison. The prediction
must reject an unsupported prefill step such as 511.
