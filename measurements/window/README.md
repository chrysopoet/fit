# Gemma 4 cache allocation

Compare the two KV payloads separately on the local 24 GiB Apple M5 Pro.
Use only build 13580 and the leased Gemma 4 12B QAT Q4_0 file. No server.
Budget one 256-token smoke cell and six checks (two prompt lengths,
three cache types), with one retry for harness changes, 90 seconds per
cell and 15 minutes total. One process at a time, four CPU threads,
flash attention, 512-token microbatch, no warmup. Stop on memory pressure.
The control must detect a mismatch even when combined bytes agree.

Use the shared `poet-eval` (formerly Ledgerbook) database and run from the product checkout.

```sh
export LEDGERBOOK_DB="$HOME/.chrysopoet/workspaces/chrysopoet/ledgerbook/ledgerbook.db"
cr8st --workspace chrysopoet scratch run gemwindow -- sh measurements/window/run.sh smoke
cr8st --workspace chrysopoet scratch run gemwindow -- sh measurements/window/run.sh spec
```

Batch `20261227T191030-58d5` passed the 256-token f16 smoke check.
In `20261227T191210-09ec`, four of six cells matched exactly. At 256 tokens
the q8_0 and q4_0 full-cache payloads are 2.125 and 1.125 MiB, beyond
the two decimals printed by the runtime. Both comparisons failed. The
repeat uses 512 and 2048 tokens so all twelve expected payloads are
exactly representable in the log. The comparator still requires equality.

All six cells in `20261227T191318-3943` at `bfe8320` matched both payloads.
At 2048 tokens f16 took 32 MiB full and 480 MiB sliding, q8_0 took 17
and 255 MiB, q4_0 took 9 and 135 MiB. The runtime supplied the slot
counts, including 1536 sliding slots for a 1024-token window. The
reader predicts payload bytes given those capacities, excluding overhead.

## MLX

Use Python with mlx 0.32.5 and mlx-lm 0.32.2. Budget six one-minute
cells and one repeat for corrections. No downloads or trained weights
are used in the run. Compare cache payloads on synthetic four-layer
Gemma 3, Gemma 4 and shared Gemma 4, after 128 or 512 input positions
and one decode update. Each runtime cache supplies its allocated length.

```sh
python3 measurements/window/verify.py control
cargo build --locked --offline -p poet-fit-mlx --example window_mlx
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 poet-eval spec run measurements/window/mlx.toml
```

Batch `20261227T191633-8cb0` at `6246321` matched both runtime payloads
in all six cells. With 512 positions and one decode update the full and
rotating buffers held 768 and 256 KiB for Gemma 3, 1536 and 256 KiB for
Gemma 4, and 768 and 128 KiB for Gemma 4 sharing its last two layers.
These checks cover allocated arrays, excluding allocator overhead and
the rest of the model. They do not measure throughput or process memory.
