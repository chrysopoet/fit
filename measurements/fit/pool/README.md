# Does limiting MLX's allocator remove the second cache?

Hypothesis: with the free pool disabled, a growing cache no longer needs
space for a second copy. Reject that hypothesis if the live peak still
includes the old and new arrays. Compare a default allocator with
`mx.set_cache_limit(0)` in fresh Python processes. This is a process-wide
setting, so the trial owns the process. It leaves service defaults alone.

On the M5 Pro with 24 GiB use mlx 0.32.5 and mlx-lm 0.32.2. No model or
server. One f16 KVCache with eight 128-wide heads, growing by one
position after exactly 8192 or 16384 positions. Reset the live peak just
before the last update, and observe live peak, active and retained bytes
after evaluation. Subtract neither input nor allocator overhead. Compare
the physical process footprint separately through Ledgerbook. Use three
interleaved repeats per case, up to 45 seconds each, one correction
batch if needed. Stop on host pressure. Reject missing or corrupted KV
entries before interpreting the sizes. A peak at or above the two KV
payloads disallows dropping the second copy on this evidence.

```sh
export LEDGERBOOK_DB="$HOME/.chrysopoet/workspaces/chrysopoet/ledgerbook/ledgerbook.db"
python3 measurements/fit/pool/probe.py control
HF_HUB_OFFLINE=1 ledgerbook spec run measurements/fit/pool/spec.toml
```

In batch `20261227T193427-89d4` at `bff0f84` all twelve checks passed.
At each size all three repetitions gave identical allocator counters.
The physical footprint is the median of the process tree peaks.

| Initial slots | Free pool | Retained bytes | Live peak bytes | Old + new bytes | Footprint MiB |
|---:|---|---:|---:|---:|---:|
| 8192 | default | 34607112 | 69210128 | 68157440 | 179.00 |
| 8192 | disabled | 0 | 69210128 | 68157440 | 178.47 |
| 16384 | default | 68161544 | 136318992 | 135266304 | 243.31 |
| 16384 | disabled | 0 | 136318992 | 135266304 | 243.83 |

The limit freed spare buffers after use. Both arrays still had to be
live together during growth. Keep the second copy in peak estimates.
The process readings include startup and vary across runs. This test
does not establish the speed or steady-state memory of an MLX server.
