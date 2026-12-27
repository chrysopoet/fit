# Gemma 4 cache allocation

Compare the two KV payloads separately on the local 24 GiB Apple M5 Pro.
Use only build 13580 and the leased Gemma 4 12B QAT Q4_0 file. No server.
Budget one 256-token smoke cell and six checks (two prompt lengths,
three cache types), with one retry for harness changes, 90 seconds per
cell and 15 minutes total. One process at a time, four CPU threads,
flash attention, 512-token microbatch, no warmup. Stop on memory pressure.
The control must detect a mismatch even when combined bytes agree.

Use the shared Ledgerbook database and run from the product checkout.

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
