# Gemma 4 cache allocation

Compare the two KV payloads separately on the local 24 GiB Apple M5 Pro.
Use only build 13580 and the leased Gemma 4 12B QAT Q4_0 file. No server.
Budget one 256-token smoke cell and six checks (two prompt lengths,
three cache types), with one retry for harness changes, 90 seconds per
cell and 15 minutes total. One process at a time, four CPU threads,
flash attention, 512-token microbatch, no warmup. Stop on memory pressure.
The control must detect a mismatch even when combined bytes agree.
