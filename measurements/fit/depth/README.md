# Prompt cost with a retained prefix

On a 24 GiB Apple M5 Pro, reserve llama-bench and use the offline cr8ops
assets. The runner leases build 13580, Qwen3 Embedding 0.6B Q8_0 and
Qwen3.5 9B Q6_K. The version digests are pinned in bench.py. No server
or network is needed. Budget 20 minutes, two smoke cases, one retry of
those cases after a correction and 96 measured calls. Run sequentially.
Each process uses four CPU threads, default GPU placement, f16 KV,
batch and microbatch 512 and a 60 second child limit. Stop on host pressure.

```sh
export LEDGERBOOK_DB="$HOME/.chrysopoet/workspaces/chrysopoet/ledgerbook/ledgerbook.db"
python3 measurements/fit/depth/bench.py control
cr8st --workspace chrysopoet scratch run depth -- sh measurements/fit/depth/run.sh smoke
cr8st --workspace chrysopoet scratch run depth -- sh measurements/fit/depth/run.sh spec
```

The control must accept a known duration and reject the wrong retained depth.
Require both smoke cases to complete. Cold skips the benchmark warmup.
Warm uses its default warmup in the same process. Neither flushes the OS
file cache. Record the single prompt sample separately from process wall
time. Use three process repetitions per cell. Compare at 64 and 128 fresh
tokens across 0, 256, 512 and 1024 retained tokens. Hold out depth 512.
Fit the dense model per warmup mode and fresh length, comparing a constant
rate with linear interpolation between adjacent training depths. Withhold
the entire hybrid model to test transfer. Report relative error against
observed medians and the observed range. No extrapolation beyond the grid.

## Result

Smoke batch `20261227T184452-7181` passed both cases. Run
`python3 measurements/fit/depth/report.py 20261227T184522-e25b` with the same
database for the 96 trials at `a6358fd`. The report checks all 32 cells
and uses the median training duration for the fixed-span constant rate.
Each error divides the absolute difference by the observed duration.

| Held out | Warmup | Constant median error | Curve median error |
| --- | --- | ---: | ---: |
| Dense depth 512 | Off | 6.91% | 1.48% |
| Dense depth 512 | On | 5.61% | 1.16% |
| Hybrid, all depths | Off | 88.57% | 88.00% |
| Hybrid, all depths | On | 88.54% | 88.02% |

Depth helped in all four withheld dense cells. For example, warm depth
512 with 64 fresh tokens ranged from 13.929 to 14.505 ms. The curve gave
14.482 ms. The same hybrid cell ranged from 114.787 to 115.237 ms.
Use a separate calibration for each model, engine build and cache type.
Size, quantization and model purpose also changed, so the transfer error
cannot be attributed to hybrid layers. These ranges are three observations,
not confidence intervals. The benchmark supplies the prefix. A server may
replay it after an edit. No prefix matching or restore time was estimated.
