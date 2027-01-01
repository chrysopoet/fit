# Checking the archived memory predictions

From the product root run `sh measurements/fit/accuracy/check.sh` with `jq` and
`poet-eval` (formerly `ledgerbook`) on `PATH`. The original `proportion` workspace supplies the
historical archive (`LEDGERBOOK_DB` points to a copy). No inference service runs.

Each output object names a group and its peak metric, gives each run ID
and both figures in MiB, and includes `poet-eval`'s median absolute error
and maximum signed error. Both percentages divide by the prediction.
A positive signed error means the engine used more than predicted.
Use the exit status to judge the whole grid. A failure can follow some output.

The live specs in `measurements/proportion`
start a new engine per run and discard one warmup. Keep those live runs
in a separate workspace from the historical archive. Each selected group
must have three successful paired readings.

| Spec | Conditions | Groups | Largest median error | Largest signed error |
| --- | --- | ---: | ---: | ---: |
| `llamacpp-memory.toml` | 200 MiB buffers, resident peak | 24 | 2.743% | −0.103% |
| `mlx-step-check-*.toml` | adr-0008, footprint | 28 | 32.079% | −0.143% |
| `mlx-memory.toml` and `mlx-memory-long.toml` | default step 2,048, cache plus 2,100 MiB, footprint | 5 | 23.942% | −0.132% |

The llama.cpp grid spans four models, three contexts and two cache types.
Every median must be at most 5%. Both engines require every signed error
to be at most 1%. The MLX grid covers [`poet-fit-calc`](../../../crates/poet-fit-calc/README.md).
The default-step archive supplies five cells absent from the explicit-step
specs. Other exploratory contexts are outside that table, including Qwen3
4B at 8,192 tokens where runs 344–346 failed. This checks historical
predictions only. It cannot certify a new binary or a different machine.

## Which MLX step to supply

The checker matches the group to the recorded model, context and step.
It checks both the server and prediction commands for the same step,
including omission on both sides for the five default groups.

| Explicit step in tokens | Groups | Largest median error | Largest signed error |
| ---: | ---: | ---: | ---: |
| 512 | 11 | 20.921% | −0.211% |
| 1,024 | 11 | 30.235% | −0.143% |

Each step covers four smaller models at 4,096 and 16,384 tokens and
three larger models at 4,096. Both steps pass the signed limit. The
median errors show why the estimates still need a margin for each step.

Supply the configured step from the launch command. In the
[mlx-lm 0.32.2 distribution](https://pypi.org/project/mlx-lm/0.32.2/),
`mlx_lm/server.py` passes `--prefill-step-size` (default 2,048) to
single and batched generation. The health and model endpoints and the
usage fields in streaming and ordinary completions omit the setting.
Progress logs count processed tokens, which can include a partial step.
This is a source check of that release only.
