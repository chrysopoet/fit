#!/bin/sh
set -eu
exec target/debug/recipebook check "$AFFINE_MODEL" --engine mlx --cache-type "mlx_q${1}_g64" --context 768 --prefill-step "$2" --budget 4GiB --json
