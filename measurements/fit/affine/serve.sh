#!/bin/sh
set -eu
exec mlx_lm.server --model "$AFFINE_MODEL" --host 127.0.0.1 --port 18082 --prefill-step-size "$2" --kv-bits "$1" --kv-group-size 64 --quantized-kv-start 0
