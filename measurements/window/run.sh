#!/bin/sh
set -eu
case "$1" in
  smoke|spec)
    python3 measurements/window/verify.py control
    cargo build --locked --offline -p recipebook-gguf --example window
    exec cr8st --workspace cr8ops asset run llama-b13580 -- sh "$0" runtime "$1"
    ;;
  runtime)
    export WINDOW_RUNTIME="$CR8ST_ASSET"
    exec cr8st --workspace cr8ops asset run gemma-4-12b-it-qat-q4_0 -- sh "$0" model "$2"
    ;;
  model)
    exec ledgerbook spec run "measurements/window/$2.toml"
    ;;
  *) exit 2 ;;
esac
