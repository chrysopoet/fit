#!/bin/sh
set -eu
case "$1" in
  smoke|spec)
    python3 measurements/fit/depth/bench.py control
    exec cr8st --workspace cr8ops asset run llama-b13580 -- sh "$0" runtime "$1"
    ;;
  runtime)
    export DEPTH_RUNTIME="$CR8ST_ASSET"
    exec cr8st --workspace cr8ops asset run qwen3-embedding-0-6b-q8_0 -- sh "$0" dense "$2"
    ;;
  dense)
    export DEPTH_DENSE="$CR8ST_ASSET"
    exec cr8st --workspace cr8ops asset run qwen3-5-9b-q6_k -- sh "$0" hybrid "$2"
    ;;
  hybrid)
    export DEPTH_HYBRID="$CR8ST_ASSET"
    exec ledgerbook spec run "measurements/fit/depth/$2.toml"
    ;;
  *) exit 2 ;;
esac
