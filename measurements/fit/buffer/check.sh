#!/bin/sh
set -eu
report() {
    batch=$1
    hash=$2
    m=proportion-mlx-smollm
    stats=$(ledgerbook summary --measurement "$m" --batch "$batch" --require-completed --observation proportion_estimate --json)
    rows=$(ledgerbook list --measurement "$m" --all --json)
    printf '%s\n' "$stats" "$rows" | jq -es -L measurements/fit/accuracy --arg batch "$batch" --arg hash "$hash" '
      include "accuracy";
      .[0].summaries[0].groups as $groups
      | [.[1].runs[] | select(.conditions.batch == $batch)] as $runs
      | if .[1].truncated or ($runs | unique_by(.id) | length) != 18
           or ($runs | length) != 18 or ($groups | length) != 6
        then error("incomplete grid") else . end
      | ("2048","4096") as $ctx | ("512","1024","2048") as $step
      | ($ctx + "-" + $step) as $name
      | [$groups[] | select(.group == $name)] as $s
      | [$runs[] | select(.group == $name and .conditions.weights == $hash
          and .conditions.context == $ctx and .conditions.step == $step
          and (.conditions.service | endswith("--prefill-step-size " + $step + "\""))
          and (.conditions."prediction.proportion_estimate" | contains("--context " + $ctx + " --prefill-step " + $step + " ")))] as $r
      | if ($r | length) == 3 and ($s | length) == 1 and ($s[0] | acceptable(false))
        then {batch:$batch, group:$name, median_error_pct:$s[0].predicted.error.median,
              max_signed_error_pct:$s[0].predicted.signed_error.max}
        else error("wrong weights, settings or prediction outside safety limit in " + $name) end'
}
report "${1:-20261227T232441-457a}" 80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1
report "${2:-20261227T232534-4249}" 140f7062828c061c91dfaf907037fe6df99ae2ba2c9b11addbb7afa712cb69a9
