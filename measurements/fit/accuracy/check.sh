#!/bin/sh
# Read the historical Ledgerbook workspace from the product checkout.
set -eu
dir=$(dirname "$0")
jq -ne -L "$dir" 'include "accuracy";
  {runs:3, not_completed:0, predicted:{count:3, unit:"MiB", error:{median:5}, signed_error:{max:1}}}
  | acceptable(true)
    and ((.predicted.error.median = 5.01) | (acceptable(true) | not) and acceptable(false))
    and ((.predicted.signed_error.max = 1.01) | acceptable(false) | not)
    and ((.predicted.count = 2) | acceptable(true) | not)
    and ((del(.predicted.signed_error)) | acceptable(false) | not)' >/dev/null

jq -ne -L "$dir" 'include "accuracy";
  {group:"m_4096_prefill512", conditions:{model:"m", context:"4096", prefill:"512",
    service:"server --prefill-step-size 512",
    "prediction.proportion_estimate":"check --prefill-step 512"}}
  | step_matches("mlx-step-check")
    and ((.conditions.service = "server --prefill-step-size 1024") | step_matches("mlx-step-check") | not)
    and ((.conditions.service += " --prefill-step-size 512") | step_matches("mlx-step-check") | not)
    and ((.conditions."prediction.proportion_estimate" = "check") | step_matches("mlx-step-check") | not)
    and ((.group = "m_4096_prefill1024") | step_matches("mlx-step-check") | not)
    and ((.group = "m_4096" | del(.conditions.prefill) | .conditions.service = "server")
         | (step_matches("mlx-memory") | not)
           and ((.conditions."prediction.proportion_estimate" = "check") | step_matches("mlx-memory")))' >/dev/null

report() {
    measurement=$1
    shift
    summary=$(ledgerbook summary --measurement "$measurement" --observation proportion_estimate --json "$@")
    rows=$(ledgerbook list --measurement "$measurement" --all --json "$@")
    printf '%s\n' "$summary" "$rows" | jq -es -L "$dir" 'include "accuracy"; report'
}

report llamacpp-memory --condition llamacpp_buffers=200MiB
report mlx-step-check --condition mlx_buffers=adr-0008
report mlx-memory --condition mlx_buffers=cache+2100MiB
