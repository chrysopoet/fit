# Both errors come from poet-eval, in percent of the prediction.
def acceptable($llama):
  .runs == 3 and .not_completed == 0 and .predicted.count == 3
  and .predicted.unit == "MiB"
  and (.predicted.error.median | type == "number" and . >= 0 and ($llama == false or . <= 5))
  and (.predicted.signed_error.max | type == "number" and . <= 1);

def groups($measurement):
  if $measurement == "poet-fit-llamacpp-memory" then
    ("Qwen3-4B-Q4_K_M", "Devstral-Small-2-24B-Instruct-2512-Q3_K_S",
     "Qwen3.8-27B-UD-Q3_K_XL", "Qwen3.6-35B-A3B-UD-IQ3_S")
    + ".gguf_" + ("4096", "16384", "32768") + "_" + ("q8_0", "f16")
  else
    ("Devstral-Small-2-24B-Instruct-2512-4bit", "Qwen3.6-27B-4bit", "Qwen3.8-27B-4bit") as $large
    | $large + "_4096" + (if $measurement == "poet-fit-mlx-memory" then "" else ("_prefill512","_prefill1024") end)
  end;

def grid($measurement):
  [groups($measurement),
   (if $measurement == "poet-fit-mlx-step-check" then
      (("Qwen3-1.7B-4bit", "Llama-3.2-3B-Instruct-4bit", "Qwen2.5-7B-Instruct-4bit")
       + ("_4096", "_16384") + "_prefill" + ("512", "1024", "2048")),
      ("Qwen3-4B-4bit" + ("_4096", "_16384") + ("_prefill512", "_prefill1024"))
    elif $measurement == "poet-fit-mlx-memory" then "Qwen3-4B-4bit_4096", "Qwen3-4B-4bit_16384"
    else empty end)] | sort;

# Archived commands use space-separated flags and values.
def step_flag($flag; $value):
  if type != "string" or length == 0 then false
  else split(" ") as $args
    | [$args | keys[] as $i | select(.[$i] | startswith($flag))
       | [.[$i], .[$i+1]]]
      == (if $value == null then [] else [[$flag, $value]] end)
  end;

def step_matches($measurement):
  .conditions as $c
  | ($measurement == "poet-fit-mlx-step-check") as $explicit
  | ($explicit == ($c.prefill != null))
    and (.group == ($c.model + "_" + $c.context
       + (if $explicit then "_prefill" + $c.prefill else "" end)))
    and ($c.service | step_flag("--prefill-step-size"; $c.prefill))
    and ($c."prediction.fit_estimate" | step_flag("--prefill-step"; $c.prefill));

def pair($peak):
  . as $row | .observations | map({key:.name, value:.}) | from_entries
  | if .passed.value == true and .fit_estimate.kind == "predicted"
       and .fit_estimate.unit == "MiB" and .[$peak].unit == "MiB"
       and .fit_estimate.measured == .[$peak].value
       and (.[$peak].value | type == "number" and . > 0)
       and (.fit_estimate.predicted | type == "number" and . > 0)
    then {id:$row.id, predicted:.fit_estimate.predicted, observed:.[$peak].value}
    else error("invalid peak or prediction in run \($row.id)") end;

def report:
  .[0].measurement as $m | ($m == "poet-fit-llamacpp-memory") as $llama
  | (if $llama then "service_peak_memory" else "service_peak_footprint" end) as $peak
  | .[0].summaries[0].groups as $groups | .[1].runs as $runs
  | grid($m)[] as $name
  | [$groups[] | select(.group == $name)] as $summary
  | [$runs[] | select(.group == $name)
     | if $llama or step_matches($m) then pair($peak)
       else error("inconsistent prefill step in run \(.id)") end] as $pairs
  | if ($summary | length) == 1 and ($summary[0] | acceptable($llama))
       and ($pairs | length) == 3 and ($pairs | unique_by(.id) | length) == 3
    then {measurement:$m, group:$name, peak:$peak, pairs_mib:$pairs,
          median_error_pct:$summary[0].predicted.error.median,
          max_signed_error_pct:$summary[0].predicted.signed_error.max}
    else error("missing, incomplete or out of tolerance: \($name)") end;
