"""Verify independent full and sliding KV payloads against llama-bench."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def grade(expected, measured):
    if expected != measured:
        raise ValueError(f"wrong KV allocation: {expected} vs {measured}")
    return dict(verified=True, full=expected[0], sliding=expected[1])


def control():
    assert grade([4, 80], [4, 80])["verified"]
    try:
        grade([4, 80], [80, 4])
    except ValueError as error:
        assert "wrong KV allocation" in str(error)
    else:
        raise AssertionError("accepted swapped payloads")


def verify(tokens, cache):
    runtime = Path(os.environ["WINDOW_RUNTIME"])
    model = Path(os.environ["CR8ST_ASSET"])
    if runtime.name != "702bcf3b69ad4cd5a3608d7947eb98f9cc3c27b1839f428c2ca759fef1e20e92":
        raise ValueError("wrong runtime")
    if model.name != "b56f0409301d5bac32f33d687e860db854433e7d7c7d4c7c74bc49968785a8f0":
        raise ValueError("wrong model")
    if subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip() != b"1":
        raise RuntimeError("memory pressure")
    run = subprocess.run([runtime / "llama-b13580/llama-bench", "-m", model, "-v",
                          "-p", tokens, "-n", "0", "-r", "1", "--no-warmup",
                          "-ctk", cache, "-ctv", cache, "-fa", "on", "-t", "4",
                          "-b", "512", "-ub", "512", "-o", "json"],
                         check=True, capture_output=True, text=True, timeout=90)
    row, = json.loads(run.stdout)
    if (row["build_number"], row["type_k"], row["type_v"], row["n_prompt"]) != (13580, cache, cache, int(tokens)):
        raise ValueError("wrong trial")
    logs = [line for line in run.stderr.splitlines() if "kv_cache" in line and "MiB" in line]
    allocations = re.findall(r"size =\s*([\d.]+) MiB.*?(\d+) cells.*?(\d+) layers", "\n".join(logs))
    if len(allocations) != 2:
        raise ValueError(logs[-5:])
    sizes = {int(layers): (slots, int(float(mib) * 2**20)) for mib, slots, layers in allocations}
    full, sliding = sizes[8], sizes[40]
    expected = subprocess.check_output(["target/debug/examples/window", model, cache, full[0], sliding[0]])
    print(json.dumps(grade(list(map(int, expected.split())), [full[1], sliding[1]])))


if __name__ == "__main__":
    if sys.argv[1] == "control":
        control()
    else:
        verify(*sys.argv[1:])
