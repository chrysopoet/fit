"""One retained-prefix trial per Ledgerbook cell. No server or network."""
import json
import os
from pathlib import Path
import subprocess
import sys


RUNTIME = "702bcf3b69ad4cd5a3608d7947eb98f9cc3c27b1839f428c2ca759fef1e20e92"
MODELS = {
    "dense": "3a70a04c3a52d2c1f25a349b29eafe5f9c60cf54a2410286bc59603cc32858ce",
    "hybrid": "cda871e30ec6880712a1c6a455ed1d7699ebb51d5c4472835cdd61f64a864d7b",
}


def grade(rows, depth, fresh):
    row, = rows
    if (row["n_depth"], row["n_prompt"], row["n_gen"]) != (depth, fresh, 0):
        raise ValueError("unmatched prefix or suffix")
    if row["build_number"] != 13580 or (row["type_k"], row["type_v"]) != ("f16", "f16"):
        raise ValueError("wrong engine or cache")
    elapsed, = row["samples_ns"]
    if type(elapsed) is not int or elapsed <= 0:
        raise ValueError("invalid elapsed time")
    return {"elapsed": elapsed, "verified": True}


def control():
    good = dict(n_depth=128, n_prompt=64, n_gen=0, type_k="f16", type_v="f16",
                build_number=13580, samples_ns=[17])
    assert grade([good], 128, 64)["elapsed"] == 17
    try:
        grade([dict(good, n_depth=0)], 128, 64)
    except ValueError as error:
        assert str(error) == "unmatched prefix or suffix"
    else:
        raise AssertionError("accepted a missing prefix")


def run(model, mode, depth, fresh):
    root = Path(os.environ["DEPTH_RUNTIME"])
    weights = Path(os.environ["DEPTH_" + model.upper()])
    if root.name != RUNTIME or weights.name != MODELS[model]:
        raise ValueError("asset version changed")
    if subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip() != b"1":
        raise RuntimeError("host pressure")
    args = [root / "llama-b13580/llama-bench", "-m", weights, "-r", "1",
            "-p", fresh, "-d", depth, "-n", "0", "-ctk", "f16", "-ctv", "f16",
            "-b", "512", "-ub", "512", "-t", "4", "-o", "json"]
    if mode == "cold":
        args.append("--no-warmup")
    elif mode != "warm":
        raise ValueError("unknown warmup mode")
    raw = subprocess.check_output(args, timeout=60)
    print(json.dumps(grade(json.loads(raw), int(depth), int(fresh))))


if __name__ == "__main__":
    control()
    if sys.argv[1:] != ["control"]:
        run(*sys.argv[1:])
