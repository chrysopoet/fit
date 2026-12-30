"""Evaluate the frozen holdouts from a complete Ledgerbook depth batch."""
import collections
import itertools
import json
import statistics
import subprocess
import sys


def predictions(train, depth):
    if set(train) != {0, 256, 1024} or not 0 <= depth <= 1024:
        raise ValueError("outside the calibrated grid")
    left, right = (0, 256) if depth <= 256 else (256, 1024)
    fraction = (depth - left) / (right - left)
    curve = train[left] + fraction * (train[right] - train[left])
    return statistics.median(train.values()), curve


def cells(batch):
    raw = subprocess.check_output([
        "ledgerbook", "list", "--measurement", "proportion-depth",
        "--batch", batch, "--json", "--all",
    ])
    data = collections.defaultdict(list)
    revisions = set()
    for row in json.loads(raw)["runs"]:
        model, mode, d, n = row["group"].split("-")
        values = {item["name"]: item["value"] for item in row["observations"]}
        if values.get("completed") is not True or values.get("verified") is not True:
            raise ValueError("incomplete trial")
        revisions.add(row["conditions"]["revision"])
        data[model, mode, int(d), int(n)].append(values["prefill_ns"])
    expected = itertools.product(("dense", "hybrid"), ("warm", "cold"),
                                 (0, 256, 512, 1024), (64, 128))
    if (len(revisions) != 1 or set(data) != set(expected)
            or any(len(v) != 3 or min(v) <= 0 for v in data.values())):
        raise ValueError("incomplete or mixed grid")
    return data


def report(batch):
    data = cells(batch)
    print("model mode depth fresh observed_ms min_ms max_ms constant_ms curve_ms constant_APE curve_APE")
    errors = collections.defaultdict(list)
    for (model, mode, depth, fresh), samples in sorted(data.items()):
        if model == "dense" and depth != 512:
            continue
        train = {d: statistics.median(data["dense", mode, d, fresh]) for d in (0, 256, 1024)}
        flat, curve = predictions(train, depth)
        actual = statistics.median(samples)
        ape = [100 * abs(pred - actual) / actual for pred in (flat, curve)]
        errors[model, mode].append(ape)
        times = (actual, min(samples), max(samples), flat, curve)
        print(model, mode, depth, fresh, *(round(x / 1e6, 3) for x in times),
              *(round(x, 2) for x in ape))
    for group, pairs in sorted(errors.items()):
        print(*group, "median_APE", *(round(statistics.median(col), 2) for col in zip(*pairs)))


if __name__ == "__main__":
    assert predictions({0: 1, 256: 2, 1024: 5}, 512) == (2, 3)
    try:
        predictions({0: 1, 256: 2, 1024: 5}, 1025)
    except ValueError as error:
        assert str(error) == "outside the calibrated grid"
    else:
        raise AssertionError("extrapolated beyond the grid")
    report(sys.argv[1])
