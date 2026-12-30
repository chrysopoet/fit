"""One isolated MLX cache growth event, invoked by Ledgerbook."""
from importlib.metadata import version
import json
import subprocess
import sys


def grade(count, old, new, first, last):
    if old != count * 4096 or new != (count + 256) * 4096:
        raise ValueError("unexpected allocation")
    if first != (1, 2) or last != (3, 4):
        raise ValueError("wrong cache contents")
    return old + new


def control():
    assert grade(256, 1 << 20, 2 << 20, (1, 2), (3, 4)) == 3 << 20
    try:
        grade(256, 1 << 20, 2 << 20, (0, 0), (3, 4))
    except ValueError as exc:
        assert "wrong cache contents" in str(exc)
    else:
        raise AssertionError("accepted lost prefix")


def run(count, policy):
    if subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip() != b"1":
        raise RuntimeError("memory pressure")
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    if (version("mlx"), version("mlx-lm")) != ("0.32.5", "0.32.2"):
        raise ValueError("unexpected runtime")
    if policy == "zero":
        mx.set_cache_limit(0)
    elif policy != "default":
        raise ValueError("unknown pool policy")

    cache = KVCache()

    def append(length, value):
        shape = (1, 8, length, 128)
        cache.update_and_fetch(mx.full(shape, value, mx.float16),
                               mx.full(shape, value + 1, mx.float16))
        mx.eval(cache.keys, cache.values)
        mx.synchronize()

    append(count, 1)
    old = cache.nbytes
    mx.clear_cache()
    mx.reset_peak_memory()
    append(1, 3)
    peak, active, retained = mx.get_peak_memory(), mx.get_active_memory(), mx.get_cache_memory()

    def entry(index):
        return tuple(v[0, 0, index, 0].item() for v in (cache.keys, cache.values))

    payloads = grade(count, old, cache.nbytes, entry(0), entry(count))
    print(json.dumps(dict(verified=True, peak=peak, active=active,
                          retained=retained, payloads=payloads)))


if sys.argv[1] == "control":
    control()
else:
    run(int(sys.argv[1]), sys.argv[2])
