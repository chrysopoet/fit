"""Cross-check one dense allocation on each side of an MLX conversion."""
from importlib.metadata import version
import json
import subprocess
import sys


def grade(expected, before, after):
    if (before, after) != expected:
        raise ValueError(f"allocation mismatch: {(before, after)} vs {expected}")
    return dict(verified=True, source=before, quantized=after, combined=before + after)


def control():
    assert grade((256, 72), 256, 72)["combined"] == 328
    try:
        grade((256, 72), 256, 64)
    except ValueError as exc:
        assert "allocation mismatch" in str(exc)
    else:
        raise AssertionError("ignored missing scales and biases")


def verify(bits, width, tokens):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, QuantizedKVCache
    if (version("mlx"), version("mlx-lm")) != ("0.32.5", "0.32.2"):
        raise ValueError("unverified runtime")
    config = json.dumps(dict(model_type="qwen3", num_hidden_layers=1,
                             num_attention_heads=4, num_key_value_heads=2,
                             head_dim=width, max_position_embeddings=4096))
    arrays = (mx.zeros((1, 2, tokens, width), mx.float16),
              mx.ones((1, 2, tokens, width), mx.float16))
    source = KVCache()
    source.update_and_fetch(*arrays)
    result = source.to_quantized(group_size=64, bits=bits)
    direct = QuantizedKVCache(group_size=64, bits=bits)
    direct.update_and_fetch(*arrays)
    mx.eval(source.keys, source.values, result.keys, result.values, direct.keys, direct.values)
    if result.nbytes != direct.nbytes or result.offset != tokens:
        raise ValueError("converted and direct allocations disagree")
    def predict(cache):
        raw = subprocess.check_output(["target/debug/examples/window_mlx", config,
                                       str(((tokens + 255) // 256) * 256), "0", cache])
        return int(raw.split()[0])
    expected = predict("f16"), predict(f"mlx_q{bits}_g64")
    print(json.dumps(grade(expected, source.nbytes, result.nbytes)))


if sys.argv[1] == "control":
    control()
else:
    verify(*map(int, sys.argv[1:]))
