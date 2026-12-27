"""Run one small offline cache check using the installed MLX implementation."""
from importlib.metadata import version
import json
import subprocess
import sys

from verify import grade
import mlx.core as mx
from mlx_lm.models import gemma3_text, gemma4_text
from mlx_lm.models.cache import RotatingKVCache


def verify(shape, tokens):
    if (version("mlx"), version("mlx-lm")) != ("0.32.5", "0.32.2"):
        raise ValueError("unverified runtime")
    module = gemma3_text if shape == "third" else gemma4_text
    config = dict(model_type=module.__name__.split(".")[-1], hidden_size=128,
                  num_hidden_layers=4, intermediate_size=256, vocab_size=128,
                  num_attention_heads=4, head_dim=64, num_key_value_heads=2,
                  sliding_window=256, sliding_window_pattern=2,
                  max_position_embeddings=2048)
    if shape != "third":
        config.update(global_head_dim=256, num_kv_shared_layers=0,
                      hidden_size_per_layer_input=0, attention_k_eq_v=True,
                      num_global_key_value_heads=1)
    if shape == "shared":
        config.update(num_kv_shared_layers=2,
                      layer_types=["full_attention", "sliding_attention"] * 2)
    raw = json.dumps(config)
    model = module.Model(module.ModelArgs(**config))
    caches = model.make_cache()
    slots = [set(), set()]
    sizes = [0, 0]
    for layer, cache in zip(model.layers, caches):
        attn = layer.self_attn
        kind = int(isinstance(cache, RotatingKVCache))
        initial = mx.zeros((1, attn.n_kv_heads, tokens, attn.head_dim), mx.float16)
        cache.update_and_fetch(initial, initial)
        last = mx.ones((1, attn.n_kv_heads, 1, attn.head_dim), mx.float16)
        cache.update_and_fetch(last, last)
        mx.eval(cache.keys, cache.values)
        slots[kind].add(cache.keys.shape[2])
        sizes[kind] += cache.nbytes
    (full,), (sliding,) = slots
    expected = subprocess.check_output(["target/debug/examples/window_mlx",
                                        raw, str(full), str(sliding)])
    print(json.dumps(grade(list(map(int, expected.split())), sizes)))


if __name__ == "__main__":
    verify(sys.argv[1], int(sys.argv[2]))
