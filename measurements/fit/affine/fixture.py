"""Generate a small local model and check the packed payload before serving it."""
import json
import os
from pathlib import Path
import subprocess
from importlib.metadata import version

import mlx.core as mx
from mlx_lm.models.qwen3 import Model, ModelArgs
from mlx_lm.utils import save_model, save_config
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def check(payload):
    if payload != 2 * 2 * 2 * 36 * 768:
        raise ValueError("unexpected packed allocation")


if (version("mlx"), version("mlx-lm")) != ("0.32.5", "0.32.2"):
    raise ValueError("wrong engine")
directory = Path(os.environ["AFFINE_MODEL"])
config = dict(model_type="qwen3", hidden_size=256, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, head_dim=64,
              vocab_size=128, intermediate_size=512, max_position_embeddings=4096,
              rms_norm_eps=1e-6, rope_theta=10000., tie_word_embeddings=True)
mx.random.seed(27)
model = Model(ModelArgs(**config))
model.set_dtype(mx.float16)
save_model(directory, model)
save_config(dict(config, eos_token_id=1), directory / "config.json")
tokens = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "the": 2}, unk_token="[UNK]"))
tokens.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokens, unk_token="[UNK]", eos_token="[EOS]")
tokenizer.save_pretrained(directory)
prompt = json.loads(Path("measurements/fit/affine/prompt.json").read_text())["prompt"]
if len(tokenizer.encode(prompt)) != 768:
    raise ValueError("wrong prompt length")
estimate = json.loads(subprocess.check_output(["sh", "measurements/fit/affine/estimate.sh", "4", "512"]))
check(estimate["estimate"]["cache_bytes"])
try:
    check(estimate["estimate"]["cache_bytes"] - 1)
except ValueError as exc:
    assert "unexpected packed allocation" in str(exc)
else:
    raise AssertionError("accepted an undersized allocation")
