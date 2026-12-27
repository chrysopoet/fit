//! The facts of a real MLX model against what MLX holds for it: the criterion of ADR m9vb. The
//! test needs a downloaded model, so it is ignored by default and runs in the 30-minute group.
//!
//! The model is `mlx-community/Qwen3-0.6B-4bit` at revision `73e3e38d981303bc594367cd910ea6eb48349da8`
//! (the files `config.json`, `model.safetensors` (335 MB) and `tokenizer_config.json`). Download them into one new, empty
//! folder, then:
//!
//! ```sh
//! RECIPEBOOK_MLX_MODEL=/path/to/folder cargo test -p recipebook-mlx --test real_models -- --ignored
//! ```
//!
//! Each file is pinned by its SHA-256. The cache figure, 114,688 bytes for each token, was read
//! from `mlx-lm` 0.29.1 on `mlx` 0.29.3: the keys and values of a prompt of 1, 100 and 1,000
//! tokens. To check it against MLX itself, also set `RECIPEBOOK_MLX_PYTHON` to a Python that has
//! `mlx-lm`.

use std::path::PathBuf;
use std::process::Command;

use recipebook::{CacheType, ModelFile};
use recipebook_mlx::MlxFiles;
use sha2::{Digest, Sha256};

const CONFIG_SHA256: &str = "15d3ac26c043ae477273ed5802ee0f0b33bb14f18c9d3dd70910c02d906e3f1f";
const WEIGHTS_SHA256: &str = "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2";
/// The SHA-256 of `config.json\t<hash>\nmodel.safetensors\t<hash>\n`.
const IDENTITY: &str = "d733d667219e92c1594d5b4fbf6b50bc94c428361cda855dba799c67421e5438";
const SIZE_BYTES: u64 = 937 + 335_450_584;
const CACHE_BYTES_PER_TOKEN: u64 = 114_688;
/// `tokenizer_config.json` of the same revision. It is not part of the identity.
const TOKENIZER_CONFIG_SHA256: &str =
    "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0";

/// Prints the bytes MLX holds for the keys and values of a prompt of the given length.
const MLX_PROBE: &str = r#"
import sys, warnings, pathlib
warnings.filterwarnings("ignore")
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models.cache import make_prompt_cache
model, _ = load_model(pathlib.Path(sys.argv[1]))
n = int(sys.argv[2])
cache = make_prompt_cache(model)
out = model(mx.array([[1] * n]), cache=cache)
mx.eval(out, [c.state for c in cache])
print(sum(a.nbytes for c in cache for a in c.state))
"#;

fn sha256_of(path: &std::path::Path) -> String {
    Sha256::digest(std::fs::read(path).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
#[ignore = "needs a downloaded model: see the top of this file"]
fn the_cache_of_a_real_mlx_model_equals_what_mlx_holds_and_its_identity_is_pinned() {
    let dir = PathBuf::from(
        std::env::var("RECIPEBOOK_MLX_MODEL")
            .expect("set RECIPEBOOK_MLX_MODEL to the model folder"),
    );
    assert_eq!(
        sha256_of(&dir.join("config.json")),
        CONFIG_SHA256,
        "not the pinned config.json"
    );
    assert_eq!(
        sha256_of(&dir.join("model.safetensors")),
        WEIGHTS_SHA256,
        "not the pinned weights"
    );

    assert_eq!(
        sha256_of(&dir.join("tokenizer_config.json")),
        TOKENIZER_CONFIG_SHA256,
        "not the pinned tokenizer_config.json"
    );

    assert!(MlxFiles.accepts(&dir).unwrap());
    assert_eq!(MlxFiles.identify(&dir).unwrap().as_str(), IDENTITY);
    let facts = MlxFiles.read(&dir).unwrap();
    assert_eq!(facts.size_bytes, SIZE_BYTES);
    assert_eq!(
        facts.structure.cache_bytes_per_token(CacheType::F16),
        Some(CACHE_BYTES_PER_TOKEN)
    );
    assert_eq!(
        (
            facts.structure.architecture.as_str(),
            facts.structure.trained_context
        ),
        ("qwen3", 40960)
    );

    // Qwen3's template has a thinking switch and handles tools, and refuses nothing.
    let chat = facts.structure.chat.expect("the model has a template");
    assert_eq!(
        (
            chat.thinking_switch,
            chat.tool_calling,
            chat.roles_alternate,
            chat.system_first
        ),
        (true, true, false, false)
    );
    assert_eq!(
        facts.structure.embedding, None,
        "this model has no pooling declaration"
    );

    match std::env::var("RECIPEBOOK_MLX_PYTHON") {
        Ok(python) => {
            for tokens in [1u64, 100, 1000] {
                let out = Command::new(&python)
                    .args(["-c", MLX_PROBE])
                    .arg(&dir)
                    .arg(tokens.to_string())
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let held: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
                assert_eq!(
                    held,
                    CACHE_BYTES_PER_TOKEN * tokens,
                    "MLX holds this for {tokens} tokens"
                );
            }
        }
        Err(_) => eprintln!(
            "RECIPEBOOK_MLX_PYTHON is not set: the figure was checked against the pinned one only"
        ),
    }
}
