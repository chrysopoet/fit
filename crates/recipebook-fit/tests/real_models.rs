//! The facts of real model files, read through recipebook's GGUF reader, against the cache and
//! recurrent buffers llama.cpp logs for the same files. These tests need large files, so they are
//! ignored by default and run in the 30-minute group:
//!
//! ```sh
//! RECIPEBOOK_MODELS=/path/to/folder cargo test -p recipebook-fit --test real_models -- --ignored
//! ```
//!
//! A file that is not in the folder is skipped with a message, never counted as passed.

use std::path::PathBuf;

use recipebook::Recipebook;
use recipebook_fit::facts::RecipebookFacts;
use recipebook_fit::{CacheType, ModelFacts};
use recipebook_fs::FsStore;
use recipebook_gguf::GgufFiles;

const MIB: f64 = 1024.0 * 1024.0;

/// The file, its size, its q8_0 cache at 4,096 cells and its recurrent state, both in MiB.
const MODELS: [(&str, u64, f64, f64); 4] = [
    ("Qwen3-4B-Q4_K_M.gguf", 2_497_280_256, 306.0, 0.0),
    (
        "Devstral-Small-2-24B-Instruct-2512-Q3_K_S.gguf",
        10_400_812_192,
        340.0,
        0.0,
    ),
    (
        "Qwen3.8-27B-UD-Q3_K_XL.gguf",
        13_146_393_504,
        136.0,
        149.625,
    ),
    (
        "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
        13_676_723_168,
        42.5,
        62.8125,
    ),
];

#[test]
#[ignore = "needs the pinned model files: set RECIPEBOOK_MODELS (or PROPORTION_MODELS) and run in the 30-minute group"]
fn the_facts_of_real_models_match_llama_cpp() {
    let folder = PathBuf::from(
        std::env::var("RECIPEBOOK_MODELS")
            .or_else(|_| std::env::var("PROPORTION_MODELS"))
            .expect("RECIPEBOOK_MODELS or PROPORTION_MODELS is set"),
    );
    let store = tempfile::tempdir().unwrap();
    let source = RecipebookFacts::new(Recipebook::new(
        GgufFiles,
        FsStore::open(store.path()).unwrap(),
    ));
    let mut checked = 0;
    for (file, size, cache_mib, recurrent_mib) in MODELS {
        let path = folder.join(file);
        if !path.exists() {
            eprintln!("skipped {file}: not in {}", folder.display());
            continue;
        }
        let facts = source.read(&path, CacheType::Q8_0).unwrap();
        assert_eq!(facts.weights_bytes, size, "{file}");
        assert_eq!(
            facts.cache_bytes_per_token as f64 * 4096.0 / MIB,
            cache_mib,
            "{file}"
        );
        assert_eq!(
            facts.recurrent_state_bytes as f64 / MIB,
            recurrent_mib,
            "{file}"
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "no pinned model was found in {}",
        folder.display()
    );
}
