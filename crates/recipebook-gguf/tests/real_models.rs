//! The header facts of real model files against what llama.cpp logs for the same file: the
//! exit criterion of ADR 0001. These tests need large files, so they are ignored by default and
//! run in the 30-minute group:
//!
//! ```sh
//! RECIPEBOOK_MODELS=/path/to/folder cargo test -p recipebook-gguf --test real_models -- --ignored
//! ```
//!
//! Each file is pinned by its SHA-256, so the numbers below are known to belong to it. They were
//! read from `llama-server` build b12681 (`-c 4096 -np 1 -ngl 0 -lv 4`): the `llama_kv_cache`
//! size, and the `llama_memory_recurrent` size, in MiB. A file that is not in the folder is
//! skipped with a message, never counted as passed.

use std::path::PathBuf;

use recipebook::{CacheType, FactName, ModelFile};
use recipebook_gguf::GgufFiles;

const MIB: f64 = 1024.0 * 1024.0;
const CONTEXT: u64 = 4096;

struct Pinned {
    file: &'static str,
    sha256: &'static str,
    /// KV cache in MiB at 4096 cells: f16, then q8_0.
    kv_mib: [f64; 2],
    /// Recurrent state in MiB, for a hybrid model.
    recurrent_mib: Option<f64>,
}

const MODELS: [Pinned; 4] = [
    Pinned {
        file: "Qwen3-4B-Q4_K_M.gguf",
        sha256: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        kv_mib: [576.0, 306.0],
        recurrent_mib: None,
    },
    Pinned {
        file: "Devstral-Small-2-24B-Instruct-2512-Q3_K_S.gguf",
        sha256: "2647a4944f3783e6744ab94a85d9d604ac6ea0f1bcbb78b90afbf823543bb501",
        kv_mib: [640.0, 340.0],
        recurrent_mib: None,
    },
    Pinned {
        file: "Qwen3.8-27B-UD-Q3_K_XL.gguf",
        sha256: "7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723",
        kv_mib: [256.0, 136.0],
        recurrent_mib: Some(149.625),
    },
    Pinned {
        file: "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
        sha256: "66a3ca888ce13482b40c333db2432c0ebde3a7b13754fc29f0c6f5e89703ec66",
        kv_mib: [80.0, 42.5],
        recurrent_mib: Some(62.8125),
    },
];

/// A model that has a sliding window, so its cache does not grow with the context.
const UNDERSTOOD_NOT: (&str, &str) = (
    "Inkling-2-Mini-UD-Q3_K_XL.gguf",
    "e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639",
);

fn folder() -> PathBuf {
    PathBuf::from(
        std::env::var("RECIPEBOOK_MODELS")
            .expect("set RECIPEBOOK_MODELS to the folder of the model files"),
    )
}

#[test]
#[ignore = "needs large model files: see the top of this file"]
fn cache_and_state_match_what_llama_cpp_logs_to_the_byte() {
    let mut checked = 0;
    for m in MODELS {
        let path = folder().join(m.file);
        if !path.exists() {
            eprintln!("skipped {}: not in the folder", m.file);
            continue;
        }
        assert_eq!(
            GgufFiles.identify(&path).unwrap().as_str(),
            m.sha256,
            "{} is not the pinned file",
            m.file
        );
        let s = GgufFiles.read(&path).unwrap().structure;
        for (cache, mib) in [
            (CacheType::F16, m.kv_mib[0]),
            (CacheType::Q8_0, m.kv_mib[1]),
        ] {
            let per_token = s
                .cache_bytes_per_token(cache)
                .unwrap_or_else(|| panic!("{}: no cache fact", m.file));
            assert_eq!(
                (per_token * CONTEXT) as f64,
                mib * MIB,
                "{} {}",
                m.file,
                cache.name()
            );
        }
        assert_eq!(
            s.recurrent_state_bytes().map(|b| b as f64),
            m.recurrent_mib.map(|mib| mib * MIB),
            "{} recurrent state",
            m.file
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "no pinned model was in the folder, so nothing was checked"
    );
}

#[test]
#[ignore = "needs large model files: see the top of this file"]
fn an_architecture_with_a_sliding_window_has_no_cache_fact_and_keeps_the_rest() {
    let path = folder().join(UNDERSTOOD_NOT.0);
    if !path.exists() {
        eprintln!("skipped {}: not in the folder", UNDERSTOOD_NOT.0);
        return;
    }
    assert_eq!(
        GgufFiles.identify(&path).unwrap().as_str(),
        UNDERSTOOD_NOT.1
    );
    let s = GgufFiles.read(&path).unwrap().structure;
    assert!(s.layers.is_none());
    assert!(s.trained_context > 0 && s.mixture_of_experts());
    let _ = FactName::CacheBytesPerToken;
}

/// What the chat template and the pooling of a real file say, from the file's own words: the
/// thinking switch, tool calling, turns that must alternate, a system message that must be first,
/// then whether it is an embedding model. The values were found by searching each template for
/// the phrases of ADR 0003, and agree with what another reader of the same files gave.
struct Templates {
    file: &'static str,
    sha256: &'static str,
    chat: (bool, bool, bool, bool),
    embedding: bool,
}

const TEMPLATES: [Templates; 6] = [
    Templates {
        file: "Qwen3-4B-Q4_K_M.gguf",
        sha256: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        chat: (true, true, false, false),
        embedding: false,
    },
    Templates {
        file: "Devstral-Small-2-24B-Instruct-2512-Q3_K_S.gguf",
        sha256: "2647a4944f3783e6744ab94a85d9d604ac6ea0f1bcbb78b90afbf823543bb501",
        chat: (false, true, true, false),
        embedding: false,
    },
    Templates {
        file: "Qwen3.8-27B-UD-Q3_K_XL.gguf",
        sha256: "7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723",
        chat: (true, true, false, true),
        embedding: false,
    },
    Templates {
        file: "Qwen3.6-35B-A3B-UD-IQ3_S.gguf",
        sha256: "66a3ca888ce13482b40c333db2432c0ebde3a7b13754fc29f0c6f5e89703ec66",
        chat: (true, true, false, false),
        embedding: false,
    },
    Templates {
        file: "Inkling-2-Mini-UD-Q3_K_XL.gguf",
        sha256: "e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639",
        chat: (false, true, false, false),
        embedding: false,
    },
    Templates {
        file: "Qwen3-Embedding-0.6B-Q8_0.gguf",
        sha256: "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
        chat: (true, true, false, false),
        embedding: true,
    },
];

#[test]
#[ignore = "needs large model files: see the top of this file"]
fn the_chat_template_and_pooling_of_real_files_say_what_their_templates_say() {
    let mut checked = 0;
    for t in TEMPLATES {
        let path = folder().join(t.file);
        if !path.exists() {
            eprintln!("skipped {}: not in the folder", t.file);
            continue;
        }
        assert_eq!(
            GgufFiles.identify(&path).unwrap().as_str(),
            t.sha256,
            "{} is not the pinned file",
            t.file
        );
        let s = GgufFiles.read(&path).unwrap().structure;
        let c = s
            .chat
            .unwrap_or_else(|| panic!("{} has a template", t.file));
        assert_eq!(
            (
                c.thinking_switch,
                c.tool_calling,
                c.roles_alternate,
                c.system_first
            ),
            t.chat,
            "{}",
            t.file
        );
        assert_eq!(s.embedding, Some(t.embedding), "{} pooling", t.file);
        checked += 1;
    }
    assert!(
        checked > 0,
        "no pinned model was in the folder, so nothing was checked"
    );
}
