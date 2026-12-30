//! The documents agree with the product: every crate has a README, and the golden path of the main
//! README runs, so it cannot go stale unseen.

#[path = "../../recipebook-gguf/tests/support/mod.rs"]
mod support;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use support::{dense_entries, model};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The ids of the ADRs: each living ADR `docs/adr/<YYYY-MM-DD>-<HHMMSS>-<id>-<slug>.md` carries
/// its 4-character id as the 5th dash-separated token.
fn adr_ids() -> Vec<String> {
    let mut ids = Vec::new();
    for entry in fs::read_dir(root().join("docs/adr")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let parts: Vec<&str> = stem.split('-').collect();
        if parts.len() >= 5 && parts[4].len() == 4 {
            ids.push(parts[4].to_string());
        }
    }
    ids
}

#[test]
fn every_crate_has_a_readme_that_names_its_adr() {
    let ids = adr_ids();
    assert!(!ids.is_empty(), "docs/adr holds no ADR record");
    for entry in fs::read_dir(root().join("crates")).unwrap() {
        let dir = entry.unwrap().path();
        let readme = fs::read_to_string(dir.join("README.md"))
            .unwrap_or_else(|_| panic!("{} has no README.md", dir.display()));
        assert!(
            ids.iter().any(|id| readme.contains(&format!("ADR {id}"))),
            "{} names no ADR",
            dir.display()
        );
    }
}

#[test]
fn the_golden_path_in_the_main_readme_runs() {
    let readme = fs::read_to_string(root().join("README.md")).unwrap();
    let block = readme
        .split("### Use")
        .nth(1)
        .and_then(|s| s.split("```sh").nth(1))
        .and_then(|s| s.split("```").next())
        .expect("the Use subsection has an sh block");
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("model.gguf"),
        model("qwen3", &dense_entries(36, 8, 128)),
    )
    .unwrap();
    let mlx = dir.path().join("model-mlx");
    fs::create_dir_all(&mlx).unwrap();
    fs::write(
        mlx.join("config.json"),
        r#"{"model_type": "qwen3", "num_hidden_layers": 2, "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 4096}"#,
    )
    .unwrap();
    fs::write(mlx.join("model.safetensors"), [0u8; 8]).unwrap();
    let mut ran = 0;
    for line in block.lines().filter(|l| l.starts_with("recipebook ")) {
        let command = line.split('#').next().unwrap().trim();
        let args: Vec<&str> = command.split_whitespace().skip(1).collect();
        let out = Command::new(env!("CARGO_BIN_EXE_recipebook"))
            .args(&args)
            .current_dir(dir.path())
            .env("RECIPEBOOK_DIR", dir.path().join("store"))
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "`{command}`: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.stdout.is_empty(), "`{command}` printed nothing");
        ran += 1;
    }
    assert!(ran >= 2);
}
