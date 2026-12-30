//! The dependency rule of the architecture principles, read from each crate's manifest on every
//! test run: dependencies point inward, and no crate depends on one it must not know.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

fn allowed(crate_name: &str) -> &'static [&'static str] {
    match crate_name {
        "recipebook" => &[],
        "recipebook-gguf" | "recipebook-mlx" | "recipebook-fs" | "recipebook-profile"
        | "recipebook-fit" | "recipebook-testkit" => &["recipebook"],
        // A stand-in for a product that uses recipebook: its tests do the using.
        "recipebook-consumer" => &[],
        "recipebook-cli" => &[
            "recipebook",
            "recipebook-gguf",
            "recipebook-mlx",
            "recipebook-fs",
            "recipebook-profile",
            "recipebook-fit",
        ],
        other => panic!("crate '{other}' has no dependency rule; add one with its ADR"),
    }
}

fn normal_dependencies(manifest: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut in_normal = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_normal = line == "[dependencies]";
            continue;
        }
        if in_normal {
            let name = line.split(['=', '.', ' ']).next().unwrap_or("").trim();
            if name.starts_with("recipebook") {
                found.insert(name.to_string());
            }
        }
    }
    found
}

#[test]
fn every_crate_depends_only_on_its_allowed_crates() {
    let crates_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut checked = 0;
    for entry in fs::read_dir(&crates_dir).unwrap() {
        let dir = entry.unwrap().path();
        let Ok(manifest) = fs::read_to_string(dir.join("Cargo.toml")) else {
            continue;
        };
        let name = dir.file_name().unwrap().to_str().unwrap().to_string();
        let have = normal_dependencies(&manifest);
        let may: BTreeSet<String> = allowed(&name).iter().map(|s| s.to_string()).collect();
        assert_eq!(
            have, may,
            "{name}: its normal dependencies are not the ones its ADR allows"
        );
        checked += 1;
    }
    assert_eq!(checked, 9, "recipebook workspace lists nine crates");
}

#[test]
fn the_consumer_has_no_normal_dependencies_and_never_the_command() {
    let manifest = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../recipebook-consumer/Cargo.toml"),
    )
    .unwrap();
    let dev: &str = manifest
        .split("[dev-dependencies]")
        .nth(1)
        .expect("a consumer has dev-dependencies");
    assert!(
        !dev.contains("recipebook-cli"),
        "a consumer uses the libraries, never the command"
    );
    assert!(
        !dev.contains("recipebook-testkit"),
        "a consumer uses what a real product would use"
    );
}

#[test]
fn every_library_crate_warns_on_missing_docs() {
    for lib in [
        "recipebook",
        "recipebook-gguf",
        "recipebook-mlx",
        "recipebook-fs",
        "recipebook-profile",
        "recipebook-fit",
        "recipebook-testkit",
    ] {
        let src = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join(lib)
                .join("src/lib.rs"),
        )
        .unwrap();
        assert!(src.contains("#![warn(missing_docs)]"), "{lib}");
    }
}
