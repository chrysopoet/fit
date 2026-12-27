//! The adapter passes the contract of a model format, and its identity is the SHA-256 of the file.

mod support;

use std::fs;

use recipebook::{FileFacts, LayerKind, ModelFile, ModelId, ModelStructure};
use recipebook_gguf::GgufFiles;
use recipebook_testkit::{model_file_contract, ModelFileCase};
use support::{dense_entries, model};

#[test]
fn gguf_files_pass_the_model_file_contract() {
    let dir = tempfile::tempdir().unwrap();
    let valid = dir.path().join("m.gguf");
    let bytes = model("qwen3", &dense_entries(2, 8, 128));
    fs::write(&valid, &bytes).unwrap();
    let foreign = dir.path().join("notes.txt");
    fs::write(&foreign, b"hello").unwrap();
    let empty = tempfile::tempdir().unwrap();

    let expected = FileFacts {
        reader: recipebook_gguf::READER.into(),
        size_bytes: bytes.len() as u64,
        structure: ModelStructure {
            architecture: "qwen3".into(),
            trained_context: 4096,
            expert_count: 0,
            chat: None,
            embedding: Some(false),
            license: Some("apache-2.0".into()),
            cache_types: vec![
                recipebook::CacheType::F16,
                recipebook::CacheType::Q8_0,
                recipebook::CacheType::Q4_0,
            ],
            layers: Some(vec![
                LayerKind::Attention {
                    kv_heads: 8,
                    key_length: 128,
                    value_length: 128,
                    window: None
                };
                2
            ]),
            vocabulary_size: None,
            hidden_size: None,
        },
    };
    model_file_contract(
        &GgufFiles,
        &ModelFileCase {
            valid: &valid,
            expected,
            missing: &dir.path().join("none.gguf"),
            foreign: &foreign,
            folder: empty.path(),
        },
    );
}

#[test]
fn the_identity_is_the_sha256_of_the_bytes_whatever_the_name() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.gguf"), dir.path().join("renamed.bin"));
    fs::write(&a, b"abc").unwrap();
    fs::write(&b, b"abc").unwrap();
    let want =
        ModelId::parse("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad").unwrap();
    assert_eq!(
        GgufFiles.identify(&a).unwrap(),
        want,
        "the known SHA-256 of abc"
    );
    assert_eq!(
        GgufFiles.identify(&b).unwrap(),
        want,
        "a renamed copy is the same model"
    );
    fs::write(&b, b"abd").unwrap();
    assert_ne!(GgufFiles.identify(&b).unwrap(), want);
}

#[test]
fn a_file_larger_than_the_hashing_buffer_is_hashed_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big.bin");
    fs::write(&path, vec![0u8; 3 * (1 << 20) + 17]).unwrap();
    // From `head -c 3145745 /dev/zero | shasum -a 256`.
    let want = "e646af78cafd6e69373e6fc9e9c1f68eff3e9ecc0c21bbfeddb647e8534d1114";
    assert_eq!(GgufFiles.identify(&path).unwrap().as_str(), want);
}

#[test]
fn a_changed_file_has_a_new_stamp() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.gguf");
    fs::write(&path, b"one").unwrap();
    let before = GgufFiles.stamp(&path).unwrap();
    fs::write(&path, b"three").unwrap();
    assert_ne!(before, GgufFiles.stamp(&path).unwrap());
}
