//! The recipebook adapter keeps the contract of the `ModelFacts` port, with recipebook's own fakes
//! behind it, so no model file is needed.

use std::path::Path;

use recipebook::{FileFacts, LayerKind, Recipebook};
use recipebook_fit::facts::RecipebookFacts;
use recipebook_fit::testkit::{model_facts_contract, ModelFactsCase};
use recipebook_fit::{CacheType, Facts, ModelFacts};
use recipebook_testkit::{dense_facts, id, FakeFiles, MemoryStore};

fn source(files: FakeFiles) -> RecipebookFacts<FakeFiles, MemoryStore> {
    RecipebookFacts::new(Recipebook::new(files, MemoryStore::new()))
}

/// Two layers of 8 key-value heads of 128 values each, for keys and for values.
const VALUES_PER_TOKEN: u64 = 2 * 8 * 2 * 128;

#[test]
fn it_keeps_the_contract_for_each_cache_type() {
    // f16 is 2 bytes a value; q8_0 is 34 bytes for 32 values; q4_0 is 18 bytes for 32 values.
    for (cache_type, per_token) in [
        (CacheType::F16, VALUES_PER_TOKEN * 2),
        (CacheType::Q8_0, VALUES_PER_TOKEN / 32 * 34),
        (CacheType::Q4_0, VALUES_PER_TOKEN / 32 * 18),
    ] {
        let files = FakeFiles::new();
        files.put("m.gguf", &id('a'), dense_facts(2));
        model_facts_contract(
            &source(files),
            &ModelFactsCase {
                model: Path::new("m.gguf"),
                cache_type,
                expected: Facts {
                    weights_bytes: 1_000,
                    cache_bytes_per_token: per_token,
                    recurrent_state_bytes: 0,
                    trained_context: Some(4096),
                },
            },
            Path::new("not-a-model"),
        );
    }
}

#[test]
fn a_model_whose_cache_recipebook_cannot_derive_lacks_the_fact() {
    let mut facts: FileFacts = dense_facts(2);
    facts.structure.layers = Some(vec![
        LayerKind::Attention {
            kv_heads: 8,
            key_length: 128,
            value_length: 128,
            window: Some(4096),
        };
        2
    ]);
    let files = FakeFiles::new();
    files.put("m.gguf", &id('b'), facts);
    let error = source(files)
        .read(Path::new("m.gguf"), CacheType::F16)
        .unwrap_err();
    assert_eq!(error.code(), "fact_missing");
}

#[test]
fn a_file_recipebook_refuses_is_unreadable_with_its_code_as_detail() {
    let files = FakeFiles::new();
    files.put("m.gguf", &id('c'), dense_facts(2));
    files.refuse(true);
    let error = source(files)
        .read(Path::new("m.gguf"), CacheType::F16)
        .unwrap_err();
    assert_eq!(error.code(), "model_unreadable");
    assert!(error.to_string().contains("unreadable_file"));
}
