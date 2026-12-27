//! A product that only has the library crates: it finds a model's facts, records a measured value
//! and reads it back. Nothing here runs the command, and nothing but the libraries is used.

#[path = "../../recipebook-gguf/tests/support/mod.rs"]
mod support;

use std::fs;

use recipebook::{
    CacheType, Condition, Conditions, FactName, Layer, ModelRef, Recipebook, Record, Value,
};
use recipebook_fs::FsStore;
use recipebook_gguf::GgufFiles;
use support::{dense_entries, model};

#[test]
fn a_product_finds_facts_records_a_speed_and_reads_it_back_with_the_libraries_alone() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("model.gguf");
    fs::write(&file, model("qwen3", &dense_entries(36, 8, 128))).unwrap();

    // The product composes the adapters it wants.
    let book = Recipebook::new(GgufFiles, FsStore::open(&dir.path().join("store")).unwrap());

    let asked = Conditions::none()
        .with(Condition::CacheType, CacheType::Q8_0.name())
        .unwrap();
    let profile = book.lookup(&ModelRef::File(file.clone()), &asked).unwrap();
    let per_token = profile.get(FactName::CacheBytesPerToken).unwrap();
    assert_eq!(
        (per_token.value.clone(), per_token.layer),
        (Value::Integer(78_336), Layer::File)
    );

    let conditions = Conditions::none()
        .with(Condition::Engine, "llama.cpp")
        .and_then(|c| c.with(Condition::EngineVersion, "b12681"))
        .and_then(|c| c.with(Condition::Machine, "test-machine"))
        .and_then(|c| c.with(Condition::CacheType, "q8_0"))
        .and_then(|c| c.with(Condition::Context, "8192"))
        .unwrap();
    let record = Record {
        fact: FactName::GenerationTokensPerSecond,
        value: Value::Float(31.5),
        conditions,
        measured_at_ms: 1_700_000_000_000,
    };
    book.record(&profile.id, &record).unwrap();
    let view = profile.evidence("fixture-v1").unwrap();
    assert!(view.effective.is_none());
    assert!(view.tools.is_none());
    assert!(profile.evidence("").is_none());
    assert_eq!(
        view.correlate(&view, &record.conditions, &record),
        Some(&record)
    );
    let changed = profile.evidence("fixture-v2").unwrap();
    assert!(changed
        .correlate(&view, &record.conditions, &record)
        .is_none());
    assert!(view.correlate(&view, &asked, &record).is_none());

    // Another process, later: it knows the model by its identity only.
    let later = Recipebook::new(GgufFiles, FsStore::open(&dir.path().join("store")).unwrap());
    let found = later
        .lookup(&ModelRef::Id(profile.id.clone()), &Conditions::none())
        .unwrap();
    let speed = found.get(FactName::GenerationTokensPerSecond).unwrap();
    assert_eq!(
        (speed.value.clone(), speed.layer),
        (Value::Float(31.5), Layer::Measured)
    );
    assert_eq!(later.list().unwrap(), vec![profile.id.clone()]);

    // A renamed copy of the file is the same model, with the same measurements.
    let copy = dir.path().join("renamed.bin");
    fs::copy(&file, &copy).unwrap();
    let by_copy = later
        .lookup(&ModelRef::File(copy), &Conditions::none())
        .unwrap();
    assert_eq!(by_copy.id, profile.id);
    assert!(by_copy.get(FactName::GenerationTokensPerSecond).is_some());
}

#[test]
fn a_product_gets_errors_it_can_match_and_that_name_no_flag_or_command() {
    let dir = tempfile::tempdir().unwrap();
    let book = Recipebook::new(GgufFiles, FsStore::open(&dir.path().join("store")).unwrap());
    let missing = book
        .lookup(
            &ModelRef::File(dir.path().join("none.gguf")),
            &Conditions::none(),
        )
        .unwrap_err();
    assert!(matches!(missing, recipebook::Error::UnreadableFile { .. }));
    for error in recipebook::Error::examples() {
        let message = error.to_string();
        assert!(
            !message.contains("--") && !message.contains("recipebook "),
            "a library error names no flag or command: {message}"
        );
    }
}

#[test]
fn a_product_composes_the_formats_it_wants_and_reads_a_gguf_file_and_an_mlx_folder() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("model.gguf");
    fs::write(&file, model("qwen3", &dense_entries(36, 8, 128))).unwrap();
    let folder = dir.path().join("mlx-model");
    fs::create_dir(&folder).unwrap();
    fs::write(
        folder.join("config.json"),
        r#"{"model_type": "qwen3", "num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960}"#,
    )
    .unwrap();
    fs::write(folder.join("model.safetensors"), b"weights").unwrap();

    let formats = recipebook::Formats::new()
        .with(GgufFiles)
        .with(recipebook_mlx::MlxFiles);
    let book = Recipebook::new(formats, FsStore::open(&dir.path().join("store")).unwrap());
    let none = Conditions::none();
    let gguf = book.lookup(&ModelRef::File(file), &none).unwrap();
    let mlx = book.lookup(&ModelRef::File(folder.clone()), &none).unwrap();
    assert_ne!(gguf.id, mlx.id);
    assert_eq!(
        mlx.get(FactName::CacheBytesPerToken).unwrap().value,
        Value::Integer(114_688)
    );
    assert_eq!(
        gguf.get(FactName::CacheBytesPerToken).unwrap().value,
        Value::Integer(147_456)
    );

    let q8 = Conditions::none()
        .with(Condition::CacheType, "q8_0")
        .unwrap();
    assert!(book
        .lookup(&ModelRef::File(folder), &q8)
        .unwrap()
        .get(FactName::CacheBytesPerToken)
        .is_none());

    let other = dir.path().join("notes.txt");
    fs::write(&other, "hello").unwrap();
    assert_eq!(
        book.lookup(&ModelRef::File(other), &none)
            .unwrap_err()
            .code(),
        "unsupported_format"
    );
}

#[test]
fn a_product_that_collects_profiles_imports_one_and_reads_it_back_with_the_libraries_alone() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("model.gguf");
    fs::write(&file, model("qwen3", &dense_entries(2, 8, 128))).unwrap();
    let book = Recipebook::new(GgufFiles, FsStore::open(&dir.path().join("store")).unwrap());
    let id = book
        .lookup(&ModelRef::File(file.clone()), &Conditions::none())
        .unwrap()
        .id;

    // What a collector fetched: it checked where it came from, and now parses and imports it.
    let fetched = format!(
        r#"{{"version": 1, "model": "{id}", "source": "a catalog", "issued_at_ms": 5,
            "facts": [{{"fact": "trained_context", "value": 8192}}]}}"#
    );
    let profile = recipebook_profile::parse(fetched.as_bytes(), 0).unwrap();
    let done = book.import(&profile).unwrap();
    assert_eq!((done.kept, done.replaced), (1, 0));

    let found = book
        .lookup(&ModelRef::File(file), &Conditions::none())
        .unwrap();
    let fact = found.get(FactName::TrainedContext).unwrap();
    let view = found.evidence("catalog-v1").unwrap();
    assert_eq!(view.trained, Some(fact));
    assert!(view.effective.is_none());
    assert_eq!(
        (fact.layer, fact.value.clone(), fact.source.clone()),
        (
            Layer::Recommended,
            Value::Integer(8192),
            Some("a catalog".to_string())
        )
    );
}
