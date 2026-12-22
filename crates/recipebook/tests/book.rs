//! The core with fake adapters: what a lookup answers, which layer and which record wins, and what
//! a failing adapter does.

use std::path::PathBuf;

use recipebook::{
    CacheType, Condition, Conditions, Error, Fact, FactName, Layer, LayerKind, ModelRef,
    Recipebook, Record, Value,
};
use recipebook_testkit::{dense_facts, id, speed, FakeFiles, MemoryStore};

#[test]
fn trace_preserves_equal_time_order_and_distinguishes_missing_evidence() {
    use recipebook::LookupMode;
    for (first, last) in [(1.0, 2.0), (2.0, 1.0)] {
        let b = book();
        let name = FactName::GenerationTokensPerSecond;
        let trace = |asked: &Conditions| {
            b.lookup_with(&file(), asked, LookupMode::Cached, Some(name))
                .unwrap()
        };
        let empty = trace(&Conditions::none());
        assert_eq!((empty.matching.len(), empty.excluded), (0, 0));
        for value in [first, last] {
            b.record(&id('a'), &speed(value, "m5", "f16", 10)).unwrap();
        }
        let result = trace(&Conditions::none());
        assert!(result.cached_file);
        assert_eq!(result.matching.len(), 2);
        assert_eq!(result.matching.last(), result.profile.get(name));
        assert_eq!(result.matching[1].value, Value::Float(last));
        let other = Conditions::none()
            .with(Condition::Machine, "other")
            .unwrap();
        let miss = trace(&other);
        assert_eq!((miss.matching.len(), miss.excluded), (0, 2));
    }
}

#[test]
fn refresh_bypasses_a_reused_stamp() {
    use recipebook::LookupMode;
    let files = FakeFiles::new();
    let store = MemoryStore::new();
    let b = Recipebook::new(&files, &store);
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    b.lookup(&file(), &Conditions::none()).unwrap();
    files.put("/m/a.gguf", &id('b'), dense_facts(3));
    let lookup = |mode| {
        b.lookup_with(&file(), &Conditions::none(), mode, None)
            .unwrap()
            .profile
            .id
    };
    assert_eq!(lookup(LookupMode::Inspect), id('b'));
    assert_eq!(lookup(LookupMode::Cached), id('a'));
    assert_eq!(lookup(LookupMode::Refresh), id('b'));
    assert_eq!(lookup(LookupMode::Cached), id('b'));
}

#[test]
fn a_change_during_the_header_read_publishes_neither_identity_nor_facts() {
    use recipebook::{FileFacts, FileStamp, ModelFile, ModelId, ProfileStore, Result};
    use std::path::Path;
    struct Changing(FakeFiles);
    impl ModelFile for Changing {
        fn accepts(&self, path: &Path) -> Result<bool> {
            self.0.accepts(path)
        }
        fn stamp(&self, path: &Path) -> Result<FileStamp> {
            self.0.stamp(path)
        }
        fn identify(&self, path: &Path) -> Result<ModelId> {
            self.0.identify(path)
        }
        fn reader(&self, path: &Path) -> Result<String> {
            self.0.reader(path)
        }
        fn read(&self, path: &Path) -> Result<FileFacts> {
            self.0.touch("/m/a.gguf");
            self.0.read(path)
        }
    }
    let files = Changing(FakeFiles::new());
    files.0.put("/m/a.gguf", &id('a'), dense_facts(2));
    let stamp = files.stamp(Path::new("/m/a.gguf")).unwrap();
    let store = MemoryStore::new();
    let b = Recipebook::new(&files, &store);
    assert_eq!(
        b.lookup(&file(), &Conditions::none()).unwrap_err().code(),
        "unreadable_file"
    );
    assert!(store.identity(&stamp).unwrap().is_none());
    assert!(store.read(&id('a')).unwrap().is_none());
}

fn book() -> Recipebook<FakeFiles, MemoryStore> {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(36));
    Recipebook::new(files, MemoryStore::new())
}

fn file() -> ModelRef {
    ModelRef::File(PathBuf::from("/m/a.gguf"))
}

fn integer(profile: &recipebook::Profile, name: FactName) -> Option<u64> {
    match profile.get(name)?.value {
        Value::Integer(n) => Some(n),
        _ => None,
    }
}

#[test]
fn a_file_gives_the_facts_of_its_header_in_the_file_layer() {
    let p = book().lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(p.id, id('a'));
    assert_eq!(integer(&p, FactName::FileSizeBytes), Some(1_000));
    assert_eq!(integer(&p, FactName::TrainedContext), Some(4096));
    assert_eq!(integer(&p, FactName::CacheBytesPerToken), Some(147_456));
    assert_eq!(
        p.get(FactName::PrefixReuse).unwrap().value,
        Value::Text("dense".into())
    );
    assert!(p.facts.iter().all(|f| f.layer == Layer::File));
    assert_eq!(
        p.get(FactName::RecurrentStateBytes),
        None,
        "no recurrent layer, so no fact"
    );
    assert_eq!(
        p.get(FactName::GenerationTokensPerSecond),
        None,
        "never measured, so absent and not guessed"
    );
}

#[test]
fn the_cache_fact_follows_the_cache_type_asked_and_says_which_it_used() {
    let b = book();
    let q8 = Conditions::none()
        .with(Condition::CacheType, "q8_0")
        .unwrap();
    let p = b.lookup(&file(), &q8).unwrap();
    assert_eq!(integer(&p, FactName::CacheBytesPerToken), Some(78_336));
    assert_eq!(
        p.get(FactName::CacheBytesPerToken)
            .unwrap()
            .conditions
            .cache_type(),
        Some(CacheType::Q8_0)
    );
    let default = b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(
        default
            .get(FactName::CacheBytesPerToken)
            .unwrap()
            .conditions
            .cache_type(),
        Some(CacheType::F16)
    );
}

#[test]
fn a_header_is_read_once_per_model_and_a_file_is_hashed_once_while_unchanged() {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    let store = MemoryStore::new();
    let b = Recipebook::new(&files, &store);
    for _ in 0..3 {
        b.lookup(&file(), &Conditions::none()).unwrap();
    }
    assert_eq!(
        (files.identified(), files.reads()),
        (1, 1),
        "one hash, one header read"
    );

    let by_id = b
        .lookup(&ModelRef::Id(id('a')), &Conditions::none())
        .unwrap();
    assert_eq!(
        integer(&by_id, FactName::FileSizeBytes),
        Some(1_000),
        "known by identity once its file was seen"
    );

    files.touch("/m/a.gguf");
    b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(
        (files.identified(), files.reads()),
        (2, 2),
        "a changed file is hashed again, and its header is read again"
    );
}

#[test]
fn a_renamed_file_keeps_its_facts_by_identity() {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    files.put("/other/renamed.gguf", &id('a'), dense_facts(2));
    let b = Recipebook::new(&files, MemoryStore::new());
    b.record(&id('a'), &speed(40.0, "m5", "f16", 1)).unwrap();
    let p = b
        .lookup(
            &ModelRef::File(PathBuf::from("/other/renamed.gguf")),
            &Conditions::none(),
        )
        .unwrap();
    assert!(p.get(FactName::GenerationTokensPerSecond).is_some());
}

#[test]
fn an_unknown_identity_is_an_error_and_a_missing_file_is_an_unreadable_file() {
    let b = book();
    assert_eq!(
        b.lookup(&ModelRef::Id(id('f')), &Conditions::none())
            .unwrap_err()
            .code(),
        "unknown_model"
    );
    let gone = ModelRef::File(PathBuf::from("/m/none.gguf"));
    assert_eq!(
        b.lookup(&gone, &Conditions::none()).unwrap_err().code(),
        "unreadable_file"
    );
}

#[test]
fn the_newest_matching_record_wins_and_older_ones_stay() {
    let b = book();
    b.record(&id('a'), &speed(40.0, "m5", "f16", 10)).unwrap();
    b.record(&id('a'), &speed(42.0, "m5", "f16", 30)).unwrap();
    b.record(&id('a'), &speed(41.0, "m5", "f16", 20)).unwrap();
    let p = b.lookup(&file(), &Conditions::none()).unwrap();
    let fact = p.get(FactName::GenerationTokensPerSecond).unwrap();
    assert_eq!(fact.value, Value::Float(42.0));
    assert_eq!(fact.layer, Layer::Measured);
    assert_eq!(fact.measured_at_ms, Some(30));
}

#[test]
fn a_caller_who_gives_a_condition_gets_only_records_that_hold_under_it() {
    let b = book();
    b.record(&id('a'), &speed(40.0, "m5", "f16", 10)).unwrap();
    b.record(&id('a'), &speed(30.0, "m1", "f16", 99)).unwrap();
    let m5 = Conditions::none().with(Condition::Machine, "m5").unwrap();
    let got = b.lookup(&file(), &m5).unwrap();
    assert_eq!(
        got.get(FactName::GenerationTokensPerSecond).unwrap().value,
        Value::Float(40.0),
        "the newer m1 record does not answer"
    );
    let other = Conditions::none().with(Condition::Machine, "m2").unwrap();
    assert!(b
        .lookup(&file(), &other)
        .unwrap()
        .get(FactName::GenerationTokensPerSecond)
        .is_none());
    let none = b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(
        none.get(FactName::GenerationTokensPerSecond).unwrap().value,
        Value::Float(30.0),
        "fewer conditions: newest of more"
    );
}

#[test]
fn a_recommended_value_overrides_the_file_and_a_measured_one_overrides_both() {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(36));
    let store = MemoryStore::new();
    let recommended = |name, value| Fact {
        name,
        value,
        layer: Layer::Recommended,
        conditions: Conditions::none(),
        measured_at_ms: None,
        source: None,
    };
    store.set_recommended(
        &id('a'),
        vec![
            recommended(FactName::TrainedContext, Value::Integer(8192)),
            recommended(FactName::EffectiveContext, Value::Integer(16_000)),
        ],
    );
    let b = Recipebook::new(&files, &store);
    let p = b.lookup(&file(), &Conditions::none()).unwrap();
    let fact = p.get(FactName::TrainedContext).unwrap();
    assert_eq!(
        (fact.layer, &fact.value),
        (Layer::Recommended, &Value::Integer(8192))
    );
    assert_eq!(
        p.get(FactName::FileSizeBytes).unwrap().layer,
        Layer::File,
        "other facts stay with the file"
    );

    let probe = |tested: &str| {
        Conditions::none()
            .with(Condition::Engine, "llama.cpp")
            .and_then(|c| c.with(Condition::CacheType, "f16"))
            .and_then(|c| c.with(Condition::Probe, "recall"))
            .and_then(|c| c.with(Condition::ProbeVersion, "1"))
            .and_then(|c| c.with(Condition::TestedContext, tested))
            .unwrap()
    };
    let measured = Record {
        fact: FactName::EffectiveContext,
        value: Value::Integer(12_000),
        conditions: probe("32768"),
        measured_at_ms: 5,
    };
    b.record(&id('a'), &measured).unwrap();
    let p = b.lookup(&file(), &Conditions::none()).unwrap();
    let fact = p.get(FactName::EffectiveContext).unwrap();
    assert_eq!(
        (fact.layer, &fact.value),
        (Layer::Measured, &Value::Integer(12_000)),
        "measured wins over recommended"
    );
}

#[test]
fn an_invalid_recommended_value_is_refused_not_used() {
    let store = MemoryStore::new();
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    let bad = Fact {
        name: FactName::PrefixReuse,
        value: Value::Text("sparse".into()),
        layer: Layer::Recommended,
        conditions: Conditions::none(),
        measured_at_ms: None,
        source: None,
    };
    store.set_recommended(&id('a'), vec![bad]);
    let b = Recipebook::new(files, store);
    assert_eq!(
        b.lookup(&file(), &Conditions::none()).unwrap_err().code(),
        "invalid_input"
    );
}

#[test]
fn a_bad_record_is_refused_before_it_is_stored() {
    let b = book();
    let mut r: Record = speed(40.0, "m5", "f16", 10);
    r.conditions = Conditions::none();
    assert_eq!(
        b.record(&id('a'), &r).unwrap_err().code(),
        "missing_condition"
    );
    let facts = b.list().unwrap();
    assert!(facts.is_empty(), "nothing was stored");
}

#[test]
fn an_architecture_the_adapter_does_not_understand_gives_no_cache_fact() {
    let files = FakeFiles::new();
    let mut f = dense_facts(2);
    f.structure.layers = None;
    files.put("/m/a.gguf", &id('a'), f);
    let b = Recipebook::new(files, MemoryStore::new());
    let p = b.lookup(&file(), &Conditions::none()).unwrap();
    assert!(p.get(FactName::CacheBytesPerToken).is_none());
    assert!(p.get(FactName::PrefixReuse).is_none());
    assert!(
        p.get(FactName::TrainedContext).is_some(),
        "the facts the header does give stay"
    );
}

#[test]
fn a_recurrent_layer_gives_the_state_and_hybrid_reuse() {
    let files = FakeFiles::new();
    let mut f = dense_facts(1);
    f.structure
        .layers
        .as_mut()
        .unwrap()
        .push(LayerKind::Recurrent {
            conv_values: 3,
            conv_value_bytes: 4,
            state_values: 5,
        });
    files.put("/m/a.gguf", &id('a'), f);
    let b = Recipebook::new(files, MemoryStore::new());
    let p = b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(integer(&p, FactName::RecurrentStateBytes), Some(32));
    assert_eq!(
        p.get(FactName::PrefixReuse).unwrap().value,
        Value::Text("hybrid_with_checkpoints".into())
    );
}

#[test]
fn a_failing_store_or_file_is_reported_by_code() {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    let store = MemoryStore::new();
    store.fail(true);
    let b = Recipebook::new(files, store);
    assert_eq!(
        b.lookup(&file(), &Conditions::none()).unwrap_err().code(),
        "store_failed"
    );
    assert_eq!(
        b.record(&id('a'), &speed(1.0, "m", "f16", 1))
            .unwrap_err()
            .code(),
        "store_failed"
    );
    assert_eq!(b.list().unwrap_err().code(), "store_failed");
}

#[test]
fn every_error_has_a_code_from_the_table_and_a_message() {
    let examples = Error::examples();
    assert_eq!(examples.len(), Error::CODES.len());
    for (error, code) in examples.iter().zip(Error::CODES) {
        assert_eq!(error.code(), *code);
        assert!(!error.to_string().is_empty());
    }
    let mut codes = Error::CODES.to_vec();
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(codes.len(), Error::CODES.len(), "codes are unique");
}

fn flag(profile: &recipebook::Profile, name: FactName) -> Option<bool> {
    match profile.get(name)?.value {
        Value::Flag(b) => Some(b),
        _ => None,
    }
}

#[test]
fn the_chat_template_and_the_pooling_of_a_file_are_facts_of_the_file_layer() {
    let p = book().lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(flag(&p, FactName::ThinkingSwitch), Some(true));
    assert_eq!(flag(&p, FactName::ToolCalling), Some(true));
    assert_eq!(flag(&p, FactName::RolesAlternate), Some(false));
    assert_eq!(flag(&p, FactName::SystemFirst), Some(true));
    assert_eq!(flag(&p, FactName::EmbeddingModel), Some(false));
    assert_eq!(p.get(FactName::ThinkingSwitch).unwrap().layer, Layer::File);
}

#[test]
fn a_file_with_no_template_has_no_template_facts_and_a_format_that_does_not_say_has_no_pooling_fact(
) {
    let files = FakeFiles::new();
    let mut f = dense_facts(2);
    f.structure.chat = None;
    f.structure.embedding = None;
    files.put("/m/a.gguf", &id('a'), f);
    let b = Recipebook::new(&files, MemoryStore::new());
    let p = b.lookup(&file(), &Conditions::none()).unwrap();
    for name in [
        FactName::ThinkingSwitch,
        FactName::ToolCalling,
        FactName::RolesAlternate,
        FactName::SystemFirst,
        FactName::EmbeddingModel,
    ] {
        assert!(p.get(name).is_none(), "{name:?} is absent, not false");
    }
}

#[test]
fn facts_another_reader_kept_are_read_again_though_the_file_did_not_change() {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    let b = Recipebook::new(&files, MemoryStore::new());
    b.lookup(&file(), &Conditions::none()).unwrap();

    // A newer reader learns more from the same file: same identity, same stamp.
    let mut newer = dense_facts(2);
    newer.reader = "fake/2".into();
    newer.structure.chat = Some(recipebook::ChatFacts::default());
    files.put("/m/a.gguf", &id('a'), newer);
    let after = b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(
        flag(&after, FactName::ThinkingSwitch),
        Some(false),
        "the newer reader's facts answer, not the older reader's"
    );
    assert_eq!((files.identified(), files.reads()), (1, 2), "no new hash");

    b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(
        files.reads(),
        2,
        "facts of the same reader are not read again"
    );
}

#[test]
fn a_file_whose_stamp_changed_has_its_facts_read_again_under_the_same_identity() {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    let b = Recipebook::new(&files, MemoryStore::new());
    let before = b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(flag(&before, FactName::ThinkingSwitch), Some(true));

    // The template changed, the weights did not: same identity, new stamp.
    let mut changed = dense_facts(2);
    changed.structure.chat = Some(recipebook::ChatFacts::default());
    files.put("/m/a.gguf", &id('a'), changed);
    files.touch("/m/a.gguf");
    let after = b.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(after.id, before.id);
    assert_eq!(
        flag(&after, FactName::ThinkingSwitch),
        Some(false),
        "the new template is read"
    );
}
