//! `import` with fake adapters: what a profile does to the recommended layer, and what it
//! refuses. A refused profile changes nothing.

use std::path::PathBuf;

use recipebook::{
    Condition, Conditions, FactName, Layer, ModelRef, ProfileFact, ProfileImport, Recipebook,
    Value, MAX_IMPORT_FACTS,
};
use recipebook_testkit::{dense_facts, id, speed, FakeFiles, MemoryStore};

fn file() -> ModelRef {
    ModelRef::File(PathBuf::from("/m/a.gguf"))
}

fn context(n: u64) -> ProfileFact {
    ProfileFact {
        fact: FactName::TrainedContext,
        value: Value::Integer(n),
        conditions: Conditions::none(),
    }
}

fn profile(source: &str, at: u64, facts: Vec<ProfileFact>) -> ProfileImport {
    ProfileImport {
        model: id('a'),
        source: source.into(),
        issued_at_ms: at,
        facts,
    }
}

fn trained(book: &Recipebook<&FakeFiles, &MemoryStore>) -> (Layer, Value, Option<String>) {
    let p = book.lookup(&file(), &Conditions::none()).unwrap();
    let f = p.get(FactName::TrainedContext).unwrap();
    (f.layer, f.value.clone(), f.source.clone())
}

fn setup() -> (FakeFiles, MemoryStore) {
    let files = FakeFiles::new();
    files.put("/m/a.gguf", &id('a'), dense_facts(2));
    (files, MemoryStore::new())
}

#[test]
fn an_imported_fact_overrides_the_file_and_names_its_source() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    assert_eq!(trained(&book).0, Layer::File);
    let done = book
        .import(&profile("publisher", 10, vec![context(8192)]))
        .unwrap();
    assert_eq!((done.kept, done.replaced), (1, 0));
    assert_eq!(
        trained(&book),
        (
            Layer::Recommended,
            Value::Integer(8192),
            Some("publisher".into())
        )
    );
}

#[test]
fn a_new_profile_from_a_source_replaces_its_earlier_one_and_an_empty_one_takes_it_back() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    book.import(&profile("s", 10, vec![context(8192)])).unwrap();
    let done = book
        .import(&profile("s", 20, vec![context(16_384)]))
        .unwrap();
    assert_eq!((done.kept, done.replaced), (1, 1));
    assert_eq!(trained(&book).1, Value::Integer(16_384));
    let done = book.import(&profile("s", 30, vec![])).unwrap();
    assert_eq!((done.kept, done.replaced), (0, 1));
    assert_eq!(trained(&book).0, Layer::File, "back to the file's value");
}

#[test]
fn two_sources_coexist_and_the_newest_answers() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    book.import(&profile("old", 10, vec![context(1000)]))
        .unwrap();
    book.import(&profile("new", 20, vec![context(2000)]))
        .unwrap();
    assert_eq!(
        trained(&book),
        (Layer::Recommended, Value::Integer(2000), Some("new".into()))
    );
    // A later import of the older source, with an older time, does not outrank the newer source.
    book.import(&profile("old", 15, vec![context(1500)]))
        .unwrap();
    assert_eq!(trained(&book).2.as_deref(), Some("new"));
    // Taking the newer source back leaves the other one.
    book.import(&profile("new", 30, vec![])).unwrap();
    assert_eq!(
        trained(&book),
        (Layer::Recommended, Value::Integer(1500), Some("old".into()))
    );
}

#[test]
fn equal_times_go_to_the_later_import() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    book.import(&profile("a", 10, vec![context(1)])).unwrap();
    book.import(&profile("b", 10, vec![context(2)])).unwrap();
    assert_eq!(trained(&book).1, Value::Integer(2));
}

#[test]
fn importing_the_same_profile_twice_leaves_the_same_store() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    let p = profile("s", 10, vec![context(8192)]);
    book.import(&p).unwrap();
    let once = store.read_doc_for_test(&id('a'));
    book.import(&p).unwrap();
    assert_eq!(store.read_doc_for_test(&id('a')), once);
}

#[test]
fn a_review_binds_the_input_and_source_without_losing_a_measurement() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    let p = profile("s", 10, vec![context(8192)]);
    let first = book.preview_import(&p).unwrap();
    assert_eq!(first.added().count(), 1);
    book.apply_import(&first).unwrap();
    let again = book.preview_import(&p).unwrap();
    assert_eq!(again.changed().count(), 0);
    book.apply_import(&again).unwrap();
    let next = book
        .preview_import(&profile("s", 11, vec![context(4096)]))
        .unwrap();
    let remove = book.preview_import(&profile("s", 12, vec![])).unwrap();
    assert_eq!(next.changed().count(), 1);
    assert_eq!(remove.removed().count(), 1);
    book.record(&id('a'), &speed(41.0, "m5", "f16", 15))
        .unwrap();
    book.apply_import(&next).unwrap();
    assert!(book.apply_import(&remove).is_err());
    let trace = book
        .lookup_with(
            &file(),
            &Conditions::none(),
            recipebook::LookupMode::Cached,
            Some(FactName::TrainedContext),
        )
        .unwrap();
    assert_eq!(trace.matching[0].layer, Layer::File);
    assert_eq!(trace.matching[1].layer, Layer::Recommended);
    assert_eq!(trace.matching[1].value, Value::Integer(4096));
    assert_eq!(store.read_doc_for_test(&id('a')).unwrap().records.len(), 1);
}

#[test]
fn an_import_never_touches_the_file_layer_or_the_records() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    book.record(&id('a'), &speed(40.0, "m5", "f16", 5)).unwrap();
    let before = book.lookup(&file(), &Conditions::none()).unwrap();
    book.import(&profile("s", 10, vec![context(8192)])).unwrap();
    let after = book.lookup(&file(), &Conditions::none()).unwrap();
    assert_eq!(
        after.get(FactName::FileSizeBytes),
        before.get(FactName::FileSizeBytes)
    );
    assert_eq!(
        after.get(FactName::GenerationTokensPerSecond),
        before.get(FactName::GenerationTokensPerSecond)
    );
}

#[test]
fn a_measured_value_still_wins_over_a_recommended_one() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    let conditions = Conditions::none()
        .with(Condition::Engine, "llama.cpp")
        .and_then(|c| c.with(Condition::EngineVersion, "b1"))
        .and_then(|c| c.with(Condition::Machine, "m5"))
        .and_then(|c| c.with(Condition::CacheType, "f16"))
        .and_then(|c| c.with(Condition::Context, "4096"))
        .unwrap();
    book.import(&profile(
        "s",
        99,
        vec![ProfileFact {
            fact: FactName::GenerationTokensPerSecond,
            value: Value::Float(10.0),
            conditions,
        }],
    ))
    .unwrap();
    book.record(&id('a'), &speed(40.0, "m5", "f16", 5)).unwrap();
    let p = book.lookup(&file(), &Conditions::none()).unwrap();
    let f = p.get(FactName::GenerationTokensPerSecond).unwrap();
    assert_eq!((f.layer, &f.value), (Layer::Measured, &Value::Float(40.0)));
}

#[test]
fn a_refused_profile_changes_nothing() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    book.import(&profile("s", 10, vec![context(8192)])).unwrap();
    let before = store.read_doc_for_test(&id('a'));

    let speed_without_conditions = ProfileFact {
        fact: FactName::GenerationTokensPerSecond,
        value: Value::Float(1.0),
        conditions: Conditions::none(),
    };
    let too_many: Vec<ProfileFact> = (0..=MAX_IMPORT_FACTS as u64)
        .map(|i| ProfileFact {
            fact: FactName::TrainedContext,
            value: Value::Integer(i + 1),
            conditions: Conditions::none()
                .with(Condition::Machine, &format!("m{i}"))
                .unwrap(),
        })
        .collect();
    let cases: Vec<(ProfileImport, &str)> = vec![
        (profile("", 1, vec![context(1)]), "invalid_input"),
        (profile("bad\nsource", 1, vec![context(1)]), "invalid_input"),
        (
            profile(&"x".repeat(257), 1, vec![context(1)]),
            "invalid_input",
        ),
        (
            profile("s", 1, vec![context(1), speed_without_conditions]),
            "missing_condition",
        ),
        (
            profile(
                "s",
                1,
                vec![ProfileFact {
                    fact: FactName::PrefixReuse,
                    value: Value::Text("sparse".into()),
                    conditions: Conditions::none(),
                }],
            ),
            "invalid_input",
        ),
        (
            profile(
                "s",
                1,
                vec![ProfileFact {
                    fact: FactName::TrainedContext,
                    value: Value::Text("x".into()),
                    conditions: Conditions::none(),
                }],
            ),
            "invalid_input",
        ),
        (
            profile("s", 1, vec![context(1), context(2)]),
            "invalid_input",
        ),
        (profile("s", 1, too_many), "invalid_input"),
    ];
    for (p, code) in cases {
        assert_eq!(book.import(&p).unwrap_err().code(), code);
        assert_eq!(
            store.read_doc_for_test(&id('a')),
            before,
            "a refused profile changes nothing"
        );
    }
}

#[test]
fn the_same_fact_under_different_conditions_is_not_a_duplicate() {
    let (files, store) = setup();
    let book = Recipebook::new(&files, &store);
    let under = |m: &str| ProfileFact {
        fact: FactName::TrainedContext,
        value: Value::Integer(1),
        conditions: Conditions::none().with(Condition::Machine, m).unwrap(),
    };
    assert_eq!(
        book.import(&profile("s", 1, vec![under("a"), under("b")]))
            .unwrap()
            .kept,
        2
    );
}

#[test]
fn a_failing_store_is_reported_by_code() {
    let (files, store) = setup();
    store.fail(true);
    let book = Recipebook::new(&files, &store);
    assert_eq!(
        book.import(&profile("s", 1, vec![context(1)]))
            .unwrap_err()
            .code(),
        "store_failed"
    );
}
