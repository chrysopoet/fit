//! The profile document: what is accepted, what is refused, and that nothing panics.

use recipebook::{Condition, FactName, Recipebook, Value};
use recipebook_profile::{parse, MAX_DEPTH, MAX_DOCUMENT_BYTES};
use serde_json::{json, Value as Json};

const ID: &str = "abababababababababababababababababababababababababababababababab";

fn good() -> Json {
    json!({
        "version": 1, "model": ID, "source": "publisher", "issued_at_ms": 1700000000000u64,
        "facts": [
            {"fact": "trained_context", "value": 8192},
            {"fact": "generation_tokens_per_second", "value": 41.5, "conditions": {
                "engine": "llama.cpp", "engine_version": "b1", "machine": "m5", "cache_type": "f16", "context": "4096"}},
            {"fact": "thinking_switch", "value": true},
            {"fact": "prefix_reuse", "value": "dense"},
        ],
    })
}

fn parsed(doc: &Json) -> Result<recipebook::ProfileImport, recipebook::Error> {
    parse(doc.to_string().as_bytes(), 99)
}

#[test]
fn a_good_profile_is_read_with_each_kind_of_value() {
    let p = parsed(&good()).unwrap();
    assert_eq!(
        (p.model.as_str(), p.source.as_str(), p.issued_at_ms),
        (ID, "publisher", 1_700_000_000_000)
    );
    assert_eq!(p.facts.len(), 4);
    assert_eq!(p.facts[0].value, Value::Integer(8192));
    assert_eq!(p.facts[1].value, Value::Float(41.5));
    assert_eq!(p.facts[1].conditions.get(Condition::Machine), Some("m5"));
    assert_eq!(p.facts[2].value, Value::Flag(true));
    assert_eq!(p.facts[3].value, Value::Text("dense".into()));
    assert_eq!(p.facts[0].fact, FactName::TrainedContext);
}

#[test]
fn a_float_fact_takes_a_whole_number_and_the_time_defaults_to_the_call() {
    let mut doc = good();
    doc["facts"][1]["value"] = json!(40);
    doc.as_object_mut().unwrap().remove("issued_at_ms");
    let p = parsed(&doc).unwrap();
    assert_eq!(p.facts[1].value, Value::Float(40.0));
    assert_eq!(p.issued_at_ms, 99);
}

#[test]
fn an_empty_list_of_facts_is_a_profile_that_takes_a_source_back() {
    let mut doc = good();
    doc["facts"] = json!([]);
    assert!(parsed(&doc).unwrap().facts.is_empty());
}

fn with(path: &[&str], value: Json) -> Json {
    let mut doc = good();
    let mut at = &mut doc;
    for key in &path[..path.len() - 1] {
        at = match key.parse::<usize>() {
            Ok(i) => &mut at[i],
            Err(_) => &mut at[*key],
        };
    }
    match path[path.len() - 1].parse::<usize>() {
        Ok(i) => at[i] = value,
        Err(_) => at[path[path.len() - 1]] = value,
    }
    doc
}

fn without(key: &str) -> Json {
    let mut doc = good();
    doc.as_object_mut().unwrap().remove(key);
    doc
}

#[test]
fn a_fault_refuses_the_whole_profile_by_code() {
    let cases = [
        with(&["version"], json!(2)),
        with(&["version"], json!("1")),
        without("version"),
        without("model"),
        with(&["model"], json!("abc")),
        without("source"),
        with(&["source"], json!(5)),
        with(&["issued_at_ms"], json!(-1)),
        with(&["issued_at_ms"], json!("now")),
        without("facts"),
        with(&["facts"], json!({})),
        with(&["extra"], json!(1)),
        with(&["facts", "0", "extra"], json!(1)),
        with(&["facts", "0", "fact"], json!("nope")),
        with(&["facts", "0", "fact"], json!(7)),
        with(&["facts", "0", "value"], json!("big")),
        with(&["facts", "0", "value"], json!(-5)),
        with(&["facts", "0", "value"], json!(1.5)),
        with(&["facts", "2", "value"], json!(1)),
        with(&["facts", "1", "conditions"], json!([1])),
        with(&["facts", "1", "conditions"], json!({"nope": "x"})),
        with(&["facts", "1", "conditions"], json!({"engine": 3})),
        with(&["facts", "1", "conditions"], json!({"cache_type": "f32"})),
        with(&["facts", "0"], json!(5)),
    ];
    for doc in cases {
        assert_eq!(parsed(&doc).unwrap_err().code(), "invalid_input", "{doc}");
    }
    assert_eq!(parse(b"not json", 1).unwrap_err().code(), "invalid_input");
    assert_eq!(parse(b"[]", 1).unwrap_err().code(), "invalid_input");
    assert_eq!(parse(b"", 1).unwrap_err().code(), "invalid_input");
}

#[test]
fn limits_are_refused_before_anything_else() {
    let big = format!(
        r#"{{"version":1,"model":"{ID}","source":"{}","facts":[]}}"#,
        "x".repeat(MAX_DOCUMENT_BYTES)
    );
    assert_eq!(
        parse(big.as_bytes(), 1).unwrap_err().code(),
        "invalid_input"
    );
    let mut doc = good();
    doc["facts"][0]["conditions"] = json!({"machine": "m"});
    assert!(
        parsed(&doc).is_ok(),
        "nesting at the limit is read: {MAX_DEPTH}"
    );
    doc["facts"][0]["conditions"] = json!({"machine": "m", "x": {"y": 1}});
    assert_eq!(
        parsed(&doc).unwrap_err().code(),
        "invalid_input",
        "one level deeper"
    );
    let many: Vec<Json> = (0..300).map(|i| json!({"fact": "trained_context", "value": i, "conditions": {"machine": format!("m{i}")}})).collect();
    let mut doc = good();
    doc["facts"] = json!(many);
    assert_eq!(
        parsed(&doc).unwrap_err().code(),
        "invalid_input",
        "more than 256 facts"
    );
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    assert!(parse(deep.as_bytes(), 1).is_err());
}

#[test]
fn a_profile_that_parses_is_still_checked_by_the_import() {
    // The reader does not know the rules of a fact: a measured fact without its conditions parses,
    // and the import refuses it.
    let doc = json!({"version": 1, "model": ID, "source": "s", "facts": [
        {"fact": "generation_tokens_per_second", "value": 1.0}]});
    let p = parsed(&doc).unwrap();
    let files = recipebook_testkit::FakeFiles::new();
    let store = recipebook_testkit::MemoryStore::new();
    let book = Recipebook::new(&files, &store);
    assert_eq!(book.import(&p).unwrap_err().code(), "missing_condition");
}

#[test]
fn mutated_documents_never_panic() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }
    let seed = good().to_string().into_bytes();
    let tokens: [&[u8]; 8] = [
        b"0",
        b"-1",
        b"18446744073709551615",
        b"1e400",
        b"null",
        b"[",
        b"{",
        b"\"",
    ];
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..30_000 {
        let mut bytes = seed.clone();
        for _ in 0..1 + rng.below(5) {
            if bytes.is_empty() {
                break;
            }
            let i = rng.below(bytes.len());
            match rng.below(4) {
                0 => bytes[i] = rng.next() as u8,
                1 => bytes.truncate(i),
                2 => {
                    bytes.remove(i);
                }
                _ => {
                    let t = tokens[rng.below(tokens.len())];
                    bytes.splice(i..i, t.iter().copied());
                }
            }
        }
        let _ = parse(&bytes, 1);
    }
}
