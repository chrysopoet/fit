//! The profile document: the JSON form of a recommended profile (ADR 0004), and the one place that
//! reads it. A product that collects profiles parses what it fetched here, and gives the result to
//! `Recipebook::import`; the command does the same with a file. The document is untrusted input: it
//! is read with limits and strictly, and a fault refuses all of it.

#![warn(missing_docs)]

use recipebook::{
    Condition, Conditions, Error, FactName, ModelId, ProfileFact, ProfileImport, Result, Value,
    ValueKind, MAX_IMPORT_FACTS,
};
use serde_json::{Map, Value as Json};

/// The version of the document format.
pub const VERSION: u64 = 1;
/// The largest document that is read, in bytes.
pub const MAX_DOCUMENT_BYTES: usize = 1 << 20;
/// The deepest nesting of objects and arrays a document may have: the document, its facts, one
/// fact, and its conditions.
pub const MAX_DEPTH: usize = 4;

fn invalid(detail: impl Into<String>) -> Error {
    Error::InvalidInput {
        detail: detail.into(),
    }
}

fn depth(value: &Json) -> usize {
    match value {
        Json::Array(list) => 1 + list.iter().map(depth).max().unwrap_or(0),
        Json::Object(map) => 1 + map.values().map(depth).max().unwrap_or(0),
        _ => 0,
    }
}

/// Refuses a field that is not one of `known`.
fn only(object: &Map<String, Json>, known: &[&str], what: &str) -> Result<()> {
    match object.keys().find(|k| !known.contains(&k.as_str())) {
        Some(k) => Err(invalid(format!("{what} has an unknown field {k:?}"))),
        None => Ok(()),
    }
}

fn text<'a>(object: &'a Map<String, Json>, key: &str, what: &str) -> Result<&'a str> {
    object
        .get(key)
        .and_then(Json::as_str)
        .ok_or_else(|| invalid(format!("{what} needs {key} as text")))
}

/// Reads a profile document. `now_ms` is the time of the call, used when the document gives no
/// time. The profile is not checked against the rules of its facts here: `Recipebook::import`
/// does that, whatever made the profile.
pub fn parse(bytes: &[u8], now_ms: u64) -> Result<ProfileImport> {
    if bytes.len() > MAX_DOCUMENT_BYTES {
        return Err(invalid(format!(
            "a profile is at most {MAX_DOCUMENT_BYTES} bytes"
        )));
    }
    let json: Json = serde_json::from_slice(bytes)
        .map_err(|e| invalid(format!("the profile is not JSON: {e}")))?;
    if depth(&json) > MAX_DEPTH {
        return Err(invalid(format!(
            "a profile is nested at most {MAX_DEPTH} deep"
        )));
    }
    let doc = json
        .as_object()
        .ok_or_else(|| invalid("the profile is not a JSON object"))?;
    only(
        doc,
        &["version", "model", "source", "issued_at_ms", "facts"],
        "the profile",
    )?;
    match doc.get("version").and_then(Json::as_u64) {
        Some(VERSION) => {}
        Some(other) => {
            return Err(invalid(format!(
                "the profile has format version {other}, which is not read"
            )))
        }
        None => return Err(invalid("the profile needs a version")),
    }
    let model = ModelId::parse(text(doc, "model", "the profile")?)?;
    let source = text(doc, "source", "the profile")?.to_string();
    let issued_at_ms = match doc.get("issued_at_ms") {
        None => now_ms,
        Some(t) => t
            .as_u64()
            .ok_or_else(|| invalid("issued_at_ms is not a whole number"))?,
    };
    let list = doc
        .get("facts")
        .and_then(Json::as_array)
        .ok_or_else(|| invalid("the profile needs facts as a list"))?;
    if list.len() > MAX_IMPORT_FACTS {
        return Err(invalid(format!(
            "a profile has at most {MAX_IMPORT_FACTS} facts"
        )));
    }
    let facts = list.iter().map(parse_fact).collect::<Result<Vec<_>>>()?;
    Ok(ProfileImport {
        model,
        source,
        issued_at_ms,
        facts,
    })
}

fn parse_fact(json: &Json) -> Result<ProfileFact> {
    let o = json
        .as_object()
        .ok_or_else(|| invalid("a fact is not a JSON object"))?;
    only(o, &["fact", "value", "conditions"], "a fact")?;
    let fact = FactName::parse(text(o, "fact", "a fact")?)?;
    let raw = o
        .get("value")
        .ok_or_else(|| invalid("a fact needs a value"))?;
    let value = match (fact.spec().kind, raw) {
        (ValueKind::Integer, Json::Number(n)) => Value::Integer(
            n.as_u64()
                .ok_or_else(|| invalid("an integer value is a whole number from 0"))?,
        ),
        (ValueKind::Float, Json::Number(n)) => Value::Float(
            n.as_f64()
                .ok_or_else(|| invalid("a value is not a number"))?,
        ),
        (ValueKind::Text, Json::String(t)) => Value::Text(t.clone()),
        (ValueKind::Flag, Json::Bool(b)) => Value::Flag(*b),
        _ => {
            return Err(invalid(format!(
                "the value of {} has the wrong kind",
                fact.key()
            )))
        }
    };
    let mut conditions = Conditions::none();
    if let Some(c) = o.get("conditions") {
        let c = c
            .as_object()
            .ok_or_else(|| invalid("conditions is not a JSON object"))?;
        for (key, v) in c {
            let v = v
                .as_str()
                .ok_or_else(|| invalid(format!("the condition {key} is not text")))?;
            conditions = conditions.with(Condition::parse(key)?, v)?;
        }
    }
    Ok(ProfileFact {
        fact,
        value,
        conditions,
    })
}
