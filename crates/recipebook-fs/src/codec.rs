//! The JSON form of what the store keeps. It is written and read by hand against the core's
//! types, so the core holds no storage format. A value read is checked as the core checks any
//! input: nothing is trusted because it was stored.

use recipebook::{
    CacheType, ChatFacts, Condition, Conditions, Error, Fact, FactName, FileFacts, Layer,
    LayerKind, ModelStructure, Record, Result, Value, ValueKind,
};
use serde_json::{json, Map, Value as Json};

/// The version of the format of every file the store writes.
pub const VERSION: u64 = 1;

fn bad(what: &str) -> Error {
    Error::StoreFailed {
        detail: format!("a stored file is not valid: {what}"),
    }
}

fn field<'a>(object: &'a Map<String, Json>, key: &str) -> Result<&'a Json> {
    object
        .get(key)
        .ok_or_else(|| bad(&format!("{key} is missing")))
}

fn uint(object: &Map<String, Json>, key: &str) -> Result<u64> {
    field(object, key)?
        .as_u64()
        .ok_or_else(|| bad(&format!("{key} is not a whole number")))
}

fn object(json: &Json, what: &str) -> Result<Map<String, Json>> {
    json.as_object()
        .cloned()
        .ok_or_else(|| bad(&format!("{what} is not an object")))
}

/// The version of a stored document, checked.
pub fn check_version(doc: &Map<String, Json>) -> Result<()> {
    match uint(doc, "version")? {
        VERSION => Ok(()),
        other => Err(Error::UnsupportedStoreVersion { found: other }),
    }
}

/// A value as JSON.
pub fn value_to_json(value: &Value) -> Json {
    match value {
        Value::Integer(n) => json!(n),
        Value::Float(x) => serde_json::Number::from_f64(*x).map_or(Json::Null, Json::Number),
        Value::Text(t) => json!(t),
        Value::Flag(b) => json!(b),
    }
}

/// A value from JSON, read as the kind its fact has.
pub fn value_from_json(name: FactName, json: &Json) -> Result<Value> {
    match (name.spec().kind, json) {
        (ValueKind::Integer, Json::Number(n)) => n
            .as_u64()
            .map(Value::Integer)
            .ok_or_else(|| bad("an integer value is not a whole number")),
        (ValueKind::Float, Json::Number(n)) => n
            .as_f64()
            .map(Value::Float)
            .ok_or_else(|| bad("a number value is not a number")),
        (ValueKind::Text, Json::String(t)) => Ok(Value::Text(t.clone())),
        (ValueKind::Flag, Json::Bool(b)) => Ok(Value::Flag(*b)),
        _ => Err(bad(&format!(
            "the value of {} has the wrong kind",
            name.key()
        ))),
    }
}

/// Conditions as a JSON object.
pub fn conditions_to_json(conditions: &Conditions) -> Json {
    Json::Object(
        conditions
            .iter()
            .map(|(c, v)| (c.name().to_string(), json!(v)))
            .collect(),
    )
}

/// Conditions from a JSON object, each checked.
pub fn conditions_from_json(json: &Json) -> Result<Conditions> {
    let mut conditions = Conditions::none();
    for (key, value) in object(json, "conditions")? {
        let text = value
            .as_str()
            .ok_or_else(|| bad("a condition is not text"))?;
        conditions = conditions.with(Condition::parse(&key)?, text)?;
    }
    Ok(conditions)
}

/// A record as JSON.
pub fn record_to_json(record: &Record) -> Json {
    json!({
        "fact": record.fact.key(),
        "value": value_to_json(&record.value),
        "conditions": conditions_to_json(&record.conditions),
        "measured_at_ms": record.measured_at_ms,
    })
}

/// A record from JSON, checked as `record` checks one.
pub fn record_from_json(json: &Json) -> Result<Record> {
    let o = object(json, "a record")?;
    let fact = FactName::parse(
        field(&o, "fact")?
            .as_str()
            .ok_or_else(|| bad("fact is not text"))?,
    )?;
    let record = Record {
        fact,
        value: value_from_json(fact, field(&o, "value")?)?,
        conditions: conditions_from_json(field(&o, "conditions")?)?,
        measured_at_ms: uint(&o, "measured_at_ms")?,
    };
    record.validate()?;
    Ok(record)
}

/// A recommended fact from JSON. The layer is the recommended one, whatever the file says.
pub fn recommended_from_json(json: &Json) -> Result<Fact> {
    let o = object(json, "a recommended fact")?;
    let name = FactName::parse(
        field(&o, "fact")?
            .as_str()
            .ok_or_else(|| bad("fact is not text"))?,
    )?;
    let value = value_from_json(name, field(&o, "value")?)?;
    name.check(&value)?;
    let conditions = o
        .get("conditions")
        .map_or_else(|| Ok(Conditions::none()), conditions_from_json)?;
    let measured_at_ms = match o.get("measured_at_ms") {
        None | Some(Json::Null) => None,
        Some(t) => Some(
            t.as_u64()
                .ok_or_else(|| bad("measured_at_ms is not a whole number"))?,
        ),
    };
    let source = match o.get("source") {
        None | Some(Json::Null) => None,
        Some(t) => Some(
            t.as_str()
                .ok_or_else(|| bad("source is not text"))?
                .to_string(),
        ),
    };
    Ok(Fact {
        name,
        value,
        layer: Layer::Recommended,
        conditions,
        measured_at_ms,
        source,
    })
}

/// A recommended fact as JSON.
pub fn recommended_to_json(fact: &Fact) -> Json {
    json!({
        "fact": fact.name.key(),
        "value": value_to_json(&fact.value),
        "conditions": conditions_to_json(&fact.conditions),
        "measured_at_ms": fact.measured_at_ms,
        "source": fact.source,
    })
}

fn layer_to_json(layer: &LayerKind) -> Json {
    match layer {
        LayerKind::Attention {
            kv_heads,
            key_length,
            value_length,
            window,
        } => {
            json!({"kind": "attention", "kv_heads": kv_heads, "key_length": key_length, "value_length": value_length, "window": window})
        }
        LayerKind::Recurrent {
            conv_values,
            conv_value_bytes,
            state_values,
        } => {
            json!({"kind": "recurrent", "conv_values": conv_values, "conv_value_bytes": conv_value_bytes, "state_values": state_values})
        }
        LayerKind::Stateless => json!({"kind": "stateless"}),
    }
}

fn layer_from_json(json: &Json) -> Result<LayerKind> {
    let o = object(json, "a layer")?;
    match field(&o, "kind")?.as_str() {
        Some("attention") => Ok(LayerKind::Attention {
            kv_heads: uint(&o, "kv_heads")?,
            key_length: uint(&o, "key_length")?,
            value_length: uint(&o, "value_length")?,
            window: match o.get("window") {
                None | Some(Json::Null) => None,
                Some(w) => Some(
                    w.as_u64()
                        .ok_or_else(|| bad("window is not a whole number"))?,
                ),
            },
        }),
        Some("recurrent") => Ok(LayerKind::Recurrent {
            conv_values: uint(&o, "conv_values")?,
            // A store written before ADR m9vb has no such field; only GGUF files had recurrent
            // layers then, and their convolution state is 32-bit.
            conv_value_bytes: match o.get("conv_value_bytes") {
                None => 4,
                Some(_) => uint(&o, "conv_value_bytes")?,
            },
            state_values: uint(&o, "state_values")?,
        }),
        Some("stateless") => Ok(LayerKind::Stateless),
        _ => Err(bad("a layer has an unknown kind")),
    }
}

/// What was read from a model file, as JSON.
pub fn file_to_json(file: &FileFacts) -> Json {
    let s = &file.structure;
    json!({
        "reader": file.reader,
        "size_bytes": file.size_bytes,
        "architecture": s.architecture,
        "trained_context": s.trained_context,
        "expert_count": s.expert_count,
        "chat": s.chat.map(|c| json!({
            "thinking_switch": c.thinking_switch, "tool_calling": c.tool_calling,
            "roles_alternate": c.roles_alternate, "system_first": c.system_first})),
        "embedding": s.embedding,
        "license": s.license,
        "cache_types": s.cache_types.iter().map(|c| c.name()).collect::<Vec<_>>(),
        "layers": s.layers.as_ref().map(|l| l.iter().map(layer_to_json).collect::<Vec<_>>()),
        "vocabulary_size": s.vocabulary_size,
        "hidden_size": s.hidden_size,
    })
}

/// What was read from a model file, from JSON.
pub fn file_from_json(json: &Json) -> Result<FileFacts> {
    let o = object(json, "the file facts")?;
    let layers = match field(&o, "layers")? {
        Json::Null => None,
        Json::Array(list) => Some(
            list.iter()
                .map(layer_from_json)
                .collect::<Result<Vec<_>>>()?,
        ),
        _ => return Err(bad("layers is not a list")),
    };
    Ok(FileFacts {
        // Absent in facts kept before readers were recorded: an empty reader matches none, so
        // those facts are read again.
        reader: match o.get("reader") {
            None => String::new(),
            Some(r) => r
                .as_str()
                .ok_or_else(|| bad("reader is not text"))?
                .to_string(),
        },
        size_bytes: uint(&o, "size_bytes")?,
        structure: ModelStructure {
            architecture: field(&o, "architecture")?
                .as_str()
                .ok_or_else(|| bad("architecture is not text"))?
                .to_string(),
            trained_context: uint(&o, "trained_context")?,
            expert_count: uint(&o, "expert_count")?,
            chat: match field(&o, "chat")? {
                Json::Null => None,
                Json::Object(c) => {
                    let flag = |k: &str| {
                        c.get(k)
                            .and_then(Json::as_bool)
                            .ok_or_else(|| bad(&format!("chat.{k} is not true or false")))
                    };
                    Some(ChatFacts {
                        thinking_switch: flag("thinking_switch")?,
                        tool_calling: flag("tool_calling")?,
                        roles_alternate: flag("roles_alternate")?,
                        system_first: flag("system_first")?,
                    })
                }
                _ => return Err(bad("chat is not an object")),
            },
            embedding: match field(&o, "embedding")? {
                Json::Null => None,
                Json::Bool(b) => Some(*b),
                _ => return Err(bad("embedding is not true or false")),
            },
            license: field(&o, "license")?.as_str().map(str::to_string),
            cache_types: field(&o, "cache_types")?
                .as_array()
                .ok_or_else(|| bad("cache_types is not a list"))?
                .iter()
                .map(|c| {
                    CacheType::parse(c.as_str().ok_or_else(|| bad("a cache type is not text"))?)
                })
                .collect::<Result<Vec<_>>>()?,
            layers,
            // Absent in profiles kept before ADR t6fn; those lack the facts until read again.
            vocabulary_size: o.get("vocabulary_size").and_then(Json::as_u64),
            hidden_size: o.get("hidden_size").and_then(Json::as_u64),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recurrent_layer_keeps_the_bytes_of_its_convolution_values() {
        let layer = LayerKind::Recurrent {
            conv_values: 30_720,
            conv_value_bytes: 2,
            state_values: 786_432,
        };
        assert_eq!(layer_from_json(&layer_to_json(&layer)).unwrap(), layer);
    }

    #[test]
    fn a_recurrent_layer_stored_before_adr_0005_is_32_bit() {
        let old = json!({"kind": "recurrent", "conv_values": 3, "state_values": 5});
        assert_eq!(
            layer_from_json(&old).unwrap(),
            LayerKind::Recurrent {
                conv_values: 3,
                conv_value_bytes: 4,
                state_values: 5
            }
        );
        let bad = json!({"kind": "recurrent", "conv_values": 3, "conv_value_bytes": "two", "state_values": 5});
        assert!(layer_from_json(&bad).is_err());
    }
}
