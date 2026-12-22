//! The JSON Schema of the input of `record` and of every `--json` output, as `recipebook schema`
//! prints them. The names of facts and conditions come from the core's tables, so they are never
//! kept by hand here.

use recipebook::{Condition, ConditionKind, ValueKind, FACTS};
use serde_json::{json, Map, Value as Json};

use crate::error::codes;

fn kind_name(kind: ValueKind) -> &'static str {
    match kind {
        ValueKind::Integer => "integer",
        ValueKind::Float => "float",
        ValueKind::Text => "text",
        ValueKind::Flag => "flag",
    }
}

fn condition_schema(c: Condition) -> Json {
    match c.kind() {
        ConditionKind::Text => {
            json!({"type": "string", "minLength": 1, "maxLength": recipebook::MAX_TEXT_LEN})
        }
        ConditionKind::CacheType => {
            json!({"enum": recipebook::CacheType::ALL.map(recipebook::CacheType::name)})
        }
        ConditionKind::Tokens => {
            json!({"type": "string", "pattern": "^[1-9][0-9]*$", "description": "A whole number of tokens, as text."})
        }
    }
}

/// The whole document: the input of `record`, one schema per output, and the shared definitions.
pub fn document() -> Json {
    let facts: Vec<Json> = FACTS
        .iter()
        .map(|f| {
            json!({
                "const": f.key,
                "description": f.meaning,
                "x-unit": f.unit,
                "x-kind": kind_name(f.kind),
                "x-recordable": f.measurable,
                "x-needs": f.needs.iter().map(|c| c.name()).collect::<Vec<_>>(),
            })
        })
        .collect();
    let conditions: Map<String, Json> = Condition::ALL
        .iter()
        .map(|c| (c.name().to_string(), condition_schema(*c)))
        .collect();
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "recipebook JSON interface",
        "description": "The input of `recipebook record` and every --json output. Fact names are in $defs.fact_name, with their unit, kind, whether a measurement can record them and the conditions a record needs (x-needs).",
        "input": {
            "import": {
                "type": "object", "required": ["version", "model", "source", "facts"], "additionalProperties": false,
                "description": "A recommended profile for one model. A new one from a source replaces that source's earlier one; an empty facts list takes it back. At most 1 MiB, nested at most 4 deep.",
                "properties": {
                    "version": { "const": recipebook_profile::VERSION },
                    "model": { "$ref": "#/$defs/model_id" },
                    "source": { "type": "string", "minLength": 1, "maxLength": recipebook::MAX_TEXT_LEN, "description": "Who made it. A new profile from the same source replaces the earlier one." },
                    "issued_at_ms": { "type": "integer", "minimum": 0, "description": "Milliseconds since the Unix epoch. When absent, the time of the command." },
                    "facts": { "type": "array", "maxItems": recipebook::MAX_IMPORT_FACTS, "items": {
                        "type": "object", "required": ["fact", "value"], "additionalProperties": false,
                        "properties": {
                            "fact": { "$ref": "#/$defs/fact_name" },
                            "value": { "$ref": "#/$defs/value" },
                            "conditions": { "$ref": "#/$defs/conditions" },
                        } } },
                },
            },
            "record": {
                "type": "object", "required": ["model", "fact", "value", "conditions"], "additionalProperties": false,
                "properties": {
                    "model": { "$ref": "#/$defs/model_id" },
                    "fact": { "$ref": "#/$defs/fact_name" },
                    "value": { "$ref": "#/$defs/value" },
                    "conditions": { "$ref": "#/$defs/conditions" },
                    "measured_at_ms": { "type": "integer", "minimum": 0, "description": "Milliseconds since the Unix epoch. When absent, the time of the command." },
                },
            },
        },
        "$defs": {
            "model_id": { "type": "string", "pattern": "^[0-9a-fA-F]{64}$", "description": "The SHA-256 of the model file." },
            "fact_name": { "oneOf": facts },
            "value": { "oneOf": [ { "type": "number", "minimum": 0 }, { "type": "string" }, { "type": "boolean" } ],
                "description": "The kind follows the fact (x-kind): integer and float are numbers from 0 to 2^53." },
            "conditions": { "type": "object", "additionalProperties": false, "properties": conditions },
            "fact": { "type": "object", "required": ["fact", "value", "layer", "conditions", "measured_at_ms", "source"], "additionalProperties": false,
                "properties": {
                    "fact": { "$ref": "#/$defs/fact_name" },
                    "value": { "$ref": "#/$defs/value" },
                    "unit": { "type": "string" },
                    "layer": { "enum": ["file", "recommended", "measured"] },
                    "conditions": { "$ref": "#/$defs/conditions" },
                    "measured_at_ms": { "type": ["integer", "null"] },
                    "source": { "type": ["string", "null"], "description": "Who made a recommended fact that was imported; null for the other layers." },
                } },
            "error": { "type": "object", "required": ["error"], "additionalProperties": false,
                "properties": { "error": { "type": "object", "required": ["code", "message"], "additionalProperties": false,
                    "properties": {
                        "code": { "enum": codes(), "description": "Stable. Scripts match this, never the message." },
                        "message": { "type": "string", "description": "For people; its wording may change." },
                    } } } },
        },
        "outputs": {
            "explain": { "type": "object", "additionalProperties": false,
                "required": ["model", "fact", "status", "conditions", "file_cache_type", "cached_file", "excluded", "matching", "precedence", "next"],
                "properties": {
                    "model": { "$ref": "#/$defs/model_id" }, "fact": { "$ref": "#/$defs/fact_name" },
                    "status": { "enum": ["selected", "conditions_unmatched", "missing_metadata"] },
                    "conditions": { "$ref": "#/$defs/conditions" }, "file_cache_type": { "type": "string" },
                    "cached_file": { "type": "boolean" }, "excluded": { "type": "integer", "minimum": 0 },
                    "matching": { "type": "array", "items": { "$ref": "#/$defs/fact" } },
                    "precedence": { "type": "string" }, "next": { "type": ["string", "null"] }
                } },
            "import_preview": { "type": "object", "additionalProperties": false,
                "required": ["model", "source", "issued_at_ms", "before", "after", "added", "removed", "changed"],
                "properties": {
                    "model": { "$ref": "#/$defs/model_id" }, "source": { "type": "string" },
                    "issued_at_ms": { "type": "integer", "minimum": 0 },
                    "before": { "type": "array", "items": { "$ref": "#/$defs/fact" } },
                    "after": { "type": "array", "items": { "$ref": "#/$defs/fact" } },
                    "added": { "type": "array", "items": { "$ref": "#/$defs/fact" } },
                    "removed": { "type": "array", "items": { "$ref": "#/$defs/fact" } },
                    "changed": { "type": "array", "items": { "$ref": "#/$defs/fact" } }
                } },
            "show": { "type": "object", "required": ["model", "facts"], "additionalProperties": false,
                "properties": { "model": { "$ref": "#/$defs/model_id" }, "facts": { "type": "array", "items": { "$ref": "#/$defs/fact" } } } },
            "record": { "type": "object", "required": ["model", "record"], "additionalProperties": false,
                "properties": { "model": { "$ref": "#/$defs/model_id" }, "record": { "type": "object", "required": ["fact", "value", "conditions", "measured_at_ms"], "additionalProperties": false,
                    "properties": {
                        "fact": { "$ref": "#/$defs/fact_name" }, "value": { "$ref": "#/$defs/value" },
                        "conditions": { "$ref": "#/$defs/conditions" }, "measured_at_ms": { "type": "integer" } } } } },
            "import": { "type": "object", "required": ["model", "source", "kept", "replaced"], "additionalProperties": false,
                "properties": { "model": { "$ref": "#/$defs/model_id" }, "source": { "type": "string" },
                    "kept": { "type": "integer", "minimum": 0 }, "replaced": { "type": "integer", "minimum": 0 } } },
            "list": { "type": "object", "required": ["models"], "additionalProperties": false,
                "properties": { "models": { "type": "array", "items": { "$ref": "#/$defs/model_id" } } } },
            "error": { "$ref": "#/$defs/error" },
        },
    })
}
