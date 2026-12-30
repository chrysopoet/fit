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

fn bytes(description: &str) -> Json {
    json!({"type": "integer", "minimum": 0, "description": description})
}

fn nullable_bytes(description: &str) -> Json {
    json!({"type": ["integer", "null"], "minimum": 0, "description": description})
}

fn decision_schema() -> Json {
    json!({
        "type": "object", "additionalProperties": false,
        "description": "With --explain on check or fit, result is the ordinary check or fit. The inclusive aligned range runs from minimum.context to highest by step. A zero exit means estimation succeeded.",
        "required": ["result", "model_id", "supplied_options", "budget_reason", "trained_context", "cache_bytes_per_token", "recurrent_bytes_per_sequence", "beyond_trained", "minimum", "highest", "step", "shortfall_bytes"],
        "properties": {
            "result": {"oneOf": [{"$ref": "#/outputs/check"}, {"$ref": "#/outputs/fit"}]},
            "model_id": {"type": ["string", "null"]},
            "supplied_options": {"type": "array", "items": {"type": "string"}},
            "budget_reason": {"type": "string"},
            "trained_context": {"type": ["integer", "null"]},
            "cache_bytes_per_token": bytes("Input from the model profile."),
            "recurrent_bytes_per_sequence": bytes("Input from the model profile."),
            "beyond_trained": {"type": "boolean"},
            "minimum": {"$ref": "#/$defs/estimate"},
            "highest": {"type": "integer", "minimum": 1},
            "step": {"type": "integer", "minimum": 1},
            "shortfall_bytes": bytes("Additional budget needed at the minimum."),
            "mlx_alternative": {
                "type": "object", "additionalProperties": false,
                "description": "On an MLX shortfall, the largest checked smaller prefill step predicted to fit the minimum context, if any.",
                "required": ["prefill_step", "total_bytes"],
                "properties": {
                    "prefill_step": {"type": "integer", "minimum": 1},
                    "total_bytes": bytes("Predicted total at that step.")
                }
            }
        }
    })
}

fn diagnostic_schema() -> Json {
    json!({
        "type": "object", "additionalProperties": false, "required": ["error", "context"],
        "properties": {
            "error": {"$ref": "#/$defs/error/properties/error"},
            "context": {
                "type": "object", "additionalProperties": false,
                "required": ["exit", "arguments", "size_units", "token_units", "fact"],
                "properties": {
                    "exit": {"type": "integer"},
                    "arguments": {"type": "array", "items": {"type": "string"}},
                    "size_units": {"const": crate::units::sizes()},
                    "token_units": {"const": ["tokens", "k", "K"]},
                    "fact": {"type": ["string", "null"]}
                }
            }
        }
    })
}

/// The whole document: the input of `record` and `import`, one schema per output, and the shared definitions.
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
    let estimate = json!({
        "type": "object",
        "additionalProperties": false,
        "description": "The predicted memory, term by term, in bytes. total_bytes is their sum.",
        "required": ["context", "cache_type", "sequences", "weights_bytes", "cache_bytes", "recurrent_state_bytes", "engine_buffers_bytes", "prompt_cache_bytes", "total_bytes", "assumptions"],
        "properties": {
            "context": {"type": "integer", "minimum": 1, "description": "The context, in tokens."},
            "cache_type": {"enum": recipebook_fit::CacheType::ALL.map(recipebook_fit::CacheType::name)},
            "sequences": {"type": "integer", "minimum": 1},
            "weights_bytes": bytes("The model's bytes: its file, or an MLX folder's weight files."),
            "cache_bytes": bytes("The cache: bytes per token × context × sequences."),
            "recurrent_state_bytes": bytes("The recurrent state × sequences; 0 for a model without recurrent layers."),
            "engine_buffers_bytes": bytes("What the engine holds beside the weights and the cache."),
            "prompt_cache_bytes": bytes("The memory the engine may keep saved prompts in, as asked."),
            "total_bytes": bytes("The sum of the terms."),
            "assumptions": {
                "type": "array",
                "description": "The engine's settings the figures are for, such as MLX's prefill step. Empty for an engine with none.",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["name", "value"],
                    "properties": {"name": {"type": "string"}, "value": {"type": "string"}}
                }
            },
        }
    });
    let budget = json!({
        "type": "object",
        "additionalProperties": false,
        "description": "The memory the model may take.",
        "required": ["bytes", "source", "total_bytes", "gpu_limit_bytes", "gpu_limit_unknown"],
        "properties": {
            "bytes": {"type": "integer", "minimum": 1, "description": "The bytes the estimate is held against."},
            "source": {"enum": ["machine", "given"], "description": "Read from this machine, or given with --budget."},
            "total_bytes": nullable_bytes("The machine's total memory; null for a given budget."),
            "gpu_limit_bytes": nullable_bytes("The GPU's limit as the system states it (Metal on macOS); null where it is not stated or the budget was given."),
            "gpu_limit_unknown": {"type": "boolean", "description": "True when the budget was read from a machine that states no GPU limit (Linux and Windows): a separate GPU's memory was not taken into account."},
        }
    });
    let common = json!({
        "model": {"type": "string", "description": "The model as given."},
        "engine": {"enum": crate::fit::engine_names(), "description": "The engine's name, as its adapter gives it."},
    });
    let mut check_props = common
        .as_object()
        .expect("common above is a JSON object")
        .clone();
    check_props.insert("fits".into(), json!({"type": "boolean"}));
    check_props.insert("margin_bytes".into(), json!({"type": "integer", "description": "The budget less the total: left when positive, missing when negative."}));
    check_props.insert("estimate".into(), json!({"$ref": "#/$defs/estimate"}));
    check_props.insert("budget".into(), json!({"$ref": "#/$defs/budget"}));
    let mut fit_props = common
        .as_object()
        .expect("common above is a JSON object")
        .clone();
    fit_props.insert("context".into(), json!({"type": ["integer", "null"], "minimum": 1, "description": "The largest context that fits; null when none in the range does."}));
    fit_props.insert("margin_bytes".into(), json!({"type": ["integer", "null"], "description": "What is left at that context; null when none fits."}));
    fit_props.insert(
        "estimate".into(),
        json!({"anyOf": [{"$ref": "#/$defs/estimate"}, {"type": "null"}]}),
    );
    fit_props.insert("budget".into(), json!({"$ref": "#/$defs/budget"}));

    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "recipebook JSON interface",
        "description": "The input of `recipebook record` and `recipebook import`, and every --json output (including `check` and `fit`). Fact names are in $defs.fact_name, with their unit, kind, whether a measurement can record them and the conditions a record needs (x-needs).",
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
            "estimate": estimate,
            "budget": budget,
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
            "check": {
                "type": "object",
                "additionalProperties": false,
                "description": "`recipebook check --json`: whether the model with the context fits the budget.",
                "required": ["model", "engine", "fits", "margin_bytes", "estimate", "budget"],
                "properties": check_props,
            },
            "fit": {
                "type": "object",
                "additionalProperties": false,
                "description": "`recipebook fit --json`: the largest context that fits the budget.",
                "required": ["model", "engine", "context", "margin_bytes", "estimate", "budget"],
                "properties": fit_props,
            },
            "decision": decision_schema(),
            "diagnostic": diagnostic_schema(),
            "error": { "$ref": "#/$defs/error" },
        },
    })
}
