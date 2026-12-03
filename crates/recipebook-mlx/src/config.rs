//! The mapping from an MLX model's `config.json` to a model's structure. It is the one place that
//! knows the key names. Only the dense shape is understood, and checked against what `mlx-lm`
//! holds for a real model: every layer has a cache of keys and values in the model's 16-bit type.
//! An architecture with a sliding window, a layer list, a linear-attention or state-space key, or a
//! compressed cache is not understood: its layers are absent, so the facts that need them are too.

use recipebook::{CacheType, LayerKind, ModelStructure};
use serde_json::{Map, Value};

/// The largest `config.json` that is read, in bytes.
pub const MAX_CONFIG_BYTES: u64 = 1 << 20;
/// The deepest nesting of objects and arrays that `config.json` may have.
pub const MAX_DEPTH: usize = 8;

const MAX_LAYERS: u64 = 1 << 14;
const MAX_DIMENSION: u64 = 1 << 24;

/// Why a `config.json` does not describe a model recipebook can use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// It is not JSON, not an object, or lacks a key every model needs.
    Malformed(String),
    /// It is over a limit.
    OverLimit(String),
}

pub(crate) fn depth(value: &Value) -> usize {
    match value {
        Value::Array(list) => 1 + list.iter().map(depth).max().unwrap_or(0),
        Value::Object(map) => 1 + map.values().map(depth).max().unwrap_or(0),
        _ => 0,
    }
}

/// The keys whose presence says the cache is not the plain one of a dense model.
fn not_understood(config: &Map<String, Value>) -> bool {
    let sliding = config.get("sliding_window").is_some_and(|v| !v.is_null())
        && config.get("use_sliding_window") != Some(&Value::Bool(false));
    sliding
        || config.contains_key("layer_types")
        || config.contains_key("kv_lora_rank")
        || config.contains_key("full_attention_interval")
        || config.keys().any(|k| {
            k.starts_with("linear_")
                || k.starts_with("ssm")
                || k.starts_with("mamba")
                || k.starts_with("rwkv")
                || k == "conv_kernel"
        })
}

/// The structure that a `config.json` describes.
pub fn structure(bytes: &[u8]) -> Result<ModelStructure, ConfigError> {
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(ConfigError::OverLimit(format!(
            "config.json is over {MAX_CONFIG_BYTES} bytes"
        )));
    }
    let json: Value = serde_json::from_slice(bytes)
        .map_err(|e| ConfigError::Malformed(format!("config.json is not JSON: {e}")))?;
    if depth(&json) > MAX_DEPTH {
        return Err(ConfigError::OverLimit(format!(
            "config.json is nested deeper than {MAX_DEPTH}"
        )));
    }
    let config = json
        .as_object()
        .ok_or_else(|| ConfigError::Malformed("config.json is not an object".into()))?;
    let uint = |key: &str| config.get(key).and_then(Value::as_u64);
    let missing = |key: &str| ConfigError::Malformed(format!("config.json has no usable {key}"));

    let architecture = match config.get("model_type") {
        Some(Value::String(t)) if !t.is_empty() => t.clone(),
        _ => return Err(missing("model_type")),
    };
    let block_count = uint("num_hidden_layers")
        .filter(|n| (1..=MAX_LAYERS).contains(n))
        .ok_or_else(|| missing("num_hidden_layers"))?;
    let trained_context = uint("max_position_embeddings")
        .filter(|n| *n > 0)
        .ok_or_else(|| missing("max_position_embeddings"))?;
    let expert_count = ["num_experts", "num_local_experts", "n_routed_experts"]
        .iter()
        .filter_map(|k| uint(k))
        .max()
        .unwrap_or(0);

    let layers = if not_understood(config) {
        None
    } else {
        dense_layers(config, block_count)
    };
    Ok(ModelStructure {
        architecture,
        trained_context,
        expert_count,
        license: None,
        chat: None,
        embedding: None,
        cache_types: vec![CacheType::F16],
        layers,
    })
}

/// A dimension a config may give: absent is fine (`Ok(None)`), and a value that is present but not
/// a whole number from 1 to the limit is not (`Err`), so a bad value never falls back to another key.
fn dimension(config: &Map<String, Value>, key: &str) -> Result<Option<u64>, ()> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .filter(|n| *n > 0 && *n <= MAX_DIMENSION)
            .map(Some)
            .ok_or(()),
    }
}

fn dense_layers(config: &Map<String, Value>, block_count: u64) -> Option<Vec<LayerKind>> {
    let heads = dimension(config, "num_attention_heads").ok()?;
    let kv_heads = dimension(config, "num_key_value_heads").ok()?.or(heads)?;
    let head_dim = match dimension(config, "head_dim").ok()? {
        Some(n) => n,
        None => dimension(config, "hidden_size")
            .ok()??
            .checked_div(heads?)
            .filter(|n| *n > 0)?,
    };
    Some(vec![
        LayerKind::Attention {
            kv_heads,
            key_length: head_dim,
            value_length: head_dim,
            window: None
        };
        block_count as usize
    ])
}
