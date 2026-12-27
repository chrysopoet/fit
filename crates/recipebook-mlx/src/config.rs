//! The mapping from an MLX model's `config.json` to a model's structure. It is the one place that
//! knows the key names. A model that also reads images is read from its `text_config`. Two shapes
//! are understood, each checked against what `mlx-lm` holds for a real model: the dense shape, in
//! which every layer has a cache of keys and values in the model's 16-bit type (ADR m9vb), and the
//! hybrid shape of gated delta networks between attention layers (ADR m9vb). Gemma 3 and 4
//! sliding layouts are checked with the runtime cache classes. Any other sliding
//! window, layer list, linear-attention or state-space key, or compressed cache is not understood:
//! its layers are absent, so the facts that need them are too.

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
    sliding || config.contains_key("layer_types") || other_cache(config)
}

fn other_cache(config: &Map<String, Value>) -> bool {
    config.contains_key("kv_lora_rank")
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
    let top = json
        .as_object()
        .ok_or_else(|| ConfigError::Malformed("config.json is not an object".into()))?;
    let missing = |key: &str| ConfigError::Malformed(format!("config.json has no usable {key}"));
    let architecture = match top.get("model_type") {
        Some(Value::String(t)) if !t.is_empty() => t.clone(),
        _ => return Err(missing("model_type")),
    };
    // A model that also reads images keeps its language model's settings under `text_config`;
    // the cache and the context are that model's.
    let config = match top.get("text_config") {
        None | Some(Value::Null) => top,
        Some(Value::Object(text)) => text,
        Some(_) => return Err(missing("text_config")),
    };
    let uint = |key: &str| config.get(key).and_then(Value::as_u64);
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

    let layers = if matches!(
        architecture.as_str(),
        "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text"
    ) {
        gemma_layers(
            config,
            block_count,
            trained_context,
            architecture.starts_with("gemma4"),
        )
    } else if config.contains_key("linear_conv_kernel_dim") {
        hybrid_layers(config, block_count)
    } else if not_understood(config) {
        None
    } else {
        dense_layers(config, block_count)
    };
    let mut cache_types = vec![CacheType::F16];
    if layers.as_ref().is_some_and(|layers| {
        layers.iter().all(|l| {
            matches!(l,
                LayerKind::Attention { key_length, value_length, window: None, .. }
                    if key_length.is_multiple_of(64) && value_length.is_multiple_of(64)
            )
        })
    }) {
        cache_types.extend([CacheType::MlxQ8G64, CacheType::MlxQ4G64]);
    }
    Ok(ModelStructure {
        architecture,
        trained_context,
        expert_count,
        license: None,
        chat: None,
        embedding: None,
        cache_types,
        layers,
        // A value that is not a usable dimension is not stated, so its fact is absent (ADR t6fn).
        vocabulary_size: dimension(config, "vocab_size").ok().flatten(),
        hidden_size: dimension(config, "hidden_size").ok().flatten(),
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

/// Gemma 3 rotates by interval. Gemma 4 can name the attention kind at each position,
/// and its final shared layers reuse earlier buffers of the same kind.
fn gemma_layers(
    config: &Map<String, Value>,
    count: u64,
    context: u64,
    fourth: bool,
) -> Option<Vec<LayerKind>> {
    if other_cache(config)
        || config.get("use_sliding_window").is_some_and(|v| v != true)
        || (!fourth && config.contains_key("num_kv_shared_layers"))
    {
        return None;
    }
    let need = |key| dimension(config, key).ok().flatten();
    let window = need("sliding_window").filter(|w| *w <= context)?;
    let heads = need("num_attention_heads")?;
    let local_heads = need("num_key_value_heads")?;
    let local_width = need("head_dim")?;
    let (owned, global_heads, global_width) = if fourth {
        let owned = count.checked_sub(config.get("num_kv_shared_layers")?.as_u64()?)?;
        let global = match config.get("attention_k_eq_v") {
            Some(Value::Bool(true)) => dimension(config, "num_global_key_value_heads")
                .ok()?
                .unwrap_or(local_heads),
            None | Some(Value::Bool(false)) => local_heads,
            _ => return None,
        };
        (owned, global, need("global_head_dim")?)
    } else {
        (count, local_heads, local_width)
    };
    if !heads.is_multiple_of(local_heads) || !heads.is_multiple_of(global_heads) {
        return None;
    }
    let interval = match config.get("layer_types") {
        None | Some(Value::Null) => Some(need("sliding_window_pattern")?),
        Some(Value::Array(types)) if fourth && types.len() as u64 == count => None,
        _ => return None,
    };
    let mut layers = Vec::with_capacity(count as usize);
    let mut seen = [false; 2];
    for i in 0..count {
        let full = match interval {
            Some(step) => (i + 1).is_multiple_of(step),
            None => match config.get("layer_types")?.get(i as usize)?.as_str()? {
                "full_attention" => true,
                "sliding_attention" => false,
                _ => return None,
            },
        };
        if i >= owned {
            if !seen[usize::from(full)] {
                return None;
            }
            layers.push(LayerKind::Stateless);
            continue;
        }
        seen[usize::from(full)] = true;
        let width = if full { global_width } else { local_width };
        layers.push(LayerKind::Attention {
            kv_heads: if full { global_heads } else { local_heads },
            key_length: width,
            value_length: width,
            window: (!full).then_some(window),
        });
    }
    (seen == [true, true]).then_some(layers)
}

fn dense_layers(config: &Map<String, Value>, block_count: u64) -> Option<Vec<LayerKind>> {
    Some(vec![attention(config)?; block_count as usize])
}

/// The attention layer of a config: its cache heads and their size.
fn attention(config: &Map<String, Value>) -> Option<LayerKind> {
    let heads = dimension(config, "num_attention_heads").ok()?;
    let kv_heads = dimension(config, "num_key_value_heads").ok()?.or(heads)?;
    let head_dim = match dimension(config, "head_dim").ok()? {
        Some(n) => n,
        None => dimension(config, "hidden_size")
            .ok()??
            .checked_div(heads?)
            .filter(|n| *n > 0)?,
    };
    Some(LayerKind::Attention {
        kv_heads,
        key_length: head_dim,
        value_length: head_dim,
        window: None,
    })
}

/// The layers of a hybrid model whose recurrent layers are gated delta networks, as `mlx-lm`
/// keeps them (ADR m9vb): a convolution state of `(kernel - 1) × (2 × key heads × key size +
/// value heads × value size)` values in the model's 16-bit type, and a recurrent state of `value
/// heads × value size × key size` 32-bit floats. Which layers attend is given by `layer_types`,
/// or else by `full_attention_interval`. A sliding window, or a key that is missing or unusable,
/// gives no layers.
fn hybrid_layers(config: &Map<String, Value>, block_count: u64) -> Option<Vec<LayerKind>> {
    let sliding = config.get("sliding_window").is_some_and(|v| !v.is_null())
        && config.get("use_sliding_window") != Some(&Value::Bool(false));
    if sliding {
        return None;
    }
    let need = |key: &str| dimension(config, key).ok().flatten();
    let kernel = need("linear_conv_kernel_dim")?;
    let (key_heads, key_size) = (need("linear_num_key_heads")?, need("linear_key_head_dim")?);
    let (value_heads, value_size) = (
        need("linear_num_value_heads")?,
        need("linear_value_head_dim")?,
    );
    let keys = key_heads.checked_mul(key_size)?;
    let values = value_heads.checked_mul(value_size)?;
    let recurrent = LayerKind::Recurrent {
        conv_values: (kernel - 1).checked_mul(keys.checked_mul(2)?.checked_add(values)?)?,
        conv_value_bytes: 2,
        state_values: values.checked_mul(key_size)?,
    };
    let attention = attention(config)?;
    let attends: Vec<bool> = match config.get("layer_types") {
        Some(Value::Array(kinds)) => kinds
            .iter()
            .map(|k| match k.as_str() {
                Some("full_attention") => Some(true),
                Some("linear_attention") => Some(false),
                _ => None,
            })
            .collect::<Option<_>>()?,
        Some(_) => return None,
        None => {
            let interval = need("full_attention_interval")?;
            (0..block_count).map(|i| (i + 1) % interval == 0).collect()
        }
    };
    if attends.len() as u64 != block_count {
        return None;
    }
    Some(
        attends
            .into_iter()
            .map(|a| {
                if a {
                    attention.clone()
                } else {
                    recurrent.clone()
                }
            })
            .collect(),
    )
}
