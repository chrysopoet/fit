//! The mapping from a GGUF header's entries to a model's structure. It is the one place that knows
//! the key names. Three shapes are understood, and checked against llama.cpp's own logs for the
//! models named in the tests:
//!
//! - **Dense:** every layer is attention with a cache, over the layers the file counts.
//! - **Hybrid:** layers alternate between recurrent and attention, one attention layer in every
//!   `full_attention_interval`, and the layers of a next-token head are left out.
//!
//! - **Gemma 4:** explicit full and sliding attention layers without shared KV.
//!
//! Another sliding window, a compressed cache or a recurrent state of another shape
//! is not understood: its layers are absent, so the facts that need them are absent too.

use recipebook::{CacheType, LayerKind, ModelStructure};

use crate::header::{Entries, Kept, TEMPLATE_KEY};

/// The vocabulary: an array of the tokens, whose length is the vocabulary's size (ADR t6fn). Only its
/// length is kept.
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";

/// The largest layer count, and the largest size of one dimension, that are accepted.
const MAX_LAYERS: u64 = 1 << 14;
const MAX_DIMENSION: u64 = 1 << 24;

/// The part of a key after the architecture's name, for the keys that are read.
const SUFFIXES: [&str; 23] = [
    "block_count",
    "context_length",
    "embedding_length",
    "expert_count",
    "full_attention_interval",
    "nextn_predict_layers",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "attention.kv_lora_rank",
    "attention.key_length_swa",
    "attention.value_length_swa",
    "attention.shared_kv_layers",
    "ssm.conv_kernel",
    "ssm.inner_size",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    "wkv.head_size",
    "pooling_type",
];

/// Whether the reader keeps an entry of this key.
pub fn wanted(key: &str) -> bool {
    if key == "general.architecture"
        || key == "general.license"
        || key == TEMPLATE_KEY
        || key == TOKENS_KEY
    {
        return true;
    }
    key.split_once('.')
        .is_some_and(|(_, rest)| SUFFIXES.contains(&rest))
}

/// Why a header does not describe a model recipebook can use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructureError {
    /// A key a model needs is missing, or its value is not usable.
    Missing(String),
}

/// The structure that a header's entries describe.
pub fn structure(entries: &Entries) -> Result<ModelStructure, StructureError> {
    let architecture = match entries.get("general.architecture") {
        Some(Kept::Text(a)) if !a.is_empty() => a.clone(),
        _ => return Err(StructureError::Missing("general.architecture".into())),
    };
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let uint = |suffix: &str| match entries.get(&key(suffix)) {
        Some(Kept::Uint(n)) => Some(*n),
        _ => None,
    };
    let has = |suffix: &str| entries.contains_key(&key(suffix));

    let block_count = uint("block_count")
        .filter(|n| (1..=MAX_LAYERS).contains(n))
        .ok_or_else(|| StructureError::Missing(key("block_count")))?;
    let trained_context = uint("context_length")
        .filter(|n| *n > 0)
        .ok_or_else(|| StructureError::Missing(key("context_length")))?;
    let license = match entries.get("general.license") {
        Some(Kept::Text(l)) if !l.is_empty() => Some(l.clone()),
        _ => None,
    };

    let unknown_cache = [
        "attention.sliding_window",
        "attention.sliding_window_pattern",
        "attention.kv_lora_rank",
        "attention.key_length_swa",
        "attention.value_length_swa",
        "attention.shared_kv_layers",
        "wkv.head_size",
    ]
    .iter()
    .any(|s| has(s));
    let recurrent = [
        "ssm.conv_kernel",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.group_count",
    ]
    .iter()
    .any(|s| has(s));

    // An interval of full-attention layers with no recurrent keys says the other layers are
    // something this reader does not know, so no figure is given rather than a wrong one.
    let unknown_cache = unknown_cache || (has("full_attention_interval") && !recurrent);
    let layers = if architecture == "gemma4" {
        if recurrent
            || has("full_attention_interval")
            || has("attention.kv_lora_rank")
            || has("wkv.head_size")
            || has("nextn_predict_layers")
        {
            None
        } else {
            gemma_layers(entries, block_count, trained_context)
        }
    } else if unknown_cache {
        None
    } else if recurrent {
        hybrid_layers(&architecture, entries, block_count)
    } else {
        dense_layers(&architecture, entries, block_count)
    };

    let expert_count = uint("expert_count").unwrap_or(0);
    let embedding = Some(uint("pooling_type").is_some());
    let hidden_size = uint("embedding_length").filter(|n| *n > 0);
    Ok(ModelStructure {
        architecture,
        trained_context,
        expert_count,
        license,
        chat: match entries.get(TEMPLATE_KEY) {
            Some(Kept::Text(template)) => Some(recipebook::chat_facts(template)),
            _ => None,
        },
        embedding,
        cache_types: vec![CacheType::F16, CacheType::Q8_0, CacheType::Q4_0],
        layers,
        vocabulary_size: match entries.get(TOKENS_KEY) {
            Some(Kept::Other(n)) if *n > 0 => Some(*n),
            _ => None,
        },
        hidden_size,
    })
}

/// A per-layer list, or one value for every layer.
fn per_layer(entries: &Entries, key: &str, layers: u64) -> Option<Vec<u64>> {
    match entries.get(key)? {
        Kept::Uint(n) => Some(vec![*n; layers as usize]),
        Kept::Uints(list) if list.len() as u64 == layers => Some(list.clone()),
        _ => None,
    }
}

/// The pattern selects both the cache length and the head widths. Shared layers need a
/// separate rule for which layer owns the storage.
fn gemma_layers(entries: &Entries, count: u64, context: u64) -> Option<Vec<LayerKind>> {
    let field = |name| entries.get(&format!("gemma4.attention.{name}"));
    let dimension = |name| match field(name)? {
        Kept::Uint(n) if (1..=MAX_DIMENSION).contains(n) => Some(*n),
        _ => None,
    };
    let Kept::Bools(pattern) = field("sliding_window_pattern")? else {
        return None;
    };
    let window = dimension("sliding_window")?;
    if field("shared_kv_layers") != Some(&Kept::Uint(0))
        || window > context
        || pattern.len() != count as usize
        || !pattern.contains(&true)
        || !pattern.contains(&false)
    {
        return None;
    }
    let heads = per_layer(entries, "gemma4.attention.head_count_kv", count)?;
    let queries = dimension("head_count")?;
    let full = (dimension("key_length")?, dimension("value_length")?);
    let local = (dimension("key_length_swa")?, dimension("value_length_swa")?);
    let mut layers = Vec::with_capacity(pattern.len());
    for (&sliding, kv_heads) in pattern.iter().zip(heads) {
        if kv_heads == 0 || !queries.is_multiple_of(kv_heads) {
            return None;
        }
        let (key_length, value_length) = if sliding { local } else { full };
        layers.push(LayerKind::Attention {
            kv_heads,
            key_length,
            value_length,
            window: sliding.then_some(window),
        });
    }
    Some(layers)
}

fn dense_layers(arch: &str, entries: &Entries, block_count: u64) -> Option<Vec<LayerKind>> {
    let kv_heads = per_layer(
        entries,
        &format!("{arch}.attention.head_count_kv"),
        block_count,
    )
    .or_else(|| {
        per_layer(
            entries,
            &format!("{arch}.attention.head_count"),
            block_count,
        )
    })?;
    let heads = per_layer(
        entries,
        &format!("{arch}.attention.head_count"),
        block_count,
    );
    let embedding = match entries.get(&format!("{arch}.embedding_length")) {
        Some(Kept::Uint(n)) => Some(*n),
        _ => None,
    };
    let length = |suffix: &str, layer: usize| -> Option<u64> {
        match entries.get(&format!("{arch}.attention.{suffix}")) {
            Some(Kept::Uint(n)) => Some(*n),
            // A head's size is the embedding shared by the heads, when the file gives no length.
            _ => embedding?
                .checked_div(*heads.as_ref()?.get(layer)?)
                .filter(|n| *n > 0),
        }
    };
    let mut layers = Vec::with_capacity(block_count as usize);
    for (i, kv) in kv_heads.iter().enumerate() {
        if *kv == 0 {
            layers.push(LayerKind::Stateless);
            continue;
        }
        let (key_length, value_length) = (length("key_length", i)?, length("value_length", i)?);
        if *kv > MAX_DIMENSION || key_length > MAX_DIMENSION || value_length > MAX_DIMENSION {
            return None;
        }
        layers.push(LayerKind::Attention {
            kv_heads: *kv,
            key_length,
            value_length,
            window: None,
        });
    }
    Some(layers)
}

fn hybrid_layers(arch: &str, entries: &Entries, block_count: u64) -> Option<Vec<LayerKind>> {
    let uint = |suffix: &str| match entries.get(&format!("{arch}.{suffix}")) {
        Some(Kept::Uint(n)) if *n <= MAX_DIMENSION => Some(*n),
        _ => None,
    };
    let interval = uint("full_attention_interval").filter(|n| *n > 0)?;
    let kernel = uint("ssm.conv_kernel").filter(|n| *n > 0)?;
    let (inner, state, groups) = (
        uint("ssm.inner_size")?,
        uint("ssm.state_size")?,
        uint("ssm.group_count")?,
    );
    // The layers of a next-token head have no cache of their own and are not counted.
    let count = block_count.checked_sub(uint("nextn_predict_layers").unwrap_or(0))?;
    let kv_heads = uint("attention.head_count_kv")?;
    let key_length = uint("attention.key_length")?;
    let value_length = uint("attention.value_length")?;

    let conv_values =
        (kernel - 1).checked_mul(inner.checked_add(groups.checked_mul(state)?.checked_mul(2)?)?)?;
    let state_values = state.checked_mul(inner)?;
    Some(
        (0..count)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    LayerKind::Attention {
                        kv_heads,
                        key_length,
                        value_length,
                        window: None,
                    }
                } else {
                    LayerKind::Recurrent {
                        conv_values,
                        // llama.cpp keeps the convolution state as 32-bit floats.
                        conv_value_bytes: 4,
                        state_values,
                    }
                }
            })
            .collect(),
    )
}
