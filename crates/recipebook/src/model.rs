//! What the core knows about a model file: its identity, and its structure as an adapter read it.
//! The rules that turn a structure into facts are here, so every format adapter gets the same ones.

use crate::error::{Error, Result};

/// The identity of a model: the SHA-256 of its file, as 64 lower-case hexadecimal digits.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelId(String);

impl ModelId {
    /// A model identity from its hexadecimal text. Upper case is accepted and lowered.
    pub fn parse(text: &str) -> Result<ModelId> {
        if text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit()) {
            Ok(ModelId(text.to_ascii_lowercase()))
        } else {
            Err(Error::InvalidInput {
                detail: "a model id is 64 hexadecimal digits (a SHA-256)".into(),
            })
        }
    }

    /// The identity as lower-case hexadecimal text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The type a KV cache stores its values in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheType {
    /// 16-bit floats, the default of llama.cpp.
    #[default]
    F16,
    /// 8-bit blocks of 32 values.
    Q8_0,
    /// 4-bit blocks of 32 values.
    Q4_0,
    /// MLX affine 8-bit values with a 16-bit scale and bias per 64 values.
    MlxQ8G64,
    /// MLX affine 4-bit values with a 16-bit scale and bias per 64 values.
    MlxQ4G64,
}

impl CacheType {
    /// Every cache type, in a fixed order.
    pub const ALL: [CacheType; 5] = [
        Self::F16,
        Self::Q8_0,
        Self::Q4_0,
        Self::MlxQ8G64,
        Self::MlxQ4G64,
    ];

    /// The stable name of the type.
    pub fn name(self) -> &'static str {
        match self {
            CacheType::F16 => "f16",
            CacheType::Q8_0 => "q8_0",
            CacheType::Q4_0 => "q4_0",
            Self::MlxQ8G64 => "mlx_q8_g64",
            Self::MlxQ4G64 => "mlx_q4_g64",
        }
    }

    /// The type with this name.
    pub fn parse(text: &str) -> Result<CacheType> {
        CacheType::ALL
            .into_iter()
            .find(|t| t.name() == text)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!(
                    "cache type {text:?} is not one of {}",
                    Self::ALL.map(Self::name).join(", ")
                ),
            })
    }

    /// The bytes of one block, and the values in it.
    fn block(self) -> (u64, u64) {
        match self {
            CacheType::F16 => (2, 1),
            CacheType::Q8_0 => (34, 32),
            CacheType::Q4_0 => (18, 32),
            Self::MlxQ8G64 => (68, 64),
            Self::MlxQ4G64 => (36, 64),
        }
    }

    /// The bytes that `values` values take, or none when they do not fill whole blocks.
    fn bytes_of(self, values: u64) -> Option<u64> {
        let (bytes, per_block) = self.block();
        if !values.is_multiple_of(per_block) {
            return None;
        }
        (values / per_block).checked_mul(bytes)
    }
}

/// What one layer of a model keeps between tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerKind {
    /// Attention with a key-value cache that grows with the context.
    Attention {
        /// Heads that keep a cache.
        kv_heads: u64,
        /// Values in a key, per head.
        key_length: u64,
        /// Values in a value, per head.
        value_length: u64,
        /// The window of a sliding-window layer, which keeps less than the whole context.
        window: Option<u64>,
    },
    /// A recurrent layer with a state of fixed size: a convolution state, and a recurrent state
    /// kept as 32-bit floats.
    Recurrent {
        /// Values in the convolution state.
        conv_values: u64,
        /// Bytes of one value of the convolution state: 4 for 32-bit floats, as llama.cpp keeps it;
        /// 2 for a 16-bit type, as MLX keeps it in the model's type.
        conv_value_bytes: u64,
        /// Values in the recurrent state.
        state_values: u64,
    },
    /// A layer that keeps nothing.
    Stateless,
}

/// The bytes of one 32-bit float.
const F32_BYTES: u64 = 4;

/// A model as an adapter read its file: no weights, only what the header says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStructure {
    /// The architecture's name, as the file gives it.
    pub architecture: String,
    /// The context length the model was trained for, in tokens.
    pub trained_context: u64,
    /// How many experts the file states, 0 for a model that states none. A caller that needs to
    /// tell one expert from many reads it here; [`ModelStructure::mixture_of_experts`] is the flag.
    pub expert_count: u64,
    /// The licence the file names, if it does.
    pub license: Option<String>,
    /// What the chat template says, when the file has one that was read.
    pub chat: Option<crate::ChatFacts>,
    /// Whether the file states a pooling type, which only an embedding model does. `None` when
    /// the format does not say.
    pub embedding: Option<bool>,
    /// The cache types the cache figures of this format hold for. For another cache type the
    /// cache fact is absent, not estimated.
    pub cache_types: Vec<CacheType>,
    /// The layers, when the adapter understands the architecture's cache. `None` means it does not,
    /// and the facts that need the layers are then absent.
    pub layers: Option<Vec<LayerKind>>,
    /// The number of tokens in the vocabulary, when the file states it (ADR t6fn).
    pub vocabulary_size: Option<u64>,
    /// The width of the hidden state, per token, when the file states it (ADR t6fn).
    pub hidden_size: Option<u64>,
}

/// What an adapter reads from a model file: its size and its structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileFacts {
    /// What read them: the adapter's reader and its version, such as `gguf/1`. Facts kept with
    /// another reader are read again, so a reader that learns more is never shadowed by what an
    /// older one kept. Empty for facts kept before readers were recorded.
    pub reader: String,
    /// The size of the file in bytes.
    pub size_bytes: u64,
    /// The structure read from its header.
    pub structure: ModelStructure,
}

/// How a prompt's prefix can be reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixReuse {
    /// Every layer has a cache that can be cut at any token.
    Dense,
    /// Some layers are recurrent, so a prefix is reused only from a checkpoint.
    HybridWithCheckpoints,
}

impl PrefixReuse {
    /// The stable name of the value.
    pub fn name(self) -> &'static str {
        match self {
            PrefixReuse::Dense => "dense",
            PrefixReuse::HybridWithCheckpoints => "hybrid_with_checkpoints",
        }
    }

    /// Every value, in a fixed order.
    pub const ALL: [PrefixReuse; 2] = [PrefixReuse::Dense, PrefixReuse::HybridWithCheckpoints];
}

impl ModelStructure {
    /// Whether the model is a mixture of experts: its file states any expert.
    pub fn mixture_of_experts(&self) -> bool {
        self.expert_count > 0
    }

    /// The bytes the cache takes for one token of context, in this cache type, over the layers
    /// that keep a cache. Absent when the layers are unknown, when the format's figures do not
    /// hold for this cache type, when a layer has a sliding window (its cache does not grow with
    /// the context), or when the values do not fill whole blocks.
    pub fn cache_bytes_per_token(&self, cache: CacheType) -> Option<u64> {
        self.cache_bytes_for_slots(cache, 1, None)
    }

    /// KV payload bytes for the engine's allocated slots per full and sliding layer.
    /// The caller supplies the sliding allocation (including padding and batch headroom)
    /// when needed. The attention window alone does not determine that allocation.
    pub fn cache_bytes_for_slots(
        &self,
        cache: CacheType,
        full: u64,
        sliding: Option<u64>,
    ) -> Option<u64> {
        if !self.cache_types.contains(&cache) {
            return None;
        }
        let mut total = 0u64;
        for layer in self.layers.as_ref()? {
            if let LayerKind::Attention {
                kv_heads,
                key_length,
                value_length,
                window,
            } = layer
            {
                let slots = if window.is_some() { sliding? } else { full };
                // MLX quantizes the last axis independently in each head.
                if matches!(cache, CacheType::MlxQ8G64 | CacheType::MlxQ4G64)
                    && (!key_length.is_multiple_of(64) || !value_length.is_multiple_of(64))
                {
                    return None;
                }
                let keys = cache.bytes_of(kv_heads.checked_mul(*key_length)?)?;
                let values = cache.bytes_of(kv_heads.checked_mul(*value_length)?)?;
                total = total.checked_add(keys.checked_add(values)?.checked_mul(slots)?)?;
            }
        }
        Some(total)
    }

    /// The bytes of recurrent state for one sequence. Absent when the layers are unknown or none
    /// is recurrent.
    pub fn recurrent_state_bytes(&self) -> Option<u64> {
        let mut total = 0u64;
        let mut any = false;
        for layer in self.layers.as_ref()? {
            if let LayerKind::Recurrent {
                conv_values,
                conv_value_bytes,
                state_values,
            } = layer
            {
                any = true;
                total = total.checked_add(
                    conv_values
                        .checked_mul(*conv_value_bytes)?
                        .checked_add(state_values.checked_mul(F32_BYTES)?)?,
                )?;
            }
        }
        any.then_some(total)
    }

    /// How a prefix is reused. A sliding cache cannot promise an arbitrary dense prefix.
    pub fn prefix_reuse(&self) -> Option<PrefixReuse> {
        let layers = self.layers.as_ref()?;
        if layers.iter().any(|l| {
            matches!(
                l,
                LayerKind::Attention {
                    window: Some(_),
                    ..
                }
            )
        }) {
            return None;
        }
        if layers
            .iter()
            .any(|l| matches!(l, LayerKind::Recurrent { .. }))
        {
            Some(PrefixReuse::HybridWithCheckpoints)
        } else {
            Some(PrefixReuse::Dense)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(layers: u64, kv: u64, len: u64) -> ModelStructure {
        ModelStructure {
            architecture: "x".into(),
            trained_context: 1,
            expert_count: 0,
            license: None,
            chat: None,
            embedding: None,
            cache_types: CacheType::ALL.to_vec(),
            layers: Some(vec![
                LayerKind::Attention {
                    kv_heads: kv,
                    key_length: len,
                    value_length: len,
                    window: None
                };
                layers as usize
            ]),
            vocabulary_size: None,
            hidden_size: None,
        }
    }

    #[test]
    fn dense_cache_is_layers_times_heads_times_lengths_for_keys_and_values() {
        // 36 layers, 8 heads of 128: the figures of a 4-billion-parameter model, in llama.cpp's log.
        assert_eq!(
            dense(36, 8, 128).cache_bytes_per_token(CacheType::F16),
            Some(147_456)
        );
        assert_eq!(
            dense(36, 8, 128).cache_bytes_per_token(CacheType::Q8_0),
            Some(78_336)
        );
        assert_eq!(
            dense(36, 8, 128).cache_bytes_per_token(CacheType::Q4_0),
            Some(41_472)
        );
    }

    #[test]
    fn cache_is_absent_for_unknown_layers_windows_and_partial_blocks() {
        let mut m = dense(2, 8, 128);
        m.layers = None;
        assert_eq!(m.cache_bytes_per_token(CacheType::F16), None);
        let windowed = ModelStructure {
            layers: Some(vec![LayerKind::Attention {
                kv_heads: 8,
                key_length: 128,
                value_length: 128,
                window: Some(1024),
            }]),
            ..dense(1, 8, 128)
        };
        assert_eq!(windowed.cache_bytes_per_token(CacheType::F16), None);
        assert_eq!(dense(1, 1, 40).cache_bytes_per_token(CacheType::Q8_0), None);
        assert_eq!(
            dense(1, 1, 40).cache_bytes_per_token(CacheType::F16),
            Some(160)
        );
    }

    #[test]
    fn recurrent_state_counts_recurrent_layers_as_floats_and_dense_has_none() {
        let hybrid = ModelStructure {
            layers: Some(vec![
                LayerKind::Recurrent {
                    conv_values: 3,
                    conv_value_bytes: 4,
                    state_values: 5,
                },
                LayerKind::Recurrent {
                    conv_values: 3,
                    conv_value_bytes: 4,
                    state_values: 5,
                },
                LayerKind::Attention {
                    kv_heads: 1,
                    key_length: 32,
                    value_length: 32,
                    window: None,
                },
            ]),
            ..dense(0, 0, 0)
        };
        assert_eq!(hybrid.recurrent_state_bytes(), Some(2 * 8 * 4));
        assert_eq!(
            hybrid.prefix_reuse(),
            Some(PrefixReuse::HybridWithCheckpoints)
        );
        assert_eq!(dense(2, 1, 32).recurrent_state_bytes(), None);
        assert_eq!(dense(2, 1, 32).prefix_reuse(), Some(PrefixReuse::Dense));
    }

    #[test]
    fn a_model_id_is_64_hex_digits_and_is_lowered() {
        let upper = "AB".repeat(32);
        assert_eq!(ModelId::parse(&upper).unwrap().as_str(), "ab".repeat(32));
        assert_eq!(ModelId::parse("abc").unwrap_err().code(), "invalid_input");
        assert_eq!(
            ModelId::parse(&"g".repeat(64)).unwrap_err().code(),
            "invalid_input"
        );
    }

    #[test]
    fn overflowing_sizes_give_no_fact_and_never_panic() {
        assert_eq!(
            dense(1, u64::MAX, 2).cache_bytes_per_token(CacheType::F16),
            None
        );
    }

    #[test]
    fn a_format_that_holds_for_one_cache_type_gives_no_figure_for_another() {
        let mut m = dense(2, 8, 128);
        m.cache_types = vec![CacheType::F16];
        assert_eq!(m.cache_bytes_per_token(CacheType::F16), Some(8192));
        assert_eq!(m.cache_bytes_per_token(CacheType::Q8_0), None);
    }
}
