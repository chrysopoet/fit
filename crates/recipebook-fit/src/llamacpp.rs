//! The adapter of the `EngineMemory` port for llama.cpp: the buffers llama.cpp holds
//! beside a model's weights and its cache, and the cache types it keeps.

use crate::{CacheType, EngineMemory, Facts};

/// The buffers llama.cpp holds beside the weights and the cache, in bytes: 200 MiB.
///
/// **Provisional**: 15 MiB above the largest amount measured beside the weights, the
/// cache and the recurrent state, for one sequence and contexts up to 32,768 tokens.
pub const BUFFERS_BYTES: u64 = 200 << 20;

/// llama.cpp, with the whole model on the GPU, one cache for each sequence.
#[derive(Debug, Clone, Copy, Default)]
pub struct LlamaCpp;

impl EngineMemory for LlamaCpp {
    fn name(&self) -> &str {
        "llama.cpp"
    }

    /// f16, llama.cpp's own default.
    fn default_cache_type(&self) -> CacheType {
        CacheType::F16
    }

    /// f16, q8_0 and q4_0. A quantized cache needs flash attention on, which llama.cpp turns on
    /// by itself where the GPU supports it.
    fn supports(&self, cache_type: CacheType) -> bool {
        matches!(
            cache_type,
            CacheType::F16 | CacheType::Q8_0 | CacheType::Q4_0
        )
    }

    fn estimate_buffers(&self, _: &Facts, _: u64, _: u32) -> u64 {
        BUFFERS_BYTES
    }
}
