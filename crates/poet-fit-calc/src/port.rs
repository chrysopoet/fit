//! The ports: what `poet-fit-calc` needs from the outside world. Each is implemented by an adapter,
//! and by a fake in `crate::testkit`, and every implementation passes the same contract tests.

use std::path::Path;

use crate::error::Result;
use crate::types::{CacheType, Facts, MachineMemory};

/// The source of a model's facts.
pub trait ModelFacts {
    /// The facts of the model at `model`, with the cache's bytes per token for `cache_type`.
    ///
    /// A model that cannot be read is [`crate::Error::ModelUnreadable`]. A fact the estimate needs
    /// and the source cannot give is [`crate::Error::FactMissing`], never a guess. The recurrent
    /// state of a model without recurrent layers is zero.
    fn read(&self, model: &Path, cache_type: CacheType) -> Result<Facts>;

    /// Return the identity and facts from the same lookup when the source has an ID.
    fn identified(&self, model: &Path, cache_type: CacheType) -> Result<(Option<String>, Facts)> {
        Ok((None, self.read(model, cache_type)?))
    }
}

/// The storage an engine requests for a logical context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allocation {
    /// Allocated cache positions per sequence, including any padding.
    pub slots: u64,
    /// Additional storage across all sequences.
    pub buffers: u64,
    /// Engine settings specific to this allocation.
    pub assumptions: Vec<(String, String)>,
}

/// What one inference engine holds beside a model's weights and its cache.
pub trait EngineMemory {
    /// The engine's name, as an error names it.
    fn name(&self) -> &str;

    /// The cache type the engine uses when the caller asks for none.
    fn default_cache_type(&self) -> CacheType;

    /// Whether the engine can keep its cache in `cache_type`.
    fn supports(&self, cache_type: CacheType) -> bool;

    /// The bytes of the engine's own buffers for this model, context and number of sequences.
    /// It never decreases when the context or the sequences grow, so the largest context that fits
    /// can be searched for.
    fn estimate_buffers(&self, facts: &Facts, context: u64, sequences: u32) -> u64;

    /// Account for layout-specific padding and buffers. Both sizes must be nondecreasing
    /// in context so that the largest fitting context can be found by binary search.
    fn allocation(
        &self,
        _cache: CacheType,
        facts: &Facts,
        context: u64,
        sequences: u32,
    ) -> Result<Allocation> {
        Ok(Allocation {
            slots: context,
            buffers: self.estimate_buffers(facts, context, sequences),
            assumptions: self.assumptions(),
        })
    }

    /// The settings the engine's figures are for, as name and value, such as MLX's prefill step
    /// (ADR b7zc). Empty for an engine whose figures have none.
    fn assumptions(&self) -> Vec<(String, String)> {
        Vec::new()
    }
}

/// The machine `poet-fit-calc` runs on.
pub trait Machine {
    /// The machine's total memory, and the GPU's limit where the system states one.
    ///
    /// A memory that cannot be read is [`crate::Error::MachineUnreadable`].
    fn read_memory(&self) -> Result<MachineMemory>;
}

impl<T: ModelFacts + ?Sized> ModelFacts for &T {
    fn read(&self, model: &Path, cache_type: CacheType) -> Result<Facts> {
        (**self).read(model, cache_type)
    }
    fn identified(&self, model: &Path, cache_type: CacheType) -> Result<(Option<String>, Facts)> {
        (**self).identified(model, cache_type)
    }
}

impl<T: EngineMemory + ?Sized> EngineMemory for &T {
    fn name(&self) -> &str {
        (**self).name()
    }
    fn default_cache_type(&self) -> CacheType {
        (**self).default_cache_type()
    }
    fn supports(&self, cache_type: CacheType) -> bool {
        (**self).supports(cache_type)
    }
    fn estimate_buffers(&self, facts: &Facts, context: u64, sequences: u32) -> u64 {
        (**self).estimate_buffers(facts, context, sequences)
    }
    fn allocation(
        &self,
        cache: CacheType,
        facts: &Facts,
        context: u64,
        sequences: u32,
    ) -> Result<Allocation> {
        (**self).allocation(cache, facts, context, sequences)
    }
    fn assumptions(&self) -> Vec<(String, String)> {
        (**self).assumptions()
    }
}

impl<T: EngineMemory + ?Sized> EngineMemory for Box<T> {
    fn name(&self) -> &str {
        (**self).name()
    }
    fn default_cache_type(&self) -> CacheType {
        (**self).default_cache_type()
    }
    fn supports(&self, cache_type: CacheType) -> bool {
        (**self).supports(cache_type)
    }
    fn estimate_buffers(&self, facts: &Facts, context: u64, sequences: u32) -> u64 {
        (**self).estimate_buffers(facts, context, sequences)
    }
    fn allocation(
        &self,
        cache: CacheType,
        facts: &Facts,
        context: u64,
        sequences: u32,
    ) -> Result<Allocation> {
        (**self).allocation(cache, facts, context, sequences)
    }
    fn assumptions(&self) -> Vec<(String, String)> {
        (**self).assumptions()
    }
}

impl<T: Machine + ?Sized> Machine for &T {
    fn read_memory(&self) -> Result<MachineMemory> {
        (**self).read_memory()
    }
}
