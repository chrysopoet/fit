//! The adapter of the `EngineMemory` port for MLX: the memory an MLX server holds beside a
//! model's weights and its cache, and the cache type it keeps.
//!
//! MLX's cache grows with the tokens it holds, so a context here is the tokens the cache holds,
//! not a size set aside in advance. Its memory is GPU memory, measured as the server's peak
//! physical footprint, which includes the buffers MLX keeps for reuse.

use crate::{Allocation, CacheType, Decision, EngineMemory, Error, Facts, Result};

/// The part of what an MLX server holds beside the weights and the cache that does not grow with
/// the context, at the default prefill step, in bytes: 2,100 MiB.
///
/// **Provisional**: above the largest such part measured, 2,076 MiB for a 27B hybrid
/// model at 4,096 tokens. It is far more than a small model needs, so a small model is predicted
/// high.
pub const BUFFERS_BYTES: u64 = 2100 << 20;

/// Each checked prefill step and its constant, in bytes: the largest part that
/// does not grow with the context, over the seven models measured at that step, and a margin. The
/// 27B hybrid model sets each one. Measured on an Apple M5 Pro with 24 GiB, `mlx-lm` 0.32.2
/// (measurement `mlx-memory-prefill`): 1,338 MiB at 512 and 1,881 MiB at 1,024. Step 4,096 is not
/// checked: the hybrid models run out of GPU memory at it on that machine.
pub const STEP_BUFFERS: [(u32, u64); 3] = [
    (512, 1370 << 20),
    (1024, 1910 << 20),
    (DEFAULT_PREFILL_STEP, BUFFERS_BYTES),
];

/// MLX's default prefill step, in tokens: the server's `--prefill-step-size` when none is given.
pub const DEFAULT_PREFILL_STEP: u32 = 2048;

/// An MLX server, one sequence, with the prefill step its figures are for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mlx {
    prefill_step: u32,
    buffers: u64,
}

impl Default for Mlx {
    /// The default prefill step.
    fn default() -> Self {
        Self {
            prefill_step: DEFAULT_PREFILL_STEP,
            buffers: BUFFERS_BYTES,
        }
    }
}

impl Mlx {
    /// MLX with `prefill_step` tokens per prefill step. A step without a checked figure is an
    /// invalid request, which names the steps that have one.
    pub fn new(prefill_step: u32) -> Result<Self> {
        match STEP_BUFFERS.iter().find(|(step, _)| *step == prefill_step) {
            Some(&(_, buffers)) => Ok(Self {
                prefill_step,
                buffers,
            }),
            None => Err(Error::InvalidRequest {
                detail: format!(
                    "MLX's figure is checked for a prefill step of {} tokens only; {prefill_step} has no checked figure",
                    STEP_BUFFERS
                        .iter()
                        .map(|(step, _)| step.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }),
        }
    }

    /// The prefill step this server runs with, in tokens.
    pub fn prefill_step(&self) -> u32 {
        self.prefill_step
    }

    /// The constant for this step, in bytes: the part that does not grow with the context.
    pub fn buffers(&self) -> u64 {
        self.buffers
    }

    /// For an MLX shortfall, return the largest checked prefill step that
    /// fits the minimum context and its predicted total in bytes. Use the
    /// same facts and cache layout as the original decision.
    pub fn fitting_step(decision: &Decision) -> Option<(u32, u64)> {
        let minimum = &decision.minimum;
        if minimum.fits {
            return None;
        }
        let e = &minimum.estimate;
        let fixed = e.total_bytes.checked_sub(e.engine_buffers_bytes)?;
        // Changing the step can also change the size of the unpacked
        // conversion source. Recompute it for each candidate.
        for &(step, _) in STEP_BUFFERS.iter().rev() {
            let allocation = Self::new(step)
                .ok()?
                .allocation(e.cache_type, &decision.facts, e.context, e.sequences)
                .ok()?;
            if let Some(total) = fixed.checked_add(allocation.buffers) {
                if total <= minimum.budget.bytes {
                    return Some((step, total));
                }
            }
        }
        None
    }
}

impl EngineMemory for Mlx {
    fn name(&self) -> &str {
        "MLX"
    }

    /// f16: MLX keeps its cache in the model's 16-bit type.
    fn default_cache_type(&self) -> CacheType {
        CacheType::F16
    }

    /// MLX affine groups have their own types, distinct from GGUF blocks.
    fn supports(&self, cache_type: CacheType) -> bool {
        matches!(
            cache_type,
            CacheType::F16 | CacheType::MlxQ8G64 | CacheType::MlxQ4G64
        )
    }

    fn allocation(
        &self,
        cache: CacheType,
        facts: &Facts,
        context: u64,
        sequences: u32,
    ) -> Result<Allocation> {
        let group = match cache {
            CacheType::F16 => {
                return Ok(Allocation {
                    slots: context,
                    buffers: self.estimate_buffers(facts, context, sequences),
                    assumptions: self.assumptions(),
                })
            }
            CacheType::MlxQ8G64 => 68,
            CacheType::MlxQ4G64 => 36,
            _ => {
                return Err(Error::CacheTypeUnsupported {
                    cache_type: cache.name().into(),
                    engine: self.name().into(),
                })
            }
        };
        if facts.recurrent_state_bytes != 0 || !facts.cache_bytes_per_token.is_multiple_of(group) {
            return Err(Error::InvalidRequest {
                detail: "MLX affine cache needs dense, whole groups of 64 values".into(),
            });
        }
        let slots = context.div_ceil(256).saturating_mul(256);
        // With conversion enabled from position zero the first prefill step is still
        // unpacked. Reserve its f16 source as well as both copies of the packed cache.
        let source = (facts.cache_bytes_per_token / group)
            .saturating_mul(128)
            .saturating_mul(slots.min(u64::from(self.prefill_step)))
            .saturating_mul(u64::from(sequences));
        let mut assumptions = self.assumptions();
        assumptions.extend([
            ("kv_group_size".into(), "64".into()),
            ("quantized_kv_start".into(), "0".into()),
            ("allocated_slots".into(), slots.to_string()),
            ("conversion_source_bytes".into(), source.to_string()),
            ("buffer_calibration".into(), "provisional_f16".into()),
        ]);
        Ok(Allocation {
            slots,
            buffers: self
                .estimate_buffers(facts, slots, sequences)
                .saturating_add(source),
            assumptions,
        })
    }

    /// A second copy of the cache, which MLX keeps in its buffer pool as the cache grows by copying
    /// itself, and the constant of its prefill step ([`STEP_BUFFERS`]).
    /// The prefill step, which the figure is for.
    fn assumptions(&self) -> Vec<(String, String)> {
        vec![("prefill_step".to_string(), self.prefill_step.to_string())]
    }

    fn estimate_buffers(&self, facts: &Facts, context: u64, sequences: u32) -> u64 {
        facts
            .cache_bytes_per_token
            .saturating_mul(context)
            .saturating_mul(u64::from(sequences))
            .saturating_add(self.buffers)
    }
}
