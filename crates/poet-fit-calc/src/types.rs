//! The domain types: what a caller asks, what the ports give, and what `poet-fit-calc` answers. Every
//! size is in bytes and every context in tokens.

use std::path::PathBuf;

use crate::error::{Error, Result};
use crate::port::Machine;

/// The largest number of bytes any value or sum may have: 1 PiB. A value over it is refused, so the
/// sums never overflow.
pub const MAX_BYTES: u64 = 1 << 50;

/// The largest context that may be asked, in tokens.
pub const MAX_CONTEXT: u64 = 1 << 24;

/// The largest number of sequences that may be asked.
pub const MAX_SEQUENCES: u32 = 256;

/// The type the cache holds its keys and values in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheType {
    /// 16-bit floats.
    F16,
    /// 8-bit blocks of 32 values.
    Q8_0,
    /// 4-bit blocks of 32 values.
    Q4_0,
    /// MLX affine groups of 64 values at eight bits.
    MlxQ8G64,
    /// MLX affine groups of 64 values at four bits.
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
            .ok_or_else(|| Error::InvalidRequest {
                detail: format!(
                    "cache type {text:?} is not one of {}",
                    Self::ALL.map(Self::name).join(", ")
                ),
            })
    }
}

/// The facts of a model that an estimate needs, for one cache type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Facts {
    /// The model's bytes: its file, or the weight files of a folder.
    pub weights_bytes: u64,
    /// The cache's bytes for one token of context, over the layers that keep a cache.
    pub cache_bytes_per_token: u64,
    /// The recurrent state's bytes for one sequence; zero for a model without recurrent layers.
    pub recurrent_state_bytes: u64,
    /// The context the model was trained for, when it is known.
    pub trained_context: Option<u64>,
}

/// What a caller asks about: a model, and how it is to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    /// The model: a file or a folder, as the source of facts reads it.
    pub model: PathBuf,
    /// The cache type. The engine's default when none is given.
    pub cache_type: Option<CacheType>,
    /// The context, in tokens. [`crate::Proportion::fit`] does not read it.
    pub context: u64,
    /// The sequences the engine runs at once, each with its own cache and recurrent state.
    pub sequences: u32,
    /// The memory the engine may keep saved prompts in, in bytes.
    pub prompt_cache_bytes: u64,
    /// Whether a context larger than the model was trained for may be asked.
    pub beyond_trained: bool,
}

impl Request {
    /// A request for one sequence with the engine's default cache type and no prompt cache.
    pub fn new(model: impl Into<PathBuf>, context: u64) -> Request {
        Request {
            model: model.into(),
            cache_type: None,
            context,
            sequences: 1,
            prompt_cache_bytes: 0,
            beyond_trained: false,
        }
    }
}

/// The predicted memory of a model with a context, term by term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Estimate {
    /// The context it is for, in tokens.
    pub context: u64,
    /// The cache type it is for.
    pub cache_type: CacheType,
    /// The sequences it is for.
    pub sequences: u32,
    /// The model's bytes.
    pub weights_bytes: u64,
    /// The cache in bytes, including any padding in the allocated positions.
    pub cache_bytes: u64,
    /// The recurrent state × sequences.
    pub recurrent_state_bytes: u64,
    /// What the engine holds beside the weights and the cache.
    pub engine_buffers_bytes: u64,
    /// The memory the engine may keep saved prompts in.
    pub prompt_cache_bytes: u64,
    /// The sum of the terms.
    pub total_bytes: u64,
    /// The engine's settings the figures are for, as name and value (ADR b7zc).
    pub assumptions: Vec<(String, String)>,
}

/// The memory of a machine, as its system states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachineMemory {
    /// The total memory, in bytes.
    pub total_bytes: u64,
    /// How much of it the GPU may use, where the system states it.
    pub gpu_limit_bytes: Option<u64>,
}

/// The memory a model may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    /// The bytes an estimate is held against.
    pub bytes: u64,
    /// The machine it was read from; none for a budget the caller gave.
    pub machine: Option<MachineMemory>,
}

impl Budget {
    /// A budget the caller gives, such as a share of the memory or another machine's memory.
    pub fn given(bytes: u64) -> Result<Budget> {
        if bytes == 0 || bytes > MAX_BYTES {
            return Err(Error::InvalidBudget {
                detail: format!("{bytes} bytes is not between 1 and {MAX_BYTES}"),
            });
        }
        Ok(Budget {
            bytes,
            machine: None,
        })
    }

    /// The budget of this machine: the GPU's limit where the system states one, else the total.
    pub fn read(machine: &impl Machine) -> Result<Budget> {
        let memory = machine.read_memory()?;
        Budget::of(memory)
    }

    /// The budget of a machine with this memory: the GPU's limit where it is stated and smaller
    /// than the total, else the total.
    pub fn of(memory: MachineMemory) -> Result<Budget> {
        let unreadable = |detail: String| Error::MachineUnreadable { detail };
        if memory.total_bytes == 0 || memory.total_bytes > MAX_BYTES {
            return Err(unreadable(format!(
                "a total of {} bytes is not between 1 and {MAX_BYTES}",
                memory.total_bytes
            )));
        }
        let bytes = match memory.gpu_limit_bytes {
            Some(0) => return Err(unreadable("the GPU's limit is zero bytes".into())),
            Some(limit) => limit.min(memory.total_bytes),
            None => memory.total_bytes,
        };
        Ok(Budget {
            bytes,
            machine: Some(memory),
        })
    }

    /// Whether this budget was read from a machine that states no GPU limit, so a separate GPU's
    /// memory, if there is one, was not taken into account.
    pub fn gpu_limit_unknown(&self) -> bool {
        matches!(self.machine, Some(m) if m.gpu_limit_bytes.is_none())
    }
}

/// Whether an estimate fits a budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// True when the estimate's total is at most the budget.
    pub fits: bool,
    /// The estimate.
    pub estimate: Estimate,
    /// The budget it was held against.
    pub budget: Budget,
    /// The budget less the estimate's total: left when positive, missing when negative.
    pub margin_bytes: i64,
}

/// The contexts [`crate::Proportion::fit`] may choose from: the multiples of `step` from `lowest`
/// to `highest`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitRange {
    /// The contexts are multiples of this.
    pub step: u64,
    /// The smallest context to consider.
    pub lowest: u64,
    /// The largest context to consider. The model's trained context when none is given.
    pub highest: Option<u64>,
}

impl Default for FitRange {
    /// Multiples of 1,024, from 1,024 to the trained context.
    fn default() -> Self {
        FitRange {
            step: 1024,
            lowest: 1024,
            highest: None,
        }
    }
}
