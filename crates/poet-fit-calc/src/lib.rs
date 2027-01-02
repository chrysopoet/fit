//! Predicts the memory a model needs to run with a context, and whether it fits a budget.
//!
//! This crate consolidates the pre-load fit predictor alongside `poet-fit`:
//!
//! - Pure core types, estimate arithmetic, verdicts, context-fit search, and the three ports
//!   ([`ModelFacts`], [`EngineMemory`], and [`Machine`]).
//! - [`facts`]: [`FitFacts`] reading model facts from a [`poet_fit::FactBook`].
//! - [`llamacpp`] and [`mlx`]: engine memory adapters for `llama.cpp` and MLX.
//! - [`machine`]: host memory and macOS Metal GPU budget readings.
//! - `testkit` (behind the `testkit` feature): fake adapters and port contracts.

#![warn(missing_docs)]

pub mod cpu_microarch;
pub mod device;
mod error;
mod estimator;
pub mod facts;
pub mod kv_decode;
pub mod llamacpp;
pub mod machine;
pub mod mlx;
mod port;
pub mod residency;
#[cfg(feature = "testkit")]
pub mod testkit;
mod types;
pub mod units;

pub use crate::estimator::{Decision, Estimator};
pub use error::{Error, Result};
pub use facts::FitFacts;
pub use llamacpp::LlamaCpp;
pub use machine::{budget, BudgetSource, ThisMachine};
pub use mlx::Mlx;
pub use port::{Allocation, EngineMemory, Machine, ModelFacts};
pub use types::{
    Budget, CacheType, Estimate, Facts, FitRange, MachineMemory, Request, Verdict, MAX_BYTES,
    MAX_CONTEXT, MAX_SEQUENCES,
};
