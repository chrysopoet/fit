//! The errors of poet-fit-calc. Each has a constant code that a caller matches; the message is for
//! people and carries detail only. Both come from one table, so a variant without a code does not
//! compile and the codes a command prints are never kept by hand.

poet_fit::define_errors! {
    /// The model could not be read, or is not in a format the source of facts reads.
    ModelUnreadable { model: String, detail: String } => "model_unreadable",
        Error::ModelUnreadable { model: "m.gguf".into(), detail: "no such file".into() }, format!("cannot read the model {model}: {detail}");
    /// A fact the estimate needs is not known for the model.
    FactMissing { model: String, fact: String } => "fact_missing",
        Error::FactMissing { model: "m.gguf".into(), fact: "cache_bytes_per_token".into() }, format!("the model {model} has no {fact}, so its memory cannot be estimated");
    /// The engine does not support the cache type asked for.
    CacheTypeUnsupported { cache_type: String, engine: String } => "cache_type_unsupported",
        Error::CacheTypeUnsupported { cache_type: "q4_0".into(), engine: "example".into() }, format!("{engine} does not support the cache type {cache_type}");
    /// The context, or a range of contexts, is outside what may be asked.
    ContextOutOfRange { context: u64, detail: String } => "context_out_of_range",
        Error::ContextOutOfRange { context: 0, detail: "a context has at least one token".into() }, format!("the context {context} is out of range: {detail}");
    /// A part of the request other than the context is invalid.
    InvalidRequest { detail: String } => "invalid_request",
        Error::InvalidRequest { detail: "a request has at least one sequence".into() }, format!("invalid request: {detail}");
    /// The budget is invalid.
    InvalidBudget { detail: String } => "invalid_budget",
        Error::InvalidBudget { detail: "a budget is more than zero bytes".into() }, format!("invalid budget: {detail}");
    /// The machine's memory could not be read.
    MachineUnreadable { detail: String } => "machine_unreadable",
        Error::MachineUnreadable { detail: "the system gave no total memory".into() }, format!("cannot read the machine's memory: {detail}");
}

/// The result of a poet-fit-calc call.
pub type Result<T> = std::result::Result<T, Error>;
