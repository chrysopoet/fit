//! The errors of poet-fit. Each has a constant code that a caller matches; the message is for
//! people and carries detail only. Both come from one table, so a variant without a code does not
//! compile and the codes a command prints are never kept by hand.

/// Defines a coded `Error` enum with `code()`, `CODES`, `examples()`, `Display`, and `Error`.
#[doc(hidden)]
#[macro_export]
macro_rules! define_errors {
    ($( $(#[$doc:meta])* $variant:ident { $($field:ident : $ty:ty),* } => $code:literal, $example:expr, $message:expr; )*) => {
        /// What went wrong. Match the variant, or [`Error::code`]; never the message.
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub enum Error {
            $( $(#[$doc])* $variant { $(
                /// Detail of the error.
                $field: $ty
            ),* } ),*
        }

        impl Error {
            /// The constant code of this error.
            pub fn code(&self) -> &'static str {
                match self { $( Error::$variant { .. } => $code ),* }
            }

            /// Every code an error can carry, in the order of the table.
            pub const CODES: &'static [&'static str] = &[ $($code),* ];

            /// One example of each error, in the order of [`Error::CODES`].
            pub fn examples() -> Vec<Error> { vec![ $($example),* ] }
        }

        impl ::std::fmt::Display for Error {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                match self { $( Error::$variant { $($field),* } => { let _ = ($($field),*); write!(f, "{}", $message) } ),* }
            }
        }

        impl ::std::error::Error for Error {}
    };
}

crate::define_errors! {
    /// No file, record or profile is known for this model.
    UnknownModel { id: String } => "unknown_model",
        Error::UnknownModel { id: "ab".into() }, format!("no facts are known for model {id}");
    /// A model file could not be read.
    UnreadableFile { path: String, detail: String } => "unreadable_file",
        Error::UnreadableFile { path: "m.gguf".into(), detail: "no such file".into() }, format!("cannot read {path}: {detail}");
    /// A model file is not in a format an adapter reads.
    UnsupportedFormat { path: String, detail: String } => "unsupported_format",
        Error::UnsupportedFormat { path: "m.bin".into(), detail: "not a GGUF file".into() }, format!("{path} is not in a supported format: {detail}");
    /// A model file's header has a value over a limit of the reader.
    HeaderOverLimit { path: String, detail: String } => "header_over_limit",
        Error::HeaderOverLimit { path: "m.gguf".into(), detail: "too many entries".into() }, format!("the header of {path} is over a limit: {detail}");
    /// A value, a name or a profile is invalid.
    InvalidInput { detail: String } => "invalid_input",
        Error::InvalidInput { detail: "empty value".into() }, format!("invalid input: {detail}");
    /// A fact is not one that a measurement can record.
    NotMeasurable { fact: String } => "not_measurable",
        Error::NotMeasurable { fact: "license".into() }, format!("{fact} is not a fact that can be recorded");
    /// A record lacks a condition its fact needs.
    MissingCondition { fact: String, condition: String } => "missing_condition",
        Error::MissingCondition { fact: "effective_context".into(), condition: "probe".into() }, format!("{fact} needs the condition {condition}");
    /// The store holds a format version this build does not know.
    UnsupportedStoreVersion { found: u64 } => "unsupported_store_version",
        Error::UnsupportedStoreVersion { found: 9 }, format!("the store has format version {found}, which this build does not read");
    /// The store could not be read or written.
    StoreFailed { detail: String } => "store_failed",
        Error::StoreFailed { detail: "disk full".into() }, format!("the store failed: {detail}");
}

/// The result of a poet-fit call.
pub type Result<T> = std::result::Result<T, Error>;
