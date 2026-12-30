//! The errors of the command, with their codes and exit codes. Core errors keep their own codes;
//! the command adds usage and output errors and actionable hints.

use recipebook::Error;
use recipebook_fit::Error as FitError;

/// The code of a command-line usage error.
pub const USAGE: &str = "usage";

/// The code of a result that could not be written.
pub const OUTPUT: &str = "output";

/// Every code an error of the command can carry: recipebook's, recipebook-fit's, then the command's own.
pub fn codes() -> Vec<&'static str> {
    Error::CODES
        .iter()
        .copied()
        .chain(FitError::CODES.iter().copied())
        .chain([USAGE, OUTPUT])
        .collect()
}

/// What failed, with the code a script matches.
pub struct Failure {
    /// The unavailable model fact, when named.
    pub fact: Option<String>,
    /// The constant code.
    pub code: &'static str,
    /// What happened, and what to do next when there is something to do.
    pub message: String,
    /// The exit code of the process.
    pub exit: u8,
}

impl Failure {
    /// A request that was wrong: usage, invalid input, a model or fact that is not known.
    pub fn usage(message: impl Into<String>) -> Failure {
        Failure {
            fact: None,
            code: USAGE,
            message: message.into(),
            exit: 2,
        }
    }

    /// A failure of a recipebook core call, with a hint for the person when there is one.
    pub fn from_core(error: &Error) -> Failure {
        let hint = match error {
            Error::UnknownModel { .. } => {
                " (give the model's file to `recipebook show` first, so its facts are read)"
            }
            Error::UnsupportedStoreVersion { .. } => {
                " (use a newer recipebook, or another --store folder)"
            }
            Error::MissingCondition { .. } => " (see `recipebook schema` for what each fact needs)",
            _ => "",
        };
        let exit = match error {
            Error::UnreadableFile { .. }
            | Error::UnsupportedStoreVersion { .. }
            | Error::StoreFailed { .. } => 1,
            _ => 2,
        };
        Failure {
            fact: None,
            code: error.code(),
            message: format!("{error}{hint}"),
            exit,
        }
    }

    /// A failure of a recipebook-fit call, with a hint for the person when there is one.
    pub fn from_fit(error: &FitError) -> Failure {
        let hint = match error {
            FitError::CacheTypeUnsupported { .. } => " (choose another --cache-type)",
            FitError::ContextOutOfRange { .. } => {
                " (check --context or the --lowest, --highest and --step range. Use --beyond-trained for a larger explicit context)"
            }
            FitError::FactMissing { .. } => " (see what is known with `recipebook show MODEL`)",
            FitError::MachineUnreadable { .. } => " (give the memory with --budget)",
            _ => "",
        };
        let exit = match error {
            FitError::ModelUnreadable { .. } | FitError::MachineUnreadable { .. } => 1,
            _ => 2,
        };
        Failure {
            fact: match error {
                FitError::FactMissing { fact, .. } => Some(fact.clone()),
                _ => None,
            },
            code: error.code(),
            message: format!("{error}{hint}"),
            exit,
        }
    }
}
