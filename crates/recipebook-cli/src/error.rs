//! The errors of the command, with their codes and exit codes. A core error keeps its own code; the
//! command adds the usage error and what to do next.

use recipebook::Error;

/// The code of a command-line usage error. Every other code is a core error's.
pub const USAGE: &str = "usage";

/// Every code an error of the command can carry: the core's, then the command's own.
pub fn codes() -> Vec<&'static str> {
    Error::CODES.iter().copied().chain([USAGE]).collect()
}

/// What failed, with the code a script matches.
pub struct Failure {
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
            code: USAGE,
            message: message.into(),
            exit: 2,
        }
    }

    /// A failure of a core call, with a hint for the person when there is one.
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
            code: error.code(),
            message: format!("{error}{hint}"),
            exit,
        }
    }
}
