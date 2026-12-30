//! The adapter of the `ModelFacts` port that reads a model's facts through recipebook's
//! library. The product that composes it chooses recipebook's model formats and store.

use std::path::Path;

use crate::{CacheType, Error, Facts, ModelFacts, Result};
use recipebook::{
    Condition, Conditions, Error as BookError, FactName, ModelFile, ModelRef, ProfileStore,
    Recipebook, Value,
};

/// A source of facts that asks a [`Recipebook`].
pub struct RecipebookFacts<F, S> {
    book: Recipebook<F, S>,
}

impl<F: ModelFile, S: ProfileStore> RecipebookFacts<F, S> {
    /// Asks `book` for the facts of each model.
    pub fn new(book: Recipebook<F, S>) -> Self {
        RecipebookFacts { book }
    }
}

impl<F: ModelFile, S: ProfileStore> ModelFacts for RecipebookFacts<F, S> {
    fn read(&self, model: &Path, cache_type: CacheType) -> Result<Facts> {
        self.identified(model, cache_type).map(|(_, facts)| facts)
    }

    fn identified(&self, model: &Path, cache_type: CacheType) -> Result<(Option<String>, Facts)> {
        let name = model.display().to_string();
        let unreadable = |detail: String| Error::ModelUnreadable {
            model: name.clone(),
            detail,
        };
        let asked = Conditions::none()
            .with(Condition::CacheType, cache_type.name())
            .map_err(|e| unreadable(e.to_string()))?;
        let profile = self
            .book
            .lookup(&ModelRef::File(model.to_path_buf()), &asked)
            .map_err(|e| unreadable(describe(&e)))?;
        let integer = |fact: FactName| match profile.get(fact).map(|f| &f.value) {
            Some(Value::Integer(n)) => Some(*n),
            _ => None,
        };
        let needed = |fact: FactName| {
            integer(fact).ok_or_else(|| Error::FactMissing {
                model: name.clone(),
                fact: fact.key().into(),
            })
        };
        Ok((
            Some(profile.id.to_string()),
            Facts {
                weights_bytes: needed(FactName::FileSizeBytes)?,
                cache_bytes_per_token: needed(FactName::CacheBytesPerToken)?,
                // recipebook gives no recurrent state for a model without recurrent layers.
                recurrent_state_bytes: integer(FactName::RecurrentStateBytes).unwrap_or(0),
                trained_context: integer(FactName::TrainedContext),
            },
        ))
    }
}

/// recipebook's error as detail, with its code, so a log keeps what recipebook decided.
fn describe(error: &BookError) -> String {
    format!("{error} ({})", error.code())
}
