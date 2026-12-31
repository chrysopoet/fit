//! Facts about each model: derived from its file, recommended, and measured. This crate is the
//! core: the types, the rules that turn a model's structure into facts, [`Recipebook`], which
//! decides what is known, and the two ports it needs ([`ModelFile`] and [`ProfileStore`]). It
//! depends on nothing. The decisions are in `docs/adr/model-facts.md`.

// Every public item is documented: a product that depends on poet-fit reads this API in rustdoc.
#![warn(missing_docs)]

mod book;
pub mod calibration;
mod chat;
mod error;
mod fact;
mod formats;
mod import;
mod model;
mod port;
pub mod tensors;

/// Versioned, descriptive input to a caller's evidence budget. This view
/// retains the origin and conditions of each fact. It never selects a plan.
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceProfile<'a> {
    /// Content identity of the model.
    pub model: &'a ModelId,
    /// Caller-supplied revision of the profile and request configuration.
    pub revision: &'a str,
    /// Context declared by the model or a recommendation.
    pub trained: Option<&'a Fact>,
    /// Passing recall probe under its stated conditions.
    pub effective: Option<&'a Fact>,
    /// Whether a tool-bearing request is supported by the template.
    pub tools: Option<&'a Fact>,
    /// Whether roles have to alternate.
    pub alternating: Option<&'a Fact>,
    /// Whether a system turn must come first.
    pub system_first: Option<&'a Fact>,
}

impl Profile {
    /// Preserve missing limits and format facts. Supply a new revision whenever
    /// the request configuration or profile changes.
    pub fn evidence<'a>(&'a self, revision: &'a str) -> Option<EvidenceProfile<'a>> {
        if revision.trim().is_empty() {
            return None;
        }
        Some(EvidenceProfile {
            model: &self.id,
            revision,
            trained: self.get(FactName::TrainedContext),
            effective: self.get(FactName::EffectiveContext),
            tools: self.get(FactName::ToolCalling),
            alternating: self.get(FactName::RolesAlternate),
            system_first: self.get(FactName::SystemFirst),
        })
    }
}

impl EvidenceProfile<'_> {
    /// Match an archived outcome to the exact snapshot and request conditions.
    /// The caller records the original snapshot alongside the observation.
    pub fn correlate<'a>(
        &self,
        original: &EvidenceProfile<'_>,
        conditions: &Conditions,
        record: &'a Record,
    ) -> Option<&'a Record> {
        (self == original && conditions == &record.conditions && record.validate().is_ok())
            .then_some(record)
    }
}

pub use book::{Explanation, LookupMode, ModelRef, Profile, Recipebook};
pub use chat::{chat_facts, ChatFacts, MAX_TEMPLATE_BYTES};
pub use error::{Error, Result};
pub use fact::{
    Condition, ConditionKind, Conditions, Fact, FactName, FactSpec, Layer, Record, Value,
    ValueKind, FACTS, MAX_NUMBER, MAX_TEXT_LEN,
};
pub use formats::Formats;
pub use import::{Imported, ProfileFact, ProfileImport, Replacement, MAX_IMPORT_FACTS};
pub use model::{CacheType, FileFacts, LayerKind, ModelId, ModelStructure, PrefixReuse};
pub use port::{FileStamp, ModelDoc, ModelFile, ProfileStore};
