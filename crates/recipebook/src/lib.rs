//! Facts about each model: derived from its file, recommended, and measured. This crate is the
//! core: the types, the rules that turn a model's structure into facts, [`Recipebook`], which
//! decides what is known, and the two ports it needs ([`ModelFile`] and [`ProfileStore`]). It
//! depends on nothing. The decisions are in ADR r3kq.

// Every public item is documented: a product that depends on recipebook reads this API in rustdoc.
#![warn(missing_docs)]

mod book;
mod chat;
mod error;
mod fact;
mod formats;
mod import;
mod model;
mod port;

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
