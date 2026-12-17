//! [`Recipebook`]: the one place that decides what is known about a model. It reads through the
//! two ports and holds no format and no storage of its own.

use std::path::PathBuf;

use crate::error::{Error, Result};
use crate::fact::{Condition, Conditions, Fact, FactName, Layer, Record, Value, FACTS};
use crate::import::{Imported, ProfileImport};
use crate::model::{CacheType, FileFacts, ModelId};
use crate::port::{ModelFile, ProfileStore};

/// Which model a call is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelRef {
    /// A model file. Its facts are read from it, and kept for later calls by identity.
    File(PathBuf),
    /// A model already known by its identity.
    Id(ModelId),
}

/// What is known about one model, for the conditions asked.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// The model.
    pub id: ModelId,
    /// One fact for each name that has an answer, in the order of the table of facts. A fact that
    /// cannot be derived or was never recorded is absent, never guessed.
    pub facts: Vec<Fact>,
}

impl Profile {
    /// The fact with this name, if there is an answer.
    pub fn get(&self, name: FactName) -> Option<&Fact> {
        self.facts.iter().find(|f| f.name == name)
    }
}

/// The facts of a model, from its file, its recommended profile and its records.
pub struct Recipebook<F, S> {
    files: F,
    store: S,
}

impl<F: ModelFile, S: ProfileStore> Recipebook<F, S> {
    /// A recipebook that reads files through `files` and keeps its data in `store`.
    pub fn new(files: F, store: S) -> Self {
        Recipebook { files, store }
    }

    /// What is known about a model under the conditions asked. A fact answers when every condition
    /// the caller gave is given by the fact, with the same value; facts of the file hold under any
    /// condition. For each name the highest layer that answers wins, and in a layer the newest.
    /// A cache type is needed for the cache fact: when none is asked, f16 is used, and the fact
    /// says so in its conditions.
    pub fn lookup(&self, model: &ModelRef, asked: &Conditions) -> Result<Profile> {
        let (id, doc) = match model {
            ModelRef::Id(id) => {
                let doc = self
                    .store
                    .read(id)?
                    .ok_or_else(|| Error::UnknownModel { id: id.to_string() })?;
                (id.clone(), doc)
            }
            ModelRef::File(path) => {
                let (id, fresh) = self.identify(path)?;
                let mut doc = self.store.read(&id)?.unwrap_or_default();
                // A file whose stamp is new may have changed in a way its identity does not show,
                // such as a chat template, so its facts are read again. Facts are derived data:
                // those another reader kept are read again too, so a newer reader is never
                // shadowed by what an older one kept.
                let reader = self.files.reader(path)?;
                if fresh || doc.file.as_ref().is_none_or(|f| f.reader != reader) {
                    let file = self.files.read(path)?;
                    self.store.keep_file(&id, &file)?;
                    doc.file = Some(file);
                }
                (id, doc)
            }
        };

        let mut candidates = Vec::new();
        if let Some(file) = &doc.file {
            candidates.extend(file_facts(file, asked.cache_type().unwrap_or_default()));
        }
        for fact in doc.recommended {
            fact.name.check(&fact.value)?;
            if fact.conditions.answers(asked) {
                candidates.push(Fact {
                    layer: Layer::Recommended,
                    ..fact
                });
            }
        }
        candidates.extend(
            doc.records
                .iter()
                .filter(|r| r.conditions.answers(asked))
                .map(Record::to_fact),
        );

        let facts = FACTS
            .iter()
            .filter_map(|spec| {
                // `max_by_key` keeps the last of equal keys, so a later entry wins a tie.
                candidates
                    .iter()
                    .filter(|f| f.name == spec.name)
                    .max_by_key(|f| (f.layer, f.measured_at_ms.unwrap_or(0)))
                    .cloned()
            })
            .collect();
        Ok(Profile { id, facts })
    }

    /// Adds a measured value for a model. The record is checked first, and is never changed after.
    pub fn record(&self, id: &ModelId, record: &Record) -> Result<()> {
        record.validate()?;
        self.store.append(id, record)
    }

    /// Keeps a recommended profile in the recommended layer of its model. The profile is checked
    /// whole first, and kept by one write. The facts the same source gave before are replaced, and
    /// those of other sources stay; the file's facts and the records are never touched. Importing
    /// the same profile twice leaves the same store.
    pub fn import(&self, profile: &ProfileImport) -> Result<Imported> {
        let facts = profile.validate()?;
        let replaced = self
            .store
            .replace_recommended(&profile.model, &profile.source, &facts)?;
        Ok(Imported {
            kept: facts.len(),
            replaced,
        })
    }

    /// The models something is kept for.
    pub fn list(&self) -> Result<Vec<ModelId>> {
        self.store.list()
    }

    /// The identity of a file, and whether it had to be worked out because the file's stamp is new.
    fn identify(&self, path: &std::path::Path) -> Result<(ModelId, bool)> {
        let stamp = self.files.stamp(path)?;
        if let Some(id) = self.store.identity(&stamp)? {
            return Ok((id, false));
        }
        let id = self.files.identify(path)?;
        self.store.keep_identity(&stamp, &id)?;
        Ok((id, true))
    }
}

/// The facts the header of a file gives, for one cache type.
fn file_facts(file: &FileFacts, cache: CacheType) -> Vec<Fact> {
    let s = &file.structure;
    let plain = |name, value| Fact {
        name,
        value,
        layer: Layer::File,
        conditions: Conditions::none(),
        measured_at_ms: None,
        source: None,
    };
    let mut facts = vec![
        plain(FactName::FileSizeBytes, Value::Integer(file.size_bytes)),
        plain(FactName::Architecture, Value::Text(s.architecture.clone())),
        plain(
            FactName::MixtureOfExperts,
            Value::Flag(s.mixture_of_experts()),
        ),
        plain(FactName::TrainedContext, Value::Integer(s.trained_context)),
    ];
    if let Some(license) = &s.license {
        facts.push(plain(FactName::License, Value::Text(license.clone())));
    }
    if let Some(bytes) = s.cache_bytes_per_token(cache) {
        let conditions = Conditions::none()
            .with(Condition::CacheType, cache.name())
            .expect("a cache type name is valid");
        facts.push(Fact {
            conditions,
            ..plain(FactName::CacheBytesPerToken, Value::Integer(bytes))
        });
    }
    if let Some(bytes) = s.recurrent_state_bytes() {
        facts.push(plain(FactName::RecurrentStateBytes, Value::Integer(bytes)));
    }
    if let Some(n) = s.vocabulary_size {
        facts.push(plain(FactName::VocabularySize, Value::Integer(n)));
    }
    if let Some(n) = s.hidden_size {
        facts.push(plain(FactName::HiddenSize, Value::Integer(n)));
    }
    if let Some(chat) = s.chat {
        facts.push(plain(
            FactName::ThinkingSwitch,
            Value::Flag(chat.thinking_switch),
        ));
        facts.push(plain(FactName::ToolCalling, Value::Flag(chat.tool_calling)));
        facts.push(plain(
            FactName::RolesAlternate,
            Value::Flag(chat.roles_alternate),
        ));
        facts.push(plain(FactName::SystemFirst, Value::Flag(chat.system_first)));
    }
    if let Some(embedding) = s.embedding {
        facts.push(plain(FactName::EmbeddingModel, Value::Flag(embedding)));
    }
    if let Some(reuse) = s.prefix_reuse() {
        facts.push(plain(
            FactName::PrefixReuse,
            Value::Text(reuse.name().into()),
        ));
    }
    facts
}
