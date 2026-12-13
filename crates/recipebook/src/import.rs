//! Importing a recommended profile (ADR j2wd): the document that another product hands in, and the
//! checks that make it safe to keep. recipebook fetches nothing and checks no signature; it checks
//! only what the document says.

use std::collections::BTreeSet;

use crate::error::{Error, Result};
use crate::fact::{check_text, Conditions, Fact, FactName, Layer, Value};
use crate::model::ModelId;

/// The most facts one profile may carry.
pub const MAX_IMPORT_FACTS: usize = 256;

/// One fact of a profile: the value, and the conditions it holds under.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileFact {
    /// Which fact.
    pub fact: FactName,
    /// Its value.
    pub value: Value,
    /// The conditions it holds under.
    pub conditions: Conditions,
}

/// A recommended profile for one model, as another product hands it in.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileImport {
    /// The model it is for.
    pub model: ModelId,
    /// Who made it: a label, 1 to 256 characters, without control characters.
    pub source: String,
    /// When it was made, in milliseconds since the Unix epoch.
    pub issued_at_ms: u64,
    /// Its facts. An empty list takes back what the source said before.
    pub facts: Vec<ProfileFact>,
}

/// What an import did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Imported {
    /// How many facts were kept.
    pub kept: usize,
    /// How many facts of the same source were replaced.
    pub replaced: usize,
}

impl ProfileImport {
    /// Checks the profile whole, and gives the facts to keep in the recommended layer. A profile
    /// with any fault gives none, so nothing is kept of it.
    pub fn validate(&self) -> Result<Vec<Fact>> {
        check_text(&self.source)?;
        if self.facts.len() > MAX_IMPORT_FACTS {
            return Err(Error::InvalidInput {
                detail: format!("a profile has at most {MAX_IMPORT_FACTS} facts"),
            });
        }
        let mut seen = BTreeSet::new();
        let mut kept = Vec::with_capacity(self.facts.len());
        for f in &self.facts {
            f.fact.check(&f.value)?;
            let spec = f.fact.spec();
            if spec.measurable {
                // A measured fact is comparable only under its conditions, as a record's is.
                for need in spec.needs {
                    if f.conditions.get(*need).is_none() {
                        return Err(Error::MissingCondition {
                            fact: spec.key.into(),
                            condition: need.name().into(),
                        });
                    }
                }
            }
            let key = (
                f.fact,
                f.conditions
                    .iter()
                    .map(|(c, v)| (c, v.to_string()))
                    .collect::<Vec<_>>(),
            );
            if !seen.insert(key) {
                return Err(Error::InvalidInput {
                    detail: format!("{} is given twice under the same conditions", spec.key),
                });
            }
            kept.push(Fact {
                name: f.fact,
                value: f.value.clone(),
                layer: Layer::Recommended,
                conditions: f.conditions.clone(),
                measured_at_ms: Some(self.issued_at_ms),
                source: Some(self.source.clone()),
            });
        }
        Ok(kept)
    }
}
