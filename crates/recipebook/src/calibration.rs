//! Exact identity for matching measurements, independent of display names.

use crate::ModelId;

/// Required fields, in diagnostic order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Field {
    /// Model file or folder digest.
    Model,
    /// Runtime binary revision.
    Runtime,
    /// Tokenizer identity.
    Tokenizer,
    /// Resolved template identity.
    Template,
    /// Effective context in tokens.
    Context,
    /// Cache layout, including precision.
    Cache,
    /// Host-supplied machine identity.
    Machine,
    /// Host-supplied load conditions.
    Load,
}

impl Field {
    /// All fields needed to compare two observations.
    pub const ALL: [Self; 8] = [
        Self::Model,
        Self::Runtime,
        Self::Tokenizer,
        Self::Template,
        Self::Context,
        Self::Cache,
        Self::Machine,
        Self::Load,
    ];
}

/// A complete set of values and their sources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key(std::collections::BTreeMap<Field, (String, String)>);

impl Key {
    /// Read (field, value, source) triples. Report the first duplicate, invalid
    /// or missing field. Use explicit identifiers for known absent components.
    pub fn read<'a>(
        inputs: impl IntoIterator<Item = (Field, &'a str, &'a str)>,
    ) -> Result<Self, Field> {
        let mut fields = std::collections::BTreeMap::new();
        for (field, value, source) in inputs {
            if source.trim().is_empty() || value.trim().is_empty() || fields.contains_key(&field) {
                return Err(field);
            }
            let value = match field {
                Field::Model => ModelId::parse(value).map_err(|_| field)?.to_string(),
                Field::Context => value
                    .parse::<std::num::NonZeroU64>()
                    .map_err(|_| field)?
                    .to_string(),
                _ => value.to_owned(),
            };
            fields.insert(field, (value, source.to_owned()));
        }
        for field in Field::ALL {
            if !fields.contains_key(&field) {
                return Err(field);
            }
        }
        Ok(Self(fields))
    }

    /// The canonical field value and its provenance.
    pub fn get(&self, field: Field) -> (&str, &str) {
        let (value, source) = &self.0[&field];
        (value, source)
    }

    /// Reject a stale calibration, naming the first difference.
    pub fn matches(&self, recorded: &Self) -> Result<(), Field> {
        for field in Field::ALL {
            if self.get(field) != recorded.get(field) {
                return Err(field);
            }
        }
        Ok(())
    }
}
