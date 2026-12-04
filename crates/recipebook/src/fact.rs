//! Facts, the conditions they hold under, and the records that carry measured ones. The table of
//! facts and the table of conditions are the one place their names, units and rules are kept; the
//! schema of a command and the checks of a record are read from them.

use crate::error::{Error, Result};
use crate::model::{CacheType, PrefixReuse};

/// The longest text of a value or a condition, in characters.
pub const MAX_TEXT_LEN: usize = 256;
/// The largest number a value may hold. It keeps every integer exact in a 64-bit float.
pub const MAX_NUMBER: u64 = 1 << 53;

/// A condition a fact can hold under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Condition {
    /// The inference engine that ran the model.
    Engine,
    /// The engine's version.
    EngineVersion,
    /// The machine the measurement ran on.
    Machine,
    /// The type of the KV cache.
    CacheType,
    /// The depth of context a speed was measured at, in tokens.
    Context,
    /// The context size a probe tested, in tokens.
    TestedContext,
    /// The name of the probe.
    Probe,
    /// The probe's version.
    ProbeVersion,
}

/// What a condition's value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionKind {
    /// Free text, up to [`MAX_TEXT_LEN`] characters, without control characters.
    Text,
    /// One of the cache types.
    CacheType,
    /// A whole number of tokens, over zero.
    Tokens,
}

impl Condition {
    /// Every condition, in a fixed order.
    pub const ALL: [Condition; 8] = [
        Condition::Engine,
        Condition::EngineVersion,
        Condition::Machine,
        Condition::CacheType,
        Condition::Context,
        Condition::TestedContext,
        Condition::Probe,
        Condition::ProbeVersion,
    ];

    /// The stable name of the condition.
    pub fn name(self) -> &'static str {
        match self {
            Condition::Engine => "engine",
            Condition::EngineVersion => "engine_version",
            Condition::Machine => "machine",
            Condition::CacheType => "cache_type",
            Condition::Context => "context",
            Condition::TestedContext => "tested_context",
            Condition::Probe => "probe",
            Condition::ProbeVersion => "probe_version",
        }
    }

    /// What its value is.
    pub fn kind(self) -> ConditionKind {
        match self {
            Condition::CacheType => ConditionKind::CacheType,
            Condition::Context | Condition::TestedContext => ConditionKind::Tokens,
            _ => ConditionKind::Text,
        }
    }

    /// The condition with this name.
    pub fn parse(name: &str) -> Result<Condition> {
        Condition::ALL
            .into_iter()
            .find(|c| c.name() == name)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("{name:?} is not a condition"),
            })
    }
}

/// The conditions a fact holds under, or that a caller asks for. Each is optional.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Conditions {
    values: std::collections::BTreeMap<Condition, String>,
}

impl Conditions {
    /// No conditions.
    pub fn none() -> Conditions {
        Conditions::default()
    }

    /// These conditions with one more, after checking its value. A value is kept as text, and a
    /// cache type or a token count is kept in its canonical form.
    pub fn with(mut self, condition: Condition, value: &str) -> Result<Conditions> {
        let canonical = match condition.kind() {
            ConditionKind::Text => {
                check_text(value)?;
                value.to_string()
            }
            ConditionKind::CacheType => CacheType::parse(value)?.name().to_string(),
            ConditionKind::Tokens => match value.parse::<u64>() {
                Ok(n) if n > 0 && n <= MAX_NUMBER && n.to_string() == value => value.to_string(),
                _ => {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "{} is a whole number of tokens over zero",
                            condition.name()
                        ),
                    })
                }
            },
        };
        self.values.insert(condition, canonical);
        Ok(self)
    }

    /// The value of a condition, if it is given.
    pub fn get(&self, condition: Condition) -> Option<&str> {
        self.values.get(&condition).map(String::as_str)
    }

    /// The conditions given, in the order of [`Condition::ALL`].
    pub fn iter(&self) -> impl Iterator<Item = (Condition, &str)> {
        self.values.iter().map(|(c, v)| (*c, v.as_str()))
    }

    /// The cache type given, if any. The value was checked when it was set.
    pub fn cache_type(&self) -> Option<CacheType> {
        self.get(Condition::CacheType)
            .and_then(|v| CacheType::parse(v).ok())
    }

    /// Whether a fact that holds under `self` answers a caller who asked for `asked`: every
    /// condition the caller gave is given here, with the same value.
    pub fn answers(&self, asked: &Conditions) -> bool {
        asked.iter().all(|(c, v)| self.get(c) == Some(v))
    }
}

pub(crate) fn check_text(value: &str) -> Result<()> {
    if value.is_empty()
        || value.chars().count() > MAX_TEXT_LEN
        || value.chars().any(char::is_control)
    {
        return Err(Error::InvalidInput {
            detail: format!("a text is 1 to {MAX_TEXT_LEN} characters without control characters"),
        });
    }
    Ok(())
}

/// The kind of value a fact has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueKind {
    /// A whole number.
    Integer,
    /// A number that may have a fraction.
    Float,
    /// Text.
    Text,
    /// True or false.
    Flag,
}

/// The value of a fact.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A whole number.
    Integer(u64),
    /// A number that may have a fraction.
    Float(f64),
    /// Text.
    Text(String),
    /// True or false.
    Flag(bool),
}

impl Value {
    /// The kind of this value.
    pub fn kind(&self) -> ValueKind {
        match self {
            Value::Integer(_) => ValueKind::Integer,
            Value::Float(_) => ValueKind::Float,
            Value::Text(_) => ValueKind::Text,
            Value::Flag(_) => ValueKind::Flag,
        }
    }
}

/// A fact about a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FactName {
    /// The size of the model file.
    FileSizeBytes,
    /// The architecture's name.
    Architecture,
    /// Whether the model is a mixture of experts.
    MixtureOfExperts,
    /// The context length the model was trained for.
    TrainedContext,
    /// The licence the file names.
    License,
    /// The cache's bytes for one token of context.
    CacheBytesPerToken,
    /// The recurrent state's bytes for one sequence.
    RecurrentStateBytes,
    /// How a prompt's prefix is reused.
    PrefixReuse,
    /// Generation speed, in tokens per second.
    GenerationTokensPerSecond,
    /// Prompt-reading speed, in tokens per second.
    PromptTokensPerSecond,
    /// The context size at which a recall probe passes.
    EffectiveContext,
    /// Whether the chat template has a switch for the model's thinking mode.
    ThinkingSwitch,
    /// Whether the chat template handles the tools a request offers.
    ToolCalling,
    /// Whether the chat template refuses turns that do not alternate.
    RolesAlternate,
    /// Whether the chat template refuses a system message that is not first.
    SystemFirst,
    /// Whether the file states a pooling type, as an embedding model does.
    EmbeddingModel,
    /// The number of tokens in the vocabulary.
    VocabularySize,
    /// The width of the hidden state, per token.
    HiddenSize,
}

/// What the table says about one fact.
#[derive(Debug, Clone, Copy)]
pub struct FactSpec {
    /// The fact.
    pub name: FactName,
    /// Its stable name.
    pub key: &'static str,
    /// Its unit, or empty.
    pub unit: &'static str,
    /// What its value is.
    pub kind: ValueKind,
    /// Whether a measurement can record it.
    pub measurable: bool,
    /// The conditions a record of it must give.
    pub needs: &'static [Condition],
    /// What it is, for people.
    pub meaning: &'static str,
}

use Condition as C;

/// The table of facts. Names, units, kinds and the conditions a record needs are kept here only.
pub const FACTS: [FactSpec; 18] = [
    FactSpec { name: FactName::FileSizeBytes, key: "file_size_bytes", unit: "bytes", kind: ValueKind::Integer, measurable: false, needs: &[], meaning: "The size of the model file." },
    FactSpec { name: FactName::Architecture, key: "architecture", unit: "", kind: ValueKind::Text, measurable: false, needs: &[], meaning: "The architecture's name, as the file gives it." },
    FactSpec { name: FactName::MixtureOfExperts, key: "mixture_of_experts", unit: "", kind: ValueKind::Flag, measurable: false, needs: &[], meaning: "Whether the model is a mixture of experts." },
    FactSpec { name: FactName::TrainedContext, key: "trained_context", unit: "tokens", kind: ValueKind::Integer, measurable: false, needs: &[], meaning: "The context length the model was trained for." },
    FactSpec { name: FactName::License, key: "license", unit: "", kind: ValueKind::Text, measurable: false, needs: &[], meaning: "The licence the file names." },
    FactSpec { name: FactName::CacheBytesPerToken, key: "cache_bytes_per_token", unit: "bytes", kind: ValueKind::Integer, measurable: false, needs: &[], meaning: "The cache's bytes for one token of context, over the layers that keep a cache, for the cache type given in its conditions." },
    FactSpec { name: FactName::RecurrentStateBytes, key: "recurrent_state_bytes", unit: "bytes", kind: ValueKind::Integer, measurable: false, needs: &[], meaning: "The recurrent state's bytes for one sequence. Absent for a model with no recurrent layer." },
    FactSpec { name: FactName::PrefixReuse, key: "prefix_reuse", unit: "", kind: ValueKind::Text, measurable: false, needs: &[], meaning: "How a prompt's prefix is reused: dense, or hybrid_with_checkpoints." },
    FactSpec { name: FactName::GenerationTokensPerSecond, key: "generation_tokens_per_second", unit: "tokens/s", kind: ValueKind::Float, measurable: true, needs: &[C::Engine, C::EngineVersion, C::Machine, C::CacheType, C::Context], meaning: "Generation speed at a depth of context." },
    FactSpec { name: FactName::PromptTokensPerSecond, key: "prompt_tokens_per_second", unit: "tokens/s", kind: ValueKind::Float, measurable: true, needs: &[C::Engine, C::EngineVersion, C::Machine, C::CacheType, C::Context], meaning: "Prompt-reading speed at a depth of context." },
    FactSpec { name: FactName::EffectiveContext, key: "effective_context", unit: "tokens", kind: ValueKind::Integer, measurable: true, needs: &[C::Engine, C::CacheType, C::Probe, C::ProbeVersion, C::TestedContext], meaning: "The context size at which a recall probe passes, for one file, cache type and engine. Comparable only when the probe and the tested context match." },
    FactSpec { name: FactName::ThinkingSwitch, key: "thinking_switch", unit: "", kind: ValueKind::Flag, measurable: false, needs: &[], meaning: "True when the chat template mentions enable_thinking, a switch for the model's thinking mode. Absent when the file has no template." },
    FactSpec { name: FactName::ToolCalling, key: "tool_calling", unit: "", kind: ValueKind::Flag, measurable: false, needs: &[], meaning: "True when the chat template mentions tools, so the model can call the tools a request offers. Absent when the file has no template." },
    FactSpec { name: FactName::RolesAlternate, key: "roles_alternate", unit: "", kind: ValueKind::Flag, measurable: false, needs: &[], meaning: "True when the chat template refuses a prompt whose user and assistant turns do not alternate. Absent when the file has no template." },
    FactSpec { name: FactName::SystemFirst, key: "system_first", unit: "", kind: ValueKind::Flag, measurable: false, needs: &[], meaning: "True when the chat template refuses a system message that is not the first message. Absent when the file has no template." },
    FactSpec { name: FactName::EmbeddingModel, key: "embedding_model", unit: "", kind: ValueKind::Flag, measurable: false, needs: &[], meaning: "True when the file states a pooling type, as an embedding model does. Absent when the format does not say." },
    FactSpec { name: FactName::VocabularySize, key: "vocabulary_size", unit: "tokens", kind: ValueKind::Integer, measurable: false, needs: &[], meaning: "The number of tokens in the vocabulary, as the file states it. Absent when it does not." },
    FactSpec { name: FactName::HiddenSize, key: "hidden_size", unit: "values", kind: ValueKind::Integer, measurable: false, needs: &[], meaning: "The width of the hidden state, per token, as the file states it. Absent when it does not." },
];

impl FactName {
    /// What the table says about this fact.
    pub fn spec(self) -> &'static FactSpec {
        FACTS
            .iter()
            .find(|s| s.name == self)
            .expect("every fact is in the table")
    }

    /// The stable name of the fact.
    pub fn key(self) -> &'static str {
        self.spec().key
    }

    /// The fact with this name.
    pub fn parse(key: &str) -> Result<FactName> {
        FACTS
            .iter()
            .find(|s| s.key == key)
            .map(|s| s.name)
            .ok_or_else(|| Error::InvalidInput {
                detail: format!("{key:?} is not a fact"),
            })
    }

    /// Checks a value against this fact's kind and bounds.
    pub fn check(self, value: &Value) -> Result<()> {
        let spec = self.spec();
        if value.kind() != spec.kind {
            return Err(Error::InvalidInput {
                detail: format!("{} takes a {:?} value", spec.key, spec.kind),
            });
        }
        match value {
            Value::Integer(n) if *n > MAX_NUMBER => Err(Error::InvalidInput {
                detail: format!("{} is over {MAX_NUMBER}", spec.key),
            }),
            Value::Float(x) if !x.is_finite() || *x < 0.0 || *x > MAX_NUMBER as f64 => {
                Err(Error::InvalidInput {
                    detail: format!("{} is a finite number from 0 to {MAX_NUMBER}", spec.key),
                })
            }
            Value::Text(t) => {
                check_text(t)?;
                if self == FactName::PrefixReuse && !PrefixReuse::ALL.iter().any(|p| p.name() == t)
                {
                    return Err(Error::InvalidInput {
                        detail: "prefix_reuse is dense or hybrid_with_checkpoints".into(),
                    });
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// Where a fact comes from. A later layer overrides an earlier one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Layer {
    /// Derived from the model file's header.
    File,
    /// From a profile file that someone ships.
    Recommended,
    /// Recorded from a measurement.
    Measured,
}

impl Layer {
    /// The stable name of the layer.
    pub fn name(self) -> &'static str {
        match self {
            Layer::File => "file",
            Layer::Recommended => "recommended",
            Layer::Measured => "measured",
        }
    }
}

/// One fact about a model, with where it came from and what it holds under.
#[derive(Debug, Clone, PartialEq)]
pub struct Fact {
    /// Which fact.
    pub name: FactName,
    /// Its value.
    pub value: Value,
    /// The layer it came from.
    pub layer: Layer,
    /// The conditions it holds under.
    pub conditions: Conditions,
    /// When it was measured, or for a recommended fact when it was made, in milliseconds since the
    /// Unix epoch, if that is known.
    pub measured_at_ms: Option<u64>,
    /// Who made it, for a recommended fact that was imported; none for the other layers and for a
    /// recommended fact written by hand.
    pub source: Option<String>,
}

/// A measured value and the conditions it was measured under. A record is never changed.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// Which fact was measured.
    pub fact: FactName,
    /// The value.
    pub value: Value,
    /// The conditions it was measured under.
    pub conditions: Conditions,
    /// When it was measured, in milliseconds since the Unix epoch.
    pub measured_at_ms: u64,
}

impl Record {
    /// Checks the record: the fact can be measured, its value fits, and every condition it needs
    /// is given.
    pub fn validate(&self) -> Result<()> {
        let spec = self.fact.spec();
        if !spec.measurable {
            return Err(Error::NotMeasurable {
                fact: spec.key.into(),
            });
        }
        self.fact.check(&self.value)?;
        for need in spec.needs {
            if self.conditions.get(*need).is_none() {
                return Err(Error::MissingCondition {
                    fact: spec.key.into(),
                    condition: need.name().into(),
                });
            }
        }
        Ok(())
    }

    /// The record as a fact of the measured layer.
    pub fn to_fact(&self) -> Fact {
        Fact {
            name: self.fact,
            value: self.value.clone(),
            layer: Layer::Measured,
            conditions: self.conditions.clone(),
            measured_at_ms: Some(self.measured_at_ms),
            source: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fact_is_in_the_table_once_and_parses_back() {
        for spec in FACTS {
            assert_eq!(FactName::parse(spec.key).unwrap(), spec.name);
            assert_eq!(spec.name.spec().key, spec.key);
        }
        let mut keys: Vec<_> = FACTS.iter().map(|s| s.key).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), FACTS.len());
    }

    #[test]
    fn conditions_are_checked_and_canonical() {
        let c = Conditions::none()
            .with(Condition::CacheType, "q8_0")
            .unwrap()
            .with(Condition::Context, "8192")
            .unwrap();
        assert_eq!(c.cache_type(), Some(CacheType::Q8_0));
        assert_eq!(c.get(Condition::Context), Some("8192"));
        assert!(Conditions::none()
            .with(Condition::Context, "08192")
            .is_err());
        assert!(Conditions::none().with(Condition::Context, "0").is_err());
        assert!(Conditions::none()
            .with(Condition::CacheType, "f32")
            .is_err());
        assert!(Conditions::none().with(Condition::Engine, "").is_err());
        assert!(Conditions::none().with(Condition::Engine, "a\nb").is_err());
        assert!(Conditions::none()
            .with(Condition::Engine, &"x".repeat(MAX_TEXT_LEN + 1))
            .is_err());
    }

    #[test]
    fn a_fact_answers_only_the_conditions_it_has_with_the_same_value() {
        let have = Conditions::none()
            .with(Condition::Engine, "llama.cpp")
            .unwrap()
            .with(Condition::Context, "4096")
            .unwrap();
        assert!(have.answers(&Conditions::none()));
        assert!(have.answers(
            &Conditions::none()
                .with(Condition::Engine, "llama.cpp")
                .unwrap()
        ));
        assert!(!have.answers(&Conditions::none().with(Condition::Engine, "mlx").unwrap()));
        assert!(!have.answers(&Conditions::none().with(Condition::Machine, "m5").unwrap()));
    }

    #[test]
    fn a_record_needs_a_measurable_fact_a_fitting_value_and_its_conditions() {
        let full = Conditions::none()
            .with(Condition::Engine, "llama.cpp")
            .unwrap()
            .with(Condition::EngineVersion, "b1")
            .unwrap()
            .with(Condition::Machine, "m5")
            .unwrap()
            .with(Condition::CacheType, "f16")
            .unwrap()
            .with(Condition::Context, "4096")
            .unwrap();
        let ok = Record {
            fact: FactName::GenerationTokensPerSecond,
            value: Value::Float(40.5),
            conditions: full.clone(),
            measured_at_ms: 1,
        };
        assert!(ok.validate().is_ok());
        let not_measurable = Record {
            fact: FactName::License,
            value: Value::Text("mit".into()),
            conditions: full.clone(),
            measured_at_ms: 1,
        };
        assert_eq!(
            not_measurable.validate().unwrap_err().code(),
            "not_measurable"
        );
        let missing = Record {
            conditions: Conditions::none(),
            ..ok.clone()
        };
        assert_eq!(missing.validate().unwrap_err().code(), "missing_condition");
        for bad in [
            Value::Float(f64::NAN),
            Value::Float(-1.0),
            Value::Float(f64::INFINITY),
            Value::Integer(3),
            Value::Text("x".into()),
        ] {
            let r = Record {
                value: bad,
                ..ok.clone()
            };
            assert_eq!(r.validate().unwrap_err().code(), "invalid_input");
        }
    }

    #[test]
    fn prefix_reuse_takes_only_its_two_values() {
        assert!(FactName::PrefixReuse
            .check(&Value::Text("dense".into()))
            .is_ok());
        assert!(FactName::PrefixReuse
            .check(&Value::Text("sparse".into()))
            .is_err());
    }
}
