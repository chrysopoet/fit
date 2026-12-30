//! Fake adapters of the three fit ports, each able to fail on demand, and the contract every
//! adapter of a port passes. Tests of the core use the fakes; each adapter's tests run the contract
//! of its port, and so do the fakes' own tests, so a fake behaves like the real thing.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::{
    Budget, CacheType, EngineMemory, Error, Facts, FitRange, Machine, MachineMemory, ModelFacts,
    Proportion, Request, Result, MAX_BYTES, MAX_CONTEXT, MAX_SEQUENCES,
};

/// Facts of a dense model: `weights` bytes, `per_token` cache bytes per token, no recurrent state,
/// trained for `trained` tokens.
pub fn dense(weights: u64, per_token: u64, trained: u64) -> Facts {
    Facts {
        weights_bytes: weights,
        cache_bytes_per_token: per_token,
        recurrent_state_bytes: 0,
        trained_context: Some(trained),
    }
}

/// A source of facts that answers from a table, by path and cache type.
#[derive(Default)]
pub struct FakeModels {
    facts: RefCell<HashMap<(PathBuf, CacheType), Facts>>,
    missing: RefCell<HashMap<PathBuf, String>>,
    reads: Cell<usize>,
}

impl FakeModels {
    /// A source that knows no model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Answers `facts` for `path` and `cache_type`.
    pub fn put(&self, path: &str, cache_type: CacheType, facts: Facts) {
        self.facts
            .borrow_mut()
            .insert((PathBuf::from(path), cache_type), facts);
    }

    /// Answers `facts` for `path`, for every cache type.
    pub fn put_all(&self, path: &str, facts: Facts) {
        for cache_type in CacheType::ALL {
            self.put(path, cache_type, facts.clone());
        }
    }

    /// Answers that `path` lacks the fact `fact`.
    pub fn lack(&self, path: &str, fact: &str) {
        self.missing
            .borrow_mut()
            .insert(PathBuf::from(path), fact.to_string());
    }

    /// How many times a model was read.
    pub fn reads(&self) -> usize {
        self.reads.get()
    }
}

impl ModelFacts for FakeModels {
    fn read(&self, model: &Path, cache_type: CacheType) -> Result<Facts> {
        self.reads.set(self.reads.get() + 1);
        let name = model.display().to_string();
        if let Some(fact) = self.missing.borrow().get(model) {
            return Err(Error::FactMissing {
                model: name,
                fact: fact.clone(),
            });
        }
        self.facts
            .borrow()
            .get(&(model.to_path_buf(), cache_type))
            .cloned()
            .ok_or(Error::ModelUnreadable {
                model: name,
                detail: "the fake knows no such model".into(),
            })
    }
}

/// An engine whose buffers are a fixed amount plus an amount per token of context and sequence.
#[derive(Debug, Clone)]
pub struct FakeEngine {
    /// The buffers with no context.
    pub fixed: u64,
    /// The buffers added per token of context, per sequence.
    pub per_token: u64,
    /// The cache types it supports.
    pub supported: Vec<CacheType>,
    /// Its default cache type.
    pub default: CacheType,
}

impl FakeEngine {
    /// An engine with `fixed` bytes of buffers that supports every cache type, f16 by default.
    pub fn fixed(fixed: u64) -> Self {
        FakeEngine {
            fixed,
            per_token: 0,
            supported: CacheType::ALL.to_vec(),
            default: CacheType::F16,
        }
    }
}

impl EngineMemory for FakeEngine {
    fn name(&self) -> &str {
        "fake engine"
    }

    fn default_cache_type(&self) -> CacheType {
        self.default
    }

    fn supports(&self, cache_type: CacheType) -> bool {
        self.supported.contains(&cache_type)
    }

    fn estimate_buffers(&self, _: &Facts, context: u64, sequences: u32) -> u64 {
        self.fixed.saturating_add(
            self.per_token
                .saturating_mul(context)
                .saturating_mul(u64::from(sequences)),
        )
    }
}

/// A machine with a stated memory, or one whose memory cannot be read.
pub struct FakeMachine(pub Option<MachineMemory>);

impl Machine for FakeMachine {
    fn read_memory(&self) -> Result<MachineMemory> {
        self.0.ok_or(Error::MachineUnreadable {
            detail: "the fake machine refuses".into(),
        })
    }
}

/// What a source of facts is expected to answer for one model.
pub struct ModelFactsCase<'a> {
    /// The model's file or folder.
    pub model: &'a Path,
    /// The cache type asked.
    pub cache_type: CacheType,
    /// The facts it must answer.
    pub expected: Facts,
}

/// The contract of [`ModelFacts`]: a known model gives its facts, a path that is not a model is
/// `model_unreadable`, and the same question gives the same answer twice.
pub fn model_facts_contract(source: &impl ModelFacts, case: &ModelFactsCase, not_a_model: &Path) {
    let first = source
        .read(case.model, case.cache_type)
        .expect("a known model is read");
    assert_eq!(
        first,
        case.expected,
        "the facts of {}",
        case.model.display()
    );
    assert_eq!(
        source
            .read(case.model, case.cache_type)
            .expect("read again"),
        first,
        "the same question gives the same answer"
    );
    let refused = source
        .read(not_a_model, case.cache_type)
        .expect_err("a path that is not a model is refused");
    assert_eq!(refused.code(), "model_unreadable");
}

/// The contract of [`EngineMemory`]: it supports its own default cache type, and its buffers never
/// fall as the context or the sequences grow, from the smallest request to the largest.
pub fn engine_memory_contract(engine: &impl EngineMemory) {
    search_agrees_with_enumeration(engine);
    assert!(!engine.name().is_empty(), "an engine has a name");
    assert!(
        engine.supports(engine.default_cache_type()),
        "an engine supports its default cache type"
    );
    let facts = [
        dense(1 << 30, 1 << 17, 1 << 15),
        Facts {
            weights_bytes: MAX_BYTES,
            cache_bytes_per_token: 1 << 20,
            recurrent_state_bytes: 1 << 28,
            trained_context: None,
        },
    ];
    let contexts = [1, 512, 4096, 32_768, 131_072, MAX_CONTEXT];
    for facts in &facts {
        for sequences in [1, 2, MAX_SEQUENCES] {
            let mut previous = 0;
            for context in contexts {
                let buffers = engine.estimate_buffers(facts, context, sequences);
                assert!(
                    buffers >= previous,
                    "buffers fell from {previous} to {buffers} at context {context}"
                );
                previous = buffers;
            }
        }
        for context in contexts {
            assert!(
                engine.estimate_buffers(facts, context, 2)
                    >= engine.estimate_buffers(facts, context, 1),
                "buffers fell with more sequences at context {context}"
            );
        }
    }
}

fn search_agrees_with_enumeration(engine: &impl EngineMemory) {
    for per_token in [0, 7] {
        let models = FakeModels::new();
        models.put_all("fixture", dense(1024, per_token, 19));
        let service = Proportion::new(models, engine);
        for (lowest, highest, step) in [(1, None, 3), (2, Some(17), 4), (6, Some(6), 3)] {
            let range = FitRange {
                lowest,
                highest,
                step,
            };
            let mut request = Request::new("fixture", 1);
            let estimates: Vec<_> = (lowest..=highest.unwrap_or(19))
                .filter(|n| n % step == 0)
                .map(|context| {
                    request.context = context;
                    service.estimate(&request).expect("fixture estimates")
                })
                .collect();
            assert!(estimates
                .windows(2)
                .all(|p| p[0].total_bytes <= p[1].total_bytes));
            for estimate in &estimates {
                for bytes in [estimate.total_bytes - 1, estimate.total_bytes] {
                    let budget = Budget::given(bytes).expect("positive budget");
                    let expected = estimates.iter().rev().find(|e| e.total_bytes <= bytes);
                    let answer = service
                        .fit_decision(&request, &budget, &range)
                        .expect("fixture fit decision");
                    assert_eq!(answer.largest.as_ref().map(|v| &v.estimate), expected);
                    assert_eq!(&answer.minimum.estimate, &estimates[0]);
                    assert_eq!(
                        answer.highest,
                        estimates.last().expect("non-empty range").context
                    );
                    if let Some(best) = answer.largest {
                        if best.estimate.context < answer.highest {
                            request.context = best.estimate.context + step;
                            assert!(
                                !service
                                    .check(&request, &budget)
                                    .expect("next step checks")
                                    .fits
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The contract of [`Machine`]: the memory it reads is more than zero, and a GPU limit, when it is
/// stated, is more than zero too.
pub fn machine_contract(machine: &impl Machine) {
    let memory = machine.read_memory().expect("the machine's memory is read");
    assert!(memory.total_bytes > 0, "a machine has memory");
    if let Some(limit) = memory.gpu_limit_bytes {
        assert!(limit > 0, "a stated GPU limit is more than zero");
    }
}

/// The bytes of a GGUF file of a dense model with no tensors, as recipebook reads it: `layers`
/// layers of `kv_heads` cache heads of `head_len` values for keys and for values, trained for
/// `context` tokens. Its cache is `layers × kv_heads × 2 × head_len` values per token.
pub fn dense_gguf(layers: u32, kv_heads: u32, head_len: u32, context: u32) -> Vec<u8> {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    let arch = "llama";
    let numbers = [
        ("block_count", layers),
        ("context_length", context),
        ("attention.head_count_kv", kv_heads),
        ("attention.key_length", head_len),
        ("attention.value_length", head_len),
    ];
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.extend((numbers.len() as u64 + 1).to_le_bytes());
    string(&mut out, "general.architecture");
    out.extend(8u32.to_le_bytes());
    string(&mut out, arch);
    for (key, value) in numbers {
        string(&mut out, &format!("{arch}.{key}"));
        out.extend(4u32.to_le_bytes());
        out.extend(value.to_le_bytes());
    }
    out
}
