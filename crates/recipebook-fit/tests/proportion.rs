//! The core with fake adapters: the estimate, the budget, the verdict and the search for the
//! largest context that fits.

use proptest::prelude::*;
use recipebook_fit::testkit::{dense, FakeEngine, FakeMachine, FakeModels};
use recipebook_fit::{
    Budget, CacheType, Error, Facts, FitRange, MachineMemory, Proportion, Request, MAX_BYTES,
    MAX_CONTEXT,
};

const GIB: u64 = 1 << 30;

fn hybrid() -> Facts {
    Facts {
        weights_bytes: 13 * GIB,
        cache_bytes_per_token: 34_816,
        recurrent_state_bytes: 150 << 20,
        trained_context: Some(262_144),
    }
}

fn proportion(facts: Facts, engine: FakeEngine) -> Proportion<FakeModels, FakeEngine> {
    let models = FakeModels::new();
    models.put_all("m.gguf", facts);
    Proportion::new(models, engine)
}

#[test]
fn an_estimate_is_the_sum_of_its_terms() {
    let p = proportion(hybrid(), FakeEngine::fixed(400_000_000));
    let request = Request {
        sequences: 2,
        prompt_cache_bytes: 256 << 20,
        cache_type: Some(CacheType::Q8_0),
        ..Request::new("m.gguf", 32_768)
    };
    let e = p.estimate(&request).unwrap();
    assert_eq!(e.weights_bytes, 13 * GIB);
    assert_eq!(e.cache_bytes, 34_816 * 32_768 * 2);
    assert_eq!(e.recurrent_state_bytes, 2 * (150 << 20));
    assert_eq!(e.engine_buffers_bytes, 400_000_000);
    assert_eq!(e.prompt_cache_bytes, 256 << 20);
    assert_eq!(
        e.total_bytes,
        e.weights_bytes
            + e.cache_bytes
            + e.recurrent_state_bytes
            + e.engine_buffers_bytes
            + e.prompt_cache_bytes
    );
    assert_eq!(
        (e.context, e.cache_type, e.sequences),
        (32_768, CacheType::Q8_0, 2)
    );
}

#[test]
fn the_engine_default_cache_type_is_used_when_none_is_asked() {
    let models = FakeModels::new();
    models.put("m.gguf", CacheType::Q8_0, dense(GIB, 100, 4096));
    let engine = FakeEngine {
        default: CacheType::Q8_0,
        ..FakeEngine::fixed(0)
    };
    let e = Proportion::new(models, engine)
        .estimate(&Request::new("m.gguf", 1000))
        .unwrap();
    assert_eq!(e.cache_type, CacheType::Q8_0);
    assert_eq!(e.cache_bytes, 100_000);
}

#[test]
fn a_cache_type_the_engine_does_not_support_is_refused_before_the_model_is_read() {
    let models = FakeModels::new();
    models.put_all("m.gguf", dense(GIB, 100, 4096));
    let engine = FakeEngine {
        supported: vec![CacheType::F16],
        ..FakeEngine::fixed(0)
    };
    let p = Proportion::new(models, engine);
    let request = Request {
        cache_type: Some(CacheType::Q4_0),
        ..Request::new("m.gguf", 1000)
    };
    let error = p.estimate(&request).unwrap_err();
    assert_eq!(error.code(), "cache_type_unsupported");
}

#[test]
fn a_missing_fact_is_an_error_and_never_a_default() {
    let models = FakeModels::new();
    models.lack("m.gguf", "cache_bytes_per_token");
    let p = Proportion::new(models, FakeEngine::fixed(0));
    let error = p.estimate(&Request::new("m.gguf", 1000)).unwrap_err();
    assert!(
        matches!(error, Error::FactMissing { ref fact, .. } if fact == "cache_bytes_per_token")
    );
}

#[test]
fn an_unknown_model_is_unreadable() {
    let p = proportion(hybrid(), FakeEngine::fixed(0));
    let error = p.estimate(&Request::new("other.gguf", 1000)).unwrap_err();
    assert_eq!(error.code(), "model_unreadable");
}

#[test]
fn a_fact_over_the_limit_is_refused() {
    let p = proportion(dense(MAX_BYTES + 1, 1, 4096), FakeEngine::fixed(0));
    let error = p.estimate(&Request::new("m.gguf", 1000)).unwrap_err();
    assert_eq!(error.code(), "model_unreadable");
}

#[test]
fn the_context_is_bounded() {
    let p = proportion(dense(GIB, 100, 4096), FakeEngine::fixed(0));
    for context in [0, 4097, MAX_CONTEXT + 1] {
        let error = p.estimate(&Request::new("m.gguf", context)).unwrap_err();
        assert_eq!(error.code(), "context_out_of_range", "context {context}");
    }
    assert!(p.estimate(&Request::new("m.gguf", 4096)).is_ok());
}

#[test]
fn a_context_beyond_the_trained_one_needs_to_be_asked_for() {
    let p = proportion(dense(GIB, 100, 4096), FakeEngine::fixed(0));
    let request = Request {
        beyond_trained: true,
        ..Request::new("m.gguf", 8192)
    };
    assert_eq!(p.estimate(&request).unwrap().context, 8192);
}

#[test]
fn a_model_with_no_trained_context_is_bounded_by_the_largest_context_only() {
    let facts = Facts {
        trained_context: None,
        ..dense(GIB, 1, 0)
    };
    let p = proportion(facts, FakeEngine::fixed(0));
    assert!(p.estimate(&Request::new("m.gguf", MAX_CONTEXT)).is_ok());
}

#[test]
fn the_sequences_and_the_prompt_cache_are_validated() {
    let p = proportion(dense(GIB, 100, 4096), FakeEngine::fixed(0));
    for request in [
        Request {
            sequences: 0,
            ..Request::new("m.gguf", 1000)
        },
        Request {
            sequences: 257,
            ..Request::new("m.gguf", 1000)
        },
        Request {
            prompt_cache_bytes: MAX_BYTES + 1,
            ..Request::new("m.gguf", 1000)
        },
    ] {
        assert_eq!(p.estimate(&request).unwrap_err().code(), "invalid_request");
    }
}

#[test]
fn an_estimate_over_the_limit_is_refused_without_overflow() {
    let facts = Facts {
        trained_context: None,
        ..dense(MAX_BYTES, MAX_BYTES, 0)
    };
    let p = proportion(facts, FakeEngine::fixed(0));
    let request = Request {
        sequences: 256,
        ..Request::new("m.gguf", MAX_CONTEXT)
    };
    assert_eq!(p.estimate(&request).unwrap_err().code(), "invalid_request");
}

#[test]
fn the_verdict_says_whether_it_fits_and_by_how_much() {
    let p = proportion(dense(10 * GIB, 0, 4096), FakeEngine::fixed(0));
    let request = Request::new("m.gguf", 1000);
    let fits = p
        .check(&request, &Budget::given(12 * GIB).unwrap())
        .unwrap();
    assert!(fits.fits);
    assert_eq!(fits.margin_bytes, 2 * GIB as i64);
    let fails = p.check(&request, &Budget::given(9 * GIB).unwrap()).unwrap();
    assert!(!fails.fits);
    assert_eq!(fails.margin_bytes, -(GIB as i64));
    let exact = p
        .check(&request, &Budget::given(10 * GIB).unwrap())
        .unwrap();
    assert!(exact.fits, "an estimate equal to the budget fits");
}

#[test]
fn a_given_budget_is_bounded() {
    assert_eq!(Budget::given(0).unwrap_err().code(), "invalid_budget");
    assert_eq!(
        Budget::given(MAX_BYTES + 1).unwrap_err().code(),
        "invalid_budget"
    );
}

#[test]
fn the_machine_budget_is_the_gpu_limit_where_one_is_stated() {
    let mac = Budget::read(&FakeMachine(Some(MachineMemory {
        total_bytes: 24 * GIB,
        gpu_limit_bytes: Some(18 * GIB),
    })))
    .unwrap();
    assert_eq!(mac.bytes, 18 * GIB);
    assert!(!mac.gpu_limit_unknown());
    let linux = Budget::read(&FakeMachine(Some(MachineMemory {
        total_bytes: 32 * GIB,
        gpu_limit_bytes: None,
    })))
    .unwrap();
    assert_eq!(linux.bytes, 32 * GIB);
    assert!(linux.gpu_limit_unknown());
    let larger_limit = Budget::of(MachineMemory {
        total_bytes: 8 * GIB,
        gpu_limit_bytes: Some(16 * GIB),
    })
    .unwrap();
    assert_eq!(
        larger_limit.bytes,
        8 * GIB,
        "the budget is never more than the total"
    );
    assert!(!Budget::given(GIB).unwrap().gpu_limit_unknown());
}

#[test]
fn a_machine_that_cannot_be_read_or_states_nothing_is_an_error() {
    assert_eq!(
        Budget::read(&FakeMachine(None)).unwrap_err().code(),
        "machine_unreadable"
    );
    for memory in [
        MachineMemory {
            total_bytes: 0,
            gpu_limit_bytes: None,
        },
        MachineMemory {
            total_bytes: GIB,
            gpu_limit_bytes: Some(0),
        },
    ] {
        assert_eq!(Budget::of(memory).unwrap_err().code(), "machine_unreadable");
    }
}

#[test]
fn fit_finds_the_largest_multiple_of_the_step_that_fits() {
    // 1 GiB of weights and 64 KiB per token: a 2 GiB budget leaves room for 16,384 tokens.
    let p = proportion(dense(GIB, 1 << 16, 1 << 20), FakeEngine::fixed(0));
    let range = FitRange {
        step: 1024,
        lowest: 1024,
        highest: Some(1 << 20),
    };
    let verdict = p
        .fit(
            &Request::new("m.gguf", 1),
            &Budget::given(2 * GIB).unwrap(),
            &range,
        )
        .unwrap()
        .unwrap();
    assert_eq!(verdict.estimate.context, 16_384);
    assert!(verdict.fits);
    assert_eq!(verdict.margin_bytes, 0);
}

#[test]
fn fit_reads_the_model_once() {
    let models = FakeModels::new();
    models.put_all("m.gguf", dense(GIB, 1 << 16, 1 << 20));
    let p = Proportion::new(&models, FakeEngine::fixed(0));
    p.fit(
        &Request::new("m.gguf", 1),
        &Budget::given(2 * GIB).unwrap(),
        &FitRange::default(),
    )
    .unwrap();
    assert_eq!(models.reads(), 1);
}

#[test]
fn fit_gives_none_when_even_the_lowest_does_not_fit() {
    let p = proportion(dense(4 * GIB, 1 << 16, 1 << 20), FakeEngine::fixed(0));
    let verdict = p
        .fit(
            &Request::new("m.gguf", 1),
            &Budget::given(2 * GIB).unwrap(),
            &FitRange::default(),
        )
        .unwrap();
    assert!(verdict.is_none());
}

#[test]
fn fit_stops_at_the_trained_context_by_default() {
    let p = proportion(dense(GIB, 1, 40_960), FakeEngine::fixed(0));
    let verdict = p
        .fit(
            &Request::new("m.gguf", 1),
            &Budget::given(64 * GIB).unwrap(),
            &FitRange::default(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(verdict.estimate.context, 40_960);
}

#[test]
fn fit_refuses_a_range_with_no_context_in_it() {
    let p = proportion(dense(GIB, 1, 40_960), FakeEngine::fixed(0));
    let budget = Budget::given(64 * GIB).unwrap();
    let request = Request::new("m.gguf", 1);
    let cases = [
        (
            FitRange {
                step: 0,
                ..FitRange::default()
            },
            "invalid_request",
        ),
        (
            FitRange {
                lowest: 0,
                ..FitRange::default()
            },
            "invalid_request",
        ),
        (
            FitRange {
                step: 1024,
                lowest: 5000,
                highest: Some(5100),
            },
            "context_out_of_range",
        ),
        (
            FitRange {
                step: 1024,
                lowest: 1024,
                highest: Some(50_000),
            },
            "context_out_of_range",
        ),
    ];
    for (range, code) in cases {
        assert_eq!(
            p.fit(&request, &budget, &range).unwrap_err().code(),
            code,
            "{range:?}"
        );
    }
}

proptest! {
    /// `fit` agrees with `check`: the context it gives fits, and the next step does not.
    #[test]
    fn fit_agrees_with_check(
        weights in 1u64..(8 * GIB),
        per_token in 0u64..(1 << 18),
        recurrent in 0u64..(1 << 28),
        fixed in 0u64..GIB,
        per_token_buffers in 0u64..64,
        sequences in 1u32..4,
        budget in 1u64..(32 * GIB),
        step in 1u64..4096,
        lowest in 1u64..8192,
    ) {
        let trained = 131_072;
        let facts = Facts { weights_bytes: weights, cache_bytes_per_token: per_token, recurrent_state_bytes: recurrent, trained_context: Some(trained) };
        let engine = FakeEngine { per_token: per_token_buffers, ..FakeEngine::fixed(fixed) };
        let p = proportion(facts, engine);
        let request = Request { sequences, ..Request::new("m.gguf", 1) };
        let budget = Budget::given(budget).unwrap();
        let range = FitRange { step, lowest, highest: None };
        match p.fit(&request, &budget, &range) {
            Ok(Some(verdict)) => {
                let context = verdict.estimate.context;
                prop_assert!(verdict.fits);
                prop_assert_eq!(context % step, 0);
                prop_assert!(context >= lowest && context <= trained);
                let checked = p.check(&Request { context, ..request.clone() }, &budget).unwrap();
                prop_assert_eq!(checked, verdict);
                if context + step <= trained {
                    let next = p.check(&Request { context: context + step, ..request.clone() }, &budget).unwrap();
                    prop_assert!(!next.fits);
                }
            }
            Ok(None) => {
                let first = lowest.div_ceil(step) * step;
                let checked = p.check(&Request { context: first, ..request.clone() }, &budget).unwrap();
                prop_assert!(!checked.fits);
            }
            Err(error) => prop_assert_eq!(error.code(), "context_out_of_range"),
        }
    }
}

#[test]
fn every_error_has_a_unique_code_and_an_example() {
    let examples = Error::examples();
    assert_eq!(examples.len(), Error::CODES.len());
    for (example, code) in examples.iter().zip(Error::CODES) {
        assert_eq!(example.code(), *code);
        assert!(!example.to_string().is_empty());
    }
    let mut codes = Error::CODES.to_vec();
    codes.sort();
    codes.dedup();
    assert_eq!(codes.len(), Error::CODES.len());
}
