//! The fakes pass the contracts of the ports they stand in for.

use std::path::Path;

use recipebook_fit::testkit::*;
use recipebook_fit::{CacheType, MachineMemory};

#[test]
fn the_fake_source_of_facts_keeps_the_contract() {
    let models = FakeModels::new();
    models.put("m.gguf", CacheType::Q8_0, dense(100, 10, 4096));
    model_facts_contract(
        &models,
        &ModelFactsCase {
            model: Path::new("m.gguf"),
            cache_type: CacheType::Q8_0,
            expected: dense(100, 10, 4096),
        },
        Path::new("not-a-model"),
    );
}

#[test]
fn the_fake_engine_keeps_the_contract() {
    engine_memory_contract(&FakeEngine::fixed(400));
    engine_memory_contract(&FakeEngine {
        per_token: 3,
        ..FakeEngine::fixed(0)
    });
}

#[test]
fn the_fake_machine_keeps_the_contract() {
    machine_contract(&FakeMachine(Some(MachineMemory {
        total_bytes: 24 << 30,
        gpu_limit_bytes: Some(18 << 30),
    })));
}
