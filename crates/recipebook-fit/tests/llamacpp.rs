//! llama.cpp's adapter keeps the contract of the engine port, and its figures are pinned.

use recipebook_fit::llamacpp::{LlamaCpp, BUFFERS_BYTES};
use recipebook_fit::testkit::{dense, engine_memory_contract};
use recipebook_fit::{CacheType, EngineMemory};

#[test]
fn it_keeps_the_contract_of_the_engine_port() {
    engine_memory_contract(&LlamaCpp);
}

#[test]
fn its_cache_types_and_default_are_llama_cpp_s() {
    assert_eq!(LlamaCpp.default_cache_type(), CacheType::F16);
    for cache_type in [CacheType::F16, CacheType::Q8_0, CacheType::Q4_0] {
        assert!(LlamaCpp.supports(cache_type), "{}", cache_type.name());
    }
    assert!(!LlamaCpp.supports(CacheType::MlxQ8G64));
    assert!(!LlamaCpp.supports(CacheType::MlxQ4G64));
}

#[test]
fn its_buffers_are_the_provisional_figure_for_any_model_and_context() {
    assert_eq!(BUFFERS_BYTES, 209_715_200, "200 MiB");
    for context in [1, 4096, 32_768] {
        assert_eq!(
            LlamaCpp.estimate_buffers(&dense(1 << 30, 1 << 17, 1 << 15), context, 1),
            BUFFERS_BYTES
        );
    }
}
