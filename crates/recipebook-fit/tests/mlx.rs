//! MLX's adapter keeps the contract of the engine port, and its figures are pinned.

use recipebook_fit::mlx::{Mlx, BUFFERS_BYTES};
use recipebook_fit::testkit::{dense, engine_memory_contract};
use recipebook_fit::{CacheType, EngineMemory, Error, Facts};

#[test]
fn it_keeps_the_contract_of_the_engine_port() {
    engine_memory_contract(&Mlx::default());
}

#[test]
fn it_accepts_only_mlx_cache_layouts() {
    assert_eq!(Mlx::default().default_cache_type(), CacheType::F16);
    assert!(Mlx::default().supports(CacheType::F16));
    assert!(Mlx::default().supports(CacheType::MlxQ8G64));
    assert!(Mlx::default().supports(CacheType::MlxQ4G64));
    assert!(!Mlx::default().supports(CacheType::Q8_0) && !Mlx::default().supports(CacheType::Q4_0));
}

#[test]
fn affine_storage_is_monotone_and_stops_growing_the_source_at_one_step() {
    let mlx = Mlx::new(512).unwrap();
    for (cache, group) in [(CacheType::MlxQ4G64, 36), (CacheType::MlxQ8G64, 68)] {
        let facts = dense(1 << 20, group * 4, 4096);
        for (context, slots) in [(255, 256), (256, 256), (257, 512), (513, 768)] {
            let a = (&mlx as &dyn EngineMemory)
                .allocation(cache, &facts, context, 2)
                .unwrap();
            assert_eq!(a.slots, slots);
            assert_eq!(
                a.buffers,
                mlx.estimate_buffers(&facts, slots, 2) + 2 * 512 * slots.min(512)
            );
        }
        assert!(mlx
            .allocation(cache, &dense(1, group - 1, 10), 1, 1)
            .is_err());
    }
}

#[test]
fn its_buffers_are_a_second_cache_and_a_fixed_part() {
    assert_eq!(BUFFERS_BYTES, 2100 << 20);
    let facts = dense(1 << 30, 1 << 17, 1 << 15);
    for (context, sequences) in [(1, 1), (4096, 1), (32_768, 2)] {
        assert_eq!(
            Mlx::default().estimate_buffers(&facts, context, sequences),
            (1 << 17) * context * u64::from(sequences) + BUFFERS_BYTES
        );
    }
}

#[test]
fn each_checked_prefill_step_has_its_own_constant_and_others_are_refused() {
    for (step, bytes) in [(512, 1370u64 << 20), (1024, 1910 << 20), (2048, 2100 << 20)] {
        let mlx = Mlx::new(step).expect("a checked step");
        assert_eq!(mlx.buffers(), bytes, "step {step}");
        engine_memory_contract(&mlx);
    }
    for step in [256, 4096, 8192] {
        assert!(
            matches!(Mlx::new(step), Err(Error::InvalidRequest { .. })),
            "step {step}"
        );
    }
    // A smaller step holds less beside the cache, so its figure is lower.
    let facts = Facts {
        weights_bytes: 1 << 30,
        cache_bytes_per_token: 1 << 17,
        recurrent_state_bytes: 0,
        trained_context: None,
    };
    let at = |step| Mlx::new(step).unwrap().estimate_buffers(&facts, 4096, 1);
    assert!(at(512) < at(1024) && at(1024) < at(2048));
}
