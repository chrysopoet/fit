//! A product that only has recipebook and recipebook-fit libraries composes them, checks a model
//! and fits a context, with real adapters: MLX reader, file store, llama.cpp buffers, and this machine.

use std::fs;

use recipebook::{Formats, Recipebook};
use recipebook_fit::facts::RecipebookFacts;
use recipebook_fit::llamacpp::{LlamaCpp, BUFFERS_BYTES};
use recipebook_fit::machine::ThisMachine;
use recipebook_fit::{Budget, FitRange, Proportion, Request};
use recipebook_fs::FsStore;
use recipebook_mlx::MlxFiles;

const GIB: u64 = 1 << 30;

#[test]
fn a_product_checks_a_model_and_fits_a_context_with_the_libraries_alone() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model-mlx");
    fs::create_dir_all(&model).unwrap();
    let config = r#"{"model_type": "llama", "num_hidden_layers": 2, "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 65536}"#;
    fs::write(model.join("config.json"), config).unwrap();
    fs::write(model.join("model.safetensors"), vec![0u8; 1 << 20]).unwrap();

    let book = Recipebook::new(
        Formats::new().with(MlxFiles),
        FsStore::open(&dir.path().join("store")).unwrap(),
    );
    let predictor = Proportion::new(RecipebookFacts::new(book), LlamaCpp);

    // 2 layers × 8 heads × 2 × 128 values × 2 bytes = 8 KiB per token at f16.
    let estimate = predictor.estimate(&Request::new(&model, 4096)).unwrap();
    // recipebook counts an MLX folder's config with its weights.
    let weights = (1 << 20) + config.len() as u64;
    assert_eq!(estimate.weights_bytes, weights);
    assert_eq!(estimate.cache_bytes, 8192 * 4096);
    assert_eq!(estimate.engine_buffers_bytes, BUFFERS_BYTES);
    let compared = estimate
        .clone()
        .with_residency(Some(recipebook_fit::units::Resident(123)));
    assert_eq!(compared.allocated().0, estimate.total_bytes);
    assert_eq!(compared.resident().unwrap().0, 123);
    assert_eq!(compared.into_estimate(), estimate);

    let machine = Budget::read(&ThisMachine).unwrap();
    assert!(
        predictor
            .check(&Request::new(&model, 4096), &machine)
            .unwrap()
            .fits
    );

    // A product gives its own budget, here a quarter of a GiB more than the buffers and weights.
    let budget = Budget::given(BUFFERS_BYTES + weights + GIB / 4).unwrap();
    let base = Request::new(&model, 4096);
    let [small, large] = predictor.project(&base, &budget, 28_672..=28_673).unwrap();
    assert!(small.fits);
    assert_eq!(small.margin_bytes, 0);
    assert!(!large.fits);
    assert_eq!(large.margin_bytes, -8192);
    assert_eq!(small.estimate.weights_bytes, large.estimate.weights_bytes);
    assert!(predictor.project(&base, &budget, 0..=u64::MAX).is_err());
    assert!(matches!(
        predictor.project(&base, &budget, 0..=65_536),
        Err(recipebook_fit::Error::ContextOutOfRange { .. })
    ));
    let fitted = predictor
        .fit(&Request::new(&model, 1), &budget, &FitRange::default())
        .unwrap()
        .expect("some context fits");
    assert_eq!(
        fitted.estimate.context, 32_768,
        "a quarter GiB holds 32k tokens of 8 KiB"
    );
}
