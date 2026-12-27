//! A loader can skip a prediction head or refer to shared embeddings twice.

use recipebook::tensors::{weights, Loader, Tensor};
use recipebook::ModelId;

#[test]
fn the_selected_payload_depends_on_the_exact_loader() {
    let model = ModelId::parse(&"1".repeat(64)).unwrap();
    let loader = Loader {
        model: &model,
        engine: "example",
        revision: "v1",
    };
    let tensor = |name, storage, bytes| Tensor {
        name,
        storage,
        bytes,
    };
    let files = [
        tensor("embedding", 1, 100),
        tensor("output", 1, 100),
        tensor("head", 2, 20),
    ];
    let selected: &[&str] = &["embedding", "output"];
    let result = weights(&files, loader, Some((loader, selected))).unwrap();
    assert_eq!(result.inventory, 120);
    assert_eq!(result.selected, Some(100));
    let next = Loader {
        revision: "v2",
        ..loader
    };
    let unknown = Loader {
        engine: "other",
        ..loader
    };
    for current in [next, unknown] {
        let stale = weights(&files, current, Some((loader, selected))).unwrap();
        assert_eq!(stale.inventory, 120);
        assert_eq!(stale.selected, None);
    }
    let all: &[&str] = &["embedding", "output", "head"];
    assert_eq!(
        weights(&files, next, Some((next, all))).unwrap().selected,
        Some(120)
    );
    assert_eq!(weights(&files, loader, None).unwrap().selected, None);
    let broken = [tensor("x", 1, 2), tensor("y", 1, 3)];
    assert!(weights(&broken, loader, None).is_none());
    let huge = [tensor("x", 1, u64::MAX), tensor("y", 2, 1)];
    assert!(weights(&huge, loader, None).is_none());
}
