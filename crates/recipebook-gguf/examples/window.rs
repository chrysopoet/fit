//! Report KV payloads for two engine allocations, independently of the runtime logs.

use recipebook::{CacheType, ModelFile};
use recipebook_gguf::GgufFiles;
use std::path::Path;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let model = GgufFiles.read(Path::new(&args[1])).unwrap().structure;
    let cache = CacheType::ALL
        .into_iter()
        .find(|c| c.name() == args[2])
        .unwrap();
    let full = args[3].parse().unwrap();
    let sliding = args[4].parse().unwrap();
    assert!(model.cache_bytes_per_token(cache).is_none());
    assert!(model.prefix_reuse().is_none());
    for (a, b) in [(full, 0), (0, sliding)] {
        println!(
            "{}",
            model.cache_bytes_for_slots(cache, a, Some(b)).unwrap()
        );
    }
}
