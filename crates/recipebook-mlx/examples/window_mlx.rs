//! Read an MLX config and report the two independent KV payloads.
use recipebook::CacheType;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let model = recipebook_mlx::structure(args[1].as_bytes()).unwrap();
    let full = args[2].parse().unwrap();
    let sliding = args[3].parse().unwrap();
    let cache = args
        .get(4)
        .map_or(CacheType::F16, |name| CacheType::parse(name).unwrap());
    for (a, b) in [(full, 0), (0, sliding)] {
        let bytes = model.cache_bytes_for_slots(cache, a, Some(b)).unwrap();
        println!("{bytes}");
    }
}
