//! Read an MLX config and report the two independent KV payloads.
use recipebook::CacheType;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let model = recipebook_mlx::structure(args[1].as_bytes()).unwrap();
    let full = args[2].parse().unwrap();
    let sliding = args[3].parse().unwrap();
    for (a, b) in [(full, 0), (0, sliding)] {
        let bytes = model
            .cache_bytes_for_slots(CacheType::F16, a, Some(b))
            .unwrap();
        println!("{bytes}");
    }
}
