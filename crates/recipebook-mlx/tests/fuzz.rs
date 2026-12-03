//! The parser of untrusted input survives random and mutated configs: it never panics and answers
//! with a structure or an error. The mutations are drawn from a fixed seed, so a failure repeats.

use recipebook_mlx::structure;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const SEED: &str = r#"{"head_dim": 128, "hidden_size": 1024, "max_position_embeddings": 40960, "model_type": "qwen3",
 "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8, "quantization": {"group_size": 64, "bits": 4},
 "sliding_window": null, "use_sliding_window": false, "layer_types": ["a", ["b"]], "num_experts": 64}"#;

#[test]
fn mutated_configs_never_panic() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let tokens: [&[u8]; 10] = [
        b"0",
        b"-1",
        b"18446744073709551615",
        b"1e400",
        b"null",
        b"[",
        b"]",
        b"{",
        b"\"",
        b"99999999999999999999",
    ];
    for _ in 0..30_000 {
        let mut bytes = SEED.as_bytes().to_vec();
        for _ in 0..1 + rng.below(5) {
            if bytes.is_empty() {
                break;
            }
            let i = rng.below(bytes.len());
            match rng.below(5) {
                0 => bytes[i] = rng.next() as u8,
                1 => bytes.truncate(i),
                2 => {
                    bytes.remove(i);
                }
                3 => {
                    let t = tokens[rng.below(tokens.len())];
                    bytes.splice(i..i, t.iter().copied());
                }
                _ => {
                    let end = (i + 1 + rng.below(8)).min(bytes.len());
                    bytes.splice(i..end, tokens[rng.below(tokens.len())].iter().copied());
                }
            }
        }
        let _ = structure(&bytes);
    }
}

#[test]
fn random_bytes_and_deep_nesting_never_panic() {
    let mut rng = Rng(7);
    for _ in 0..20_000 {
        let n = rng.below(200);
        let bytes: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        let _ = structure(&bytes);
    }
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    assert!(structure(deep.as_bytes()).is_err());
}

#[test]
fn mutated_tokenizer_configs_never_panic() {
    let seed = br#"{"added_tokens_decoder": {"1": {"content": "<a>"}}, "chat_template": [{"name": "default", "template": "{{ raise_exception('roles must alternate') }} tools"}, {"name": "tool_use", "template": "x"}]}"#;
    let mut rng = Rng(11);
    for _ in 0..30_000 {
        let mut bytes = seed.to_vec();
        for _ in 0..1 + rng.below(5) {
            if bytes.is_empty() {
                break;
            }
            let i = rng.below(bytes.len());
            match rng.below(3) {
                0 => bytes[i] = rng.next() as u8,
                1 => bytes.truncate(i),
                _ => {
                    bytes.remove(i);
                }
            }
        }
        let _ = recipebook_mlx::from_tokenizer_config(&bytes);
        let _ = recipebook_mlx::from_jinja(&bytes);
    }
}
